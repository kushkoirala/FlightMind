#!/usr/bin/env python3
"""Minimal local RAG CLI for GGUF + local JSONL/TXT/CSV/Arrow data."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
SUPPORTED_EXTENSIONS = {".jsonl", ".txt", ".md", ".csv", ".arrow"}


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> Iterable[str]:
    text = text.strip()
    if not text:
        return

    step = chunk_size - chunk_overlap
    if step <= 0:
        raise ValueError("chunk_size must be greater than chunk_overlap")

    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + chunk_size)

        if end < length:
            preferred_split = text.rfind("\n\n", start + (chunk_size // 2), end)
            if preferred_split == -1:
                preferred_split = text.rfind("\n", start + (chunk_size // 2), end)
            if preferred_split > start:
                end = preferred_split

        chunk = text[start:end].strip()
        if chunk:
            yield chunk

        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)


def collect_input_files(inputs: List[str], exclude_globs: List[str] | None = None) -> List[Path]:
    normalized_globs = [g.lower() for g in (exclude_globs or []) if g]

    def is_excluded(path: Path) -> bool:
        if not normalized_globs:
            return False
        target = str(path.resolve()).lower()
        return any(fnmatch.fnmatch(target, pattern) for pattern in normalized_globs)

    paths: List[Path] = []
    for item in inputs:
        p = Path(item)
        if not p.exists():
            print(f"Warning: input not found: {p}", file=sys.stderr)
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                if not is_excluded(p):
                    paths.append(p)
                else:
                    print(f"Skipping excluded file: {p}", file=sys.stderr)
            else:
                print(f"Warning: unsupported file type skipped: {p}", file=sys.stderr)
            continue

        for candidate in p.rglob("*"):
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                if not is_excluded(candidate):
                    paths.append(candidate)

    deduped = sorted({path.resolve() for path in paths})
    return deduped


def _extract_text_from_record(record: Dict) -> str:
    for key in ("text", "content", "body", "document"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value

    string_values = [value for value in record.values() if isinstance(value, str) and value.strip()]
    if string_values:
        return "\n".join(string_values)
    return ""


def iter_documents(files: List[Path]) -> Iterable[Dict]:
    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(record, str):
                        text = record
                        source = None
                        domain = None
                    elif isinstance(record, dict):
                        text = _extract_text_from_record(record)
                        source = record.get("source")
                        domain = record.get("domain")
                    else:
                        continue

                    text = text.strip()
                    if not text:
                        continue
                    yield {
                        "text": text,
                        "file": str(path),
                        "line": line_no,
                        "source": source,
                        "domain": domain,
                    }
            continue

        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                yield {
                    "text": text,
                    "file": str(path),
                    "line": 1,
                    "source": None,
                    "domain": None,
                }
            continue

        if suffix == ".csv":
            try:
                with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                    reader = csv.DictReader(f)
                    if reader.fieldnames is None:
                        continue
                    headers = reader.fieldnames
                    for line_no, row in enumerate(reader, start=2):
                        parts = [
                            f"{h}: {row[h]}"
                            for h in headers
                            if row.get(h) and row[h].strip()
                        ]
                        text = "; ".join(parts)
                        if text:
                            yield {
                                "text": text,
                                "file": str(path),
                                "line": line_no,
                                "source": None,
                                "domain": "tabular",
                            }
            except Exception:
                print(f"Warning: failed to read CSV: {path}", file=sys.stderr)
            continue

        if suffix == ".arrow":
            try:
                import pyarrow.ipc as ipc

                with path.open("rb") as f:
                    try:
                        reader = ipc.open_file(f)
                        table = reader.read_all()
                    except Exception:
                        f.seek(0)
                        reader = ipc.open_stream(f)
                        table = reader.read_all()

                text_cols = [
                    col for col in table.column_names
                    if table.schema.field(col).type == "string"
                    or str(table.schema.field(col).type).startswith("string")
                    or str(table.schema.field(col).type) == "large_string"
                ]
                if not text_cols:
                    continue

                for row_idx in range(len(table)):
                    parts = []
                    for col in text_cols:
                        val = table[col][row_idx].as_py()
                        if val and isinstance(val, str) and val.strip():
                            parts.append(val.strip())
                    text = "\n".join(parts) if parts else ""
                    if text:
                        yield {
                            "text": text,
                            "file": str(path),
                            "line": row_idx + 1,
                            "source": None,
                            "domain": "arrow_dataset",
                        }
            except ImportError:
                print("Warning: pyarrow not installed, skipping .arrow files", file=sys.stderr)
            except Exception as exc:
                print(f"Warning: failed to read Arrow file {path}: {exc}", file=sys.stderr)


def cmd_index(args: argparse.Namespace) -> None:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        fail("sentence-transformers is not installed. Run: pip install -r requirements.txt")

    input_files = collect_input_files(args.input, exclude_globs=args.exclude_glob)
    if not input_files:
        fail("no valid input files found")

    index_dir = Path(args.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = index_dir / "chunks.jsonl"
    embeddings_path = index_dir / "embeddings.npy"
    settings_path = index_dir / "settings.json"

    if args.overwrite:
        for p in (metadata_path, embeddings_path, settings_path):
            if p.exists():
                p.unlink()

    if metadata_path.exists() or embeddings_path.exists():
        fail(
            f"index already exists in {index_dir}. "
            "Use --overwrite or choose a different --index-dir."
        )

    print(f"Loading embedding model: {args.embedding_model}")
    if args.embedding_device == "auto":
        embedder = SentenceTransformer(args.embedding_model)
    else:
        embedder = SentenceTransformer(args.embedding_model, device=args.embedding_device)
    print(f"Embedding device: {embedder.device}")

    embedding_batches: List[np.ndarray] = []
    batch_texts: List[str] = []
    chunk_count = 0
    doc_count = 0
    stopped_early = False

    with metadata_path.open("w", encoding="utf-8") as meta_out:
        for doc in iter_documents(input_files):
            doc_count += 1
            local_chunk_index = 0
            for chunk in chunk_text(doc["text"], args.chunk_size, args.chunk_overlap):
                if len(chunk) < args.min_chars:
                    continue

                payload = {
                    "id": chunk_count,
                    "text": chunk,
                    "file": doc["file"],
                    "line": doc["line"],
                    "source": doc["source"],
                    "domain": doc["domain"],
                    "chunk_index": local_chunk_index,
                }
                meta_out.write(json.dumps(payload, ensure_ascii=False) + "\n")

                batch_texts.append(chunk)
                chunk_count += 1
                local_chunk_index += 1

                if len(batch_texts) >= args.batch_size:
                    batch_embeddings = embedder.encode(
                        batch_texts,
                        batch_size=args.batch_size,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    embedding_batches.append(np.asarray(batch_embeddings, dtype=np.float32))
                    batch_texts.clear()

                if args.max_chunks and chunk_count >= args.max_chunks:
                    stopped_early = True
                    break

            if args.max_chunks and chunk_count >= args.max_chunks:
                stopped_early = True
                break

    if batch_texts:
        batch_embeddings = embedder.encode(
            batch_texts,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embedding_batches.append(np.asarray(batch_embeddings, dtype=np.float32))

    if chunk_count == 0:
        fail("no chunks generated. Check your input data and --min-chars setting.")

    embeddings = np.vstack(embedding_batches)
    np.save(embeddings_path, embeddings)

    settings = {
        "embedding_model": args.embedding_model,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "min_chars": args.min_chars,
        "batch_size": args.batch_size,
        "input_files_count": len(input_files),
        "documents_processed": doc_count,
        "chunks_indexed": int(chunk_count),
        "stopped_early_by_max_chunks": stopped_early,
    }
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    print(f"Index created: {index_dir}")
    print(f"Input files: {len(input_files)}")
    print(f"Documents processed: {doc_count}")
    print(f"Chunks indexed: {chunk_count}")
    print(f"Embedding shape: {embeddings.shape}")
    if stopped_early:
        print("Stopped early because --max-chunks was reached.")


def load_index(index_dir: Path) -> tuple[np.ndarray, List[Dict], Dict]:
    metadata_path = index_dir / "chunks.jsonl"
    embeddings_path = index_dir / "embeddings.npy"
    settings_path = index_dir / "settings.json"

    if not metadata_path.exists() or not embeddings_path.exists():
        fail(
            f"index is incomplete in {index_dir}. "
            "Expected chunks.jsonl and embeddings.npy."
        )

    settings: Dict = {}
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))

    embeddings = np.load(embeddings_path, mmap_mode="r")
    metadata: List[Dict] = []
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            metadata.append(json.loads(line))

    if embeddings.shape[0] != len(metadata):
        fail(
            f"index mismatch: embeddings rows ({embeddings.shape[0]}) != metadata rows ({len(metadata)})"
        )

    return embeddings, metadata, settings


def retrieve(
    query: str,
    embeddings: np.ndarray,
    metadata: List[Dict],
    embedder,
    top_k: int,
) -> List[Dict]:
    query_embedding = embedder.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].astype(np.float32)

    scores = np.asarray(embeddings @ query_embedding)
    top_k = min(top_k, len(metadata))
    if top_k <= 0:
        return []

    top_indices = np.argpartition(scores, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        item = dict(metadata[int(idx)])
        item["score"] = float(scores[int(idx)])
        item["rank"] = rank
        results.append(item)
    return results


def _format_context_block(retrieved: List[Dict], max_context_chars: int) -> str:
    context_parts: List[str] = []
    for item in retrieved:
        text = item.get("text", "").strip()
        if len(text) > max_context_chars:
            text = text[:max_context_chars].rstrip() + " ..."
        source = item.get("source") or "unknown"
        domain = item.get("domain") or "unknown"
        file_name = Path(item.get("file", "")).name
        score = item.get("score", 0.0)
        rank = item.get("rank", 0)
        context_parts.append(
            f"[{rank}] source={source}; domain={domain}; file={file_name}; score={score:.4f}\n{text}"
        )
    return "\n\n".join(context_parts)


def build_prompt(
    question: str,
    retrieved: List[Dict],
    max_context_chars: int,
    allow_general_knowledge: bool = False,
) -> str:
    context_block = _format_context_block(retrieved, max_context_chars)
    if allow_general_knowledge:
        system = (
            "You are an aviation assistant using retrieval-augmented generation (RAG). "
            "Prefer the provided context, but you may use general model knowledge when context is insufficient.\n\n"
            "Rules:\n"
            "1. If context supports the answer, cite snippets as [1], [2], etc.\n"
            "2. If context is insufficient, start your answer with: "
            '"General knowledge (not from local index):"\n'
            "3. Do not invent citations.\n"
            "4. Keep the answer concise."
        )
    else:
        system = (
            "You are an aviation assistant using retrieval-augmented generation (RAG). "
            "Use only the provided context to answer.\n\n"
            "Rules:\n"
            '1. If the answer is not in the context, say: "I don\'t know based on the indexed data."\n'
            "2. Keep the answer concise.\n"
            "3. Cite supporting snippets as [1], [2], etc.\n"
            "4. Do not invent citations."
        )
    user_msg = f"Question:\n{question}\n\nContext:\n{context_block}"
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )


def build_general_prompt(question: str) -> str:
    system = (
        "You are an aviation assistant. "
        "Answer the question concisely based on your general model knowledge. "
        "If uncertain, say you are unsure."
    )
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )


def answer_indicates_missing_context(answer: str) -> bool:
    lowered = answer.lower()
    markers = (
        "i don't know based on the indexed data",
        "i do not know based on the indexed data",
        "not in the context",
        "insufficient context",
        "insufficient information in the provided context",
        "cannot answer based on the provided context",
        "don't know from the provided context",
    )
    return any(marker in lowered for marker in markers)


def build_llm(args: argparse.Namespace):
    try:
        from llama_cpp import Llama
    except ImportError:
        fail("llama-cpp-python is not installed. Run: pip install -r requirements.txt")

    if not Path(args.model).exists():
        fail(f"model not found: {args.model}")

    cpu_count = os.cpu_count() or 8
    if args.n_threads and args.n_threads > 0:
        n_threads = args.n_threads
    else:
        # With GPU offload, fewer CPU threads are usually faster and less jittery.
        if args.n_gpu_layers != 0:
            n_threads = min(16, max(4, cpu_count // 3))
        else:
            n_threads = max(1, cpu_count - 1)

    n_threads_batch = args.n_threads_batch or n_threads
    print("Loading LLM...")
    llm = Llama(
        model_path=str(Path(args.model)),
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_batch=args.n_batch,
        n_threads=n_threads,
        n_threads_batch=n_threads_batch,
        offload_kqv=not args.no_offload_kqv,
        flash_attn=args.flash_attn,
        verbose=False,
    )
    return llm


def generate_answer(llm, prompt: str, args: argparse.Namespace) -> str:
    output = llm(
        prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repeat_penalty=args.repeat_penalty,
        stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
    )
    import re
    text = output["choices"][0]["text"].strip()
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"</think>\s*", "", text).strip()
    return text


def cmd_ask(args: argparse.Namespace) -> None:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        fail("sentence-transformers is not installed. Run: pip install -r requirements.txt")

    index_dir = Path(args.index_dir)
    embeddings, metadata, settings = load_index(index_dir)

    embedding_model = args.embedding_model
    if not embedding_model:
        embedding_model = settings.get("embedding_model", DEFAULT_EMBEDDING_MODEL)
    print(f"Loading embedding model: {embedding_model}")
    embedder = SentenceTransformer(embedding_model)
    llm = build_llm(args)

    def run_one(question: str) -> None:
        retrieved = retrieve(
            query=question,
            embeddings=embeddings,
            metadata=metadata,
            embedder=embedder,
            top_k=args.top_k,
        )
        fallback_reason = ""
        used_retrieved = bool(retrieved)

        if not retrieved:
            if not args.allow_general_knowledge:
                print("No retrieval results found.")
                return
            used_retrieved = False
            fallback_reason = "no retrieval hits"
        else:
            best_score = retrieved[0]["score"]
            if (
                args.allow_general_knowledge
                and args.general_fallback_threshold > 0.0
                and best_score < args.general_fallback_threshold
            ):
                used_retrieved = False
                fallback_reason = (
                    f"low retrieval score ({best_score:.4f} < "
                    f"{args.general_fallback_threshold:.4f})"
                )

        if used_retrieved:
            prompt = build_prompt(
                question=question,
                retrieved=retrieved,
                max_context_chars=args.max_context_chars,
                allow_general_knowledge=False,
            )
        else:
            prompt = build_general_prompt(question)

        answer = generate_answer(llm, prompt, args)
        if (
            used_retrieved
            and args.allow_general_knowledge
            and args.general_fallback_on_unknown
            and answer_indicates_missing_context(answer)
        ):
            fallback_reason = "RAG answer reported insufficient indexed context"
            used_retrieved = False
            answer = generate_answer(llm, build_general_prompt(question), args)

        print("\nAnswer:")
        print(answer)
        print("\nSources:")
        if used_retrieved:
            for item in retrieved:
                source = item.get("source") or "unknown"
                domain = item.get("domain") or "unknown"
                file_name = Path(item.get("file", "")).name
                line = item.get("line")
                score = item.get("score", 0.0)
                rank = item.get("rank", 0)
                print(
                    f"[{rank}] score={score:.4f} source={source} domain={domain} "
                    f"file={file_name}:{line}"
                )
        else:
            print("(no local retrieval sources used)")
            if fallback_reason:
                print(f"reason: {fallback_reason}")

    if args.question:
        run_one(args.question)
        return

    while True:
        try:
            question = input("\nQuestion (type 'exit' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        run_one(question)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local RAG for GGUF models + local documents."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser(
        "index",
        help="Build vector index from local data files.",
    )
    index_parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input files or directories (.jsonl/.txt/.md supported).",
    )
    index_parser.add_argument(
        "--exclude-glob",
        action="append",
        default=[],
        help=(
            "Optional absolute-path glob to exclude matching files. "
            "Repeat this option for multiple globs."
        ),
    )
    index_parser.add_argument(
        "--index-dir",
        default="index",
        help="Directory to write index files.",
    )
    index_parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="SentenceTransformer model name for embeddings.",
    )
    index_parser.add_argument(
        "--embedding-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Embedding device for indexing (auto/cpu/cuda).",
    )
    index_parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Chunk size in characters.",
    )
    index_parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Chunk overlap in characters.",
    )
    index_parser.add_argument(
        "--min-chars",
        type=int,
        default=80,
        help="Skip chunks shorter than this many characters.",
    )
    index_parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size.",
    )
    index_parser.add_argument(
        "--max-chunks",
        type=int,
        default=50000,
        help="Optional cap for faster first indexing run (0 means no cap).",
    )
    index_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing index in --index-dir.",
    )
    index_parser.set_defaults(func=cmd_index)

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask questions against an existing index using a GGUF model.",
    )
    ask_parser.add_argument(
        "--index-dir",
        required=True,
        help="Directory containing chunks.jsonl and embeddings.npy.",
    )
    ask_parser.add_argument(
        "--model",
        required=True,
        help="Path to GGUF model file.",
    )
    ask_parser.add_argument(
        "--embedding-model",
        default="",
        help="Embedding model override. Defaults to model used during indexing.",
    )
    ask_parser.add_argument(
        "--question",
        default="",
        help="Single question. If omitted, starts interactive mode.",
    )
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of chunks to retrieve.",
    )
    ask_parser.add_argument(
        "--max-context-chars",
        type=int,
        default=1400,
        help="Max chars per retrieved chunk in the prompt.",
    )
    ask_parser.add_argument(
        "--n-ctx",
        type=int,
        default=8192,
        help="Model context length.",
    )
    ask_parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="GPU layers for llama.cpp (-1 = all possible).",
    )
    ask_parser.add_argument(
        "--n-threads",
        type=int,
        default=0,
        help="CPU threads for llama.cpp (0 = auto).",
    )
    ask_parser.add_argument(
        "--n-threads-batch",
        type=int,
        default=0,
        help="Batch/prompt threads for llama.cpp (0 = same as --n-threads).",
    )
    ask_parser.add_argument(
        "--n-batch",
        type=int,
        default=1024,
        help="Prompt batch size for llama.cpp.",
    )
    ask_parser.add_argument(
        "--flash-attn",
        action="store_true",
        help="Enable flash attention in llama.cpp (if supported).",
    )
    ask_parser.add_argument(
        "--no-offload-kqv",
        action="store_true",
        help="Disable K/Q/V offload to GPU.",
    )
    ask_parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum generation tokens.",
    )
    ask_parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature.",
    )
    ask_parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Generation top-p.",
    )
    ask_parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=1.15,
        help="Generation repeat penalty.",
    )
    ask_parser.add_argument(
        "--allow-general-knowledge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow fallback to general model knowledge when retrieval is weak (default: on).",
    )
    ask_parser.add_argument(
        "--general-fallback-threshold",
        type=float,
        default=0.72,
        help=(
            "If best retrieval score is below this value and --allow-general-knowledge "
            "is set, answer without local sources. Use 0 to disable score-based fallback."
        ),
    )
    ask_parser.add_argument(
        "--general-fallback-on-unknown",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When --allow-general-knowledge is set, fallback to a plain general answer "
            "if the RAG answer reports missing context."
        ),
    )
    ask_parser.set_defaults(func=cmd_ask)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "index" and args.max_chunks == 0:
        args.max_chunks = None
    args.func(args)


if __name__ == "__main__":
    main()
