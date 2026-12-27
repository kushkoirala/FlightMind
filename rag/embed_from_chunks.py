#!/usr/bin/env python3
"""Build embeddings.npy from an existing chunks.jsonl file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def fail(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def count_rows(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def iter_texts(path: Path):
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"invalid JSON at line {line_no}: {exc}")
            text = obj.get("text")
            if not isinstance(text, str):
                fail(f"missing/invalid text field at line {line_no}")
            yield text


def main() -> None:
    parser = argparse.ArgumentParser(description="Build embeddings for existing chunks.jsonl")
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        fail("sentence-transformers not installed")

    index_dir = Path(args.index_dir)
    chunks_path = index_dir / "chunks.jsonl"
    embeddings_path = index_dir / "embeddings.npy"
    settings_path = index_dir / "settings.json"

    if not chunks_path.exists():
        fail(f"missing: {chunks_path}")

    if embeddings_path.exists() and not args.overwrite:
        fail(f"embeddings already exist: {embeddings_path} (use --overwrite)")

    total_rows = count_rows(chunks_path)
    if total_rows <= 0:
        fail("no rows found in chunks.jsonl")

    print(f"rows={total_rows}")
    print(f"embedding_model={args.embedding_model}")

    if args.device == "auto":
        embedder = SentenceTransformer(args.embedding_model)
    else:
        embedder = SentenceTransformer(args.embedding_model, device=args.device)

    print(f"device={embedder.device}")

    batch_texts: list[str] = []
    write_row = 0
    embedding_batches: list[np.ndarray] = []
    emb_dim: int | None = None

    for text in iter_texts(chunks_path):
        batch_texts.append(text)
        if len(batch_texts) >= args.batch_size:
            batch_emb = embedder.encode(
                batch_texts,
                batch_size=args.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            batch_emb = np.asarray(batch_emb, dtype=np.float32)
            emb_dim = int(batch_emb.shape[1])
            embedding_batches.append(batch_emb)
            write_row += batch_emb.shape[0]
            batch_texts.clear()

            if write_row % 20000 == 0:
                print(f"written={write_row}/{total_rows}")

    if batch_texts:
        batch_emb = embedder.encode(
            batch_texts,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        batch_emb = np.asarray(batch_emb, dtype=np.float32)
        emb_dim = int(batch_emb.shape[1])
        embedding_batches.append(batch_emb)
        write_row += batch_emb.shape[0]

    if not embedding_batches:
        fail("embedding write failed")

    if write_row != total_rows:
        fail(f"row mismatch: wrote {write_row}, expected {total_rows}")

    embeddings = np.vstack(embedding_batches)
    np.save(embeddings_path, embeddings)

    settings = {}
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))

    settings.update(
        {
            "embedding_model": args.embedding_model,
            "batch_size": args.batch_size,
            "chunks_indexed": int(total_rows),
            "embedding_dim": int(emb_dim or 0),
            "built_from_existing_chunks": True,
            "embedding_device": str(embedder.device),
        }
    )
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    print("done")
    print(f"embeddings={embeddings_path}")
    print(f"settings={settings_path}")


if __name__ == "__main__":
    main()
