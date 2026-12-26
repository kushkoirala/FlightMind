"""
Shared backend singleton for heavy ML resources.

This module holds the LLM, embeddings, and embedding model as module-level
globals shared across all Reflex sessions. These objects are too large to
store per-session in rx.State (which must be serializable).
"""

from __future__ import annotations

import gc
import os
import re
import sys
import threading
from pathlib import Path
from typing import Dict, Generator, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Add the rag/ folder to sys.path so we can import rag_cli
# ---------------------------------------------------------------------------
_RAG_ROOT = str(Path(__file__).resolve().parents[2])  # the rag/ folder
if _RAG_ROOT not in sys.path:
    sys.path.insert(0, _RAG_ROOT)

from rag_cli import (
    load_index,
    retrieve,
    build_prompt,
    build_general_prompt,
    answer_indicates_missing_context,
)

# ---------------------------------------------------------------------------
# Configuration (mirrors rag_ui.py CLI defaults)
# ---------------------------------------------------------------------------
CONFIG = {
    "index_dir": os.environ.get("RAG_INDEX_DIR", str(Path(__file__).resolve().parents[2] / "index" / "full_optimized")),
    "model_path": os.environ.get("RAG_MODEL_PATH", str(Path(__file__).resolve().parents[2] / "models" / "Qwen3-8B-Q4_K_M.gguf")),
    "n_ctx": 8192,
    "n_gpu_layers": -1,
    "flash_attn": True,
}

DEFAULTS = dict(
    top_k=8,
    max_context_chars=1400,
    max_tokens=512,
    temperature=0.0,
    top_p=0.9,
    repeat_penalty=1.15,
    allow_general_knowledge=True,
    general_fallback_threshold=0.72,
)

# ---------------------------------------------------------------------------
# Module-level singleton state
# ---------------------------------------------------------------------------
_backend: Dict = {
    "embeddings": None,
    "metadata": None,
    "settings": {},
    "embedder": None,
    "llm": None,
    "status": "stopped",   # stopped | loading | ready
    "status_msg": "",
    "chunk_count": 0,
}
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Public accessors
# ---------------------------------------------------------------------------
def get_status() -> str:
    return _backend["status"]


def get_status_msg() -> str:
    return _backend["status_msg"]


def get_chunk_count() -> int:
    return _backend["chunk_count"]


def is_ready() -> bool:
    return _backend["status"] == "ready"


# ---------------------------------------------------------------------------
# Load / Unload
# ---------------------------------------------------------------------------
def do_load() -> None:
    """Load index, embedding model, and LLM. Call from a background thread."""
    import torch
    from sentence_transformers import SentenceTransformer
    from llama_cpp import Llama

    try:
        _backend["status"] = "loading"
        _backend["status_msg"] = "Loading index..."

        index_dir = Path(CONFIG["index_dir"])
        embeddings, metadata, settings = load_index(index_dir)

        _backend["embeddings"] = embeddings
        _backend["metadata"] = metadata
        _backend["settings"] = settings
        _backend["chunk_count"] = len(metadata)
        _backend["status_msg"] = (
            f"Index loaded ({len(metadata):,} chunks). Loading embedding model..."
        )

        emb_model = settings.get("embedding_model", "BAAI/bge-small-en-v1.5")
        _backend["embedder"] = SentenceTransformer(emb_model)
        _backend["status_msg"] = "Embedding model loaded. Loading LLM..."

        cpu_count = os.cpu_count() or 8
        n_threads = min(16, max(4, cpu_count // 3))
        llama_kwargs = dict(
            model_path=CONFIG["model_path"],
            n_ctx=CONFIG["n_ctx"],
            n_gpu_layers=CONFIG["n_gpu_layers"],
            n_batch=1024,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            verbose=False,
        )
        if CONFIG["flash_attn"]:
            llama_kwargs["flash_attn"] = True

        try:
            _backend["llm"] = Llama(**llama_kwargs)
        except OSError:
            llama_kwargs.pop("flash_attn", None)
            _backend["status_msg"] = "Retrying without flash attention..."
            _backend["llm"] = Llama(**llama_kwargs)

        _backend["status"] = "ready"
        _backend["status_msg"] = ""
        print("Backend ready.")

    except Exception as e:
        _backend["status"] = "stopped"
        _backend["status_msg"] = f"Load failed: {e}"
        print(f"Load error: {e}")


def do_unload() -> None:
    """Free all heavy resources. Properly closes numpy mmap on Windows."""
    _backend["status"] = "stopped"
    _backend["llm"] = None
    _backend["embedder"] = None

    # Explicitly close the numpy memmap to prevent [Errno 22] on Windows
    emb = _backend.get("embeddings")
    if emb is not None and isinstance(emb, np.memmap):
        if hasattr(emb, "_mmap") and emb._mmap is not None:
            try:
                emb._mmap.close()
            except Exception:
                pass
        del emb

    _backend["embeddings"] = None
    _backend["metadata"] = None
    _backend["settings"] = {}
    _backend["chunk_count"] = 0
    _backend["status_msg"] = ""

    gc.collect()

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    print("Backend unloaded.")


# ---------------------------------------------------------------------------
# Streaming generation
# ---------------------------------------------------------------------------
def generate_streaming(
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    repeat_penalty: float,
) -> Generator[str, None, None]:
    """
    Yield tokens one at a time from llama_cpp. Caller must hold _lock.
    Strips <think>...</think> blocks during streaming.
    """
    llm = _backend["llm"]
    stream = llm.create_completion(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty,
        stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
        stream=True,
    )

    in_think = False
    buffer = ""

    for chunk in stream:
        token = chunk["choices"][0]["text"]
        buffer += token

        while True:
            if in_think:
                end_idx = buffer.find("</think>")
                if end_idx >= 0:
                    buffer = buffer[end_idx + len("</think>"):].lstrip()
                    in_think = False
                else:
                    break
            else:
                start_idx = buffer.find("<think>")
                if start_idx >= 0:
                    before = buffer[:start_idx]
                    if before:
                        yield before
                    buffer = buffer[start_idx + len("<think>"):]
                    in_think = True
                else:
                    # Keep last 7 chars in case "<think>" is split across tokens
                    safe_len = len(buffer) - 7
                    if safe_len > 0:
                        yield buffer[:safe_len]
                        buffer = buffer[safe_len:]
                    break

    # Flush remaining buffer
    if buffer and not in_think:
        yield buffer


# ---------------------------------------------------------------------------
# Sources formatting
# ---------------------------------------------------------------------------
def _format_sources(
    retrieved: List[Dict], used_retrieved: bool, fallback_reason: str
) -> str:
    if used_retrieved and retrieved:
        lines = []
        for item in retrieved:
            rank = item.get("rank", 0)
            score = item.get("score", 0.0)
            source = item.get("source") or "unknown"
            domain = item.get("domain") or "unknown"
            fname = Path(item.get("file", "")).name
            line_no = item.get("line", "")
            lines.append(
                f"**[{rank}]** score={score:.4f} | {domain} "
                f"| `{fname}:{line_no}` | source={source}"
            )
        return "\n\n".join(lines)
    else:
        md = "*No local sources used*"
        if fallback_reason:
            md += f" ({fallback_reason})"
        return md


# ---------------------------------------------------------------------------
# Full answer pipeline (streaming)
# ---------------------------------------------------------------------------
def answer_question_streaming(
    question: str,
    top_k: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    repeat_penalty: float,
    max_context_chars: int,
    allow_general: bool,
    fallback_threshold: float,
) -> Generator[Tuple[str, bool, str], None, None]:
    """
    Generator yielding (token, is_done, sources_md) tuples.
    Token-by-token for streaming; final yield has is_done=True.
    """
    retrieved = retrieve(
        query=question,
        embeddings=_backend["embeddings"],
        metadata=_backend["metadata"],
        embedder=_backend["embedder"],
        top_k=top_k,
    )

    fallback_reason = ""
    used_retrieved = bool(retrieved)

    if not retrieved:
        if not allow_general:
            yield ("No retrieval results found.", True, "*No sources available*")
            return
        used_retrieved = False
        fallback_reason = "no retrieval hits"
    else:
        best_score = retrieved[0]["score"]
        if (
            allow_general
            and fallback_threshold > 0
            and best_score < fallback_threshold
        ):
            used_retrieved = False
            fallback_reason = (
                f"low retrieval score ({best_score:.4f} < {fallback_threshold:.4f})"
            )

    if used_retrieved:
        prompt = build_prompt(
            question=question,
            retrieved=retrieved,
            max_context_chars=max_context_chars,
            allow_general_knowledge=False,
        )
    else:
        prompt = build_general_prompt(question)

    sources_md = _format_sources(retrieved, used_retrieved, fallback_reason)

    # Stream generation with lock
    full_answer = ""
    with _lock:
        for token in generate_streaming(
            prompt, max_tokens, temperature, top_p, repeat_penalty
        ):
            full_answer += token
            yield (token, False, sources_md)

    # Check if RAG answer indicates missing context -> fallback to general
    if (
        used_retrieved
        and allow_general
        and answer_indicates_missing_context(full_answer)
    ):
        fallback_reason = "RAG answer reported insufficient context"
        sources_md = (
            "*No local sources used* (RAG answer reported insufficient context)"
        )
        yield ("\n\n---\n*Retrying with general knowledge...*\n\n", False, sources_md)

        full_answer = ""
        with _lock:
            for token in generate_streaming(
                build_general_prompt(question),
                max_tokens,
                temperature,
                top_p,
                repeat_penalty,
            ):
                full_answer += token
                yield (token, False, sources_md)

    yield ("", True, sources_md)
