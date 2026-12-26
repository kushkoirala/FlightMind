# Local RAG with Your GGUF Model

`rag_cli.py` is a local Retrieval-Augmented Generation (RAG) pipeline for aviation data.

## What RAG Means Here

- **Generator**: `Qwen3-8B-Q4_K_M.gguf` (4.68 GB, Q4_K_M quantization)
- **Knowledge base**: `.\data` — 94,201 files across 9 domains
- **Embedding model**: `BAAI/bge-small-en-v1.5` (384-dim vectors, 33M params)
- At question time:
  1. The question is embedded into a 384-dim vector.
  2. Top-k similar chunks are retrieved via cosine similarity.
  3. Those chunks are injected into a ChatML prompt and sent to Qwen3 for generation.
  4. If retrieval is weak, the model falls back to its general knowledge.

Without RAG, the model only uses what it learned during training.
With RAG, it can answer based on your local dataset.

## Current Index

The full production index lives in `index\full_optimized\`:

| File | Size | Description |
|------|------|-------------|
| `chunks.jsonl` | 4.0 GB | 4,608,589 text chunks |
| `embeddings.npy` | 6.6 GB | float32 vectors (4608589 x 384) |
| `settings.json` | 269 B | Index metadata and build settings |

Built on Vast.ai H100 with these indexing parameters:
- `--chunk-size 1200` chars per chunk
- `--chunk-overlap 120` chars overlap between chunks
- `--min-chars 80` minimum chunk length to keep
- `--batch-size 2048` embeddings per GPU batch

## Supported File Types

| Extension | Handler |
|-----------|---------|
| `.jsonl` | Extracts `text`/`content`/`body` field from each JSON line |
| `.txt` | Full file text |
| `.md` | Full file text |
| `.csv` | Each row → `"key: value; key: value"` text |
| `.arrow` | Apache Arrow / HuggingFace datasets — extracts text columns |

## 1) Environment Setup

From `rag`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Build an Index

```powershell
python rag_cli.py index `
  --input .\data `
  --index-dir index\full_optimized `
  --max-chunks 0
```

### Index Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--input` | (required) | Files or directories to index |
| `--index-dir` | `index` | Output directory for index files |
| `--embedding-model` | `BAAI/bge-small-en-v1.5` | HuggingFace embedding model name |
| `--embedding-device` | `auto` | `cuda`, `cpu`, or `auto` |
| `--chunk-size` | `1200` | Max characters per chunk |
| `--chunk-overlap` | `120` | Overlap between consecutive chunks |
| `--min-chars` | `80` | Discard chunks shorter than this |
| `--batch-size` | `64` | Embedding batch size (increase for GPU — use 2048 on H100, 384 on RTX 4060) |
| `--max-chunks` | `50000` | Stop after N chunks (0 = unlimited) |
| `--exclude-glob` | (none) | Glob patterns for files to skip (can repeat) |
| `--overwrite` | off | Overwrite existing index |

## 3) Ask Questions

### Recommended Profile (RTX 4060, Qwen3-8B)

```powershell
python rag_cli.py ask `
  --index-dir index\full_optimized `
  --model models\Qwen3-8B-Q4_K_M.gguf `
  --n-gpu-layers -1 `
  --flash-attn `
  --top-k 8 `
  --n-ctx 8192 `
  --question "What are the standard cruising altitudes for eastbound IFR flights?"
```

### Interactive Mode

```powershell
python rag_cli.py ask `
  --index-dir index\full_optimized `
  --model models\Qwen3-8B-Q4_K_M.gguf `
  --n-gpu-layers -1 `
  --flash-attn
```

Type questions continuously; use `exit` to quit. The LLM stays loaded for the whole session.

### Disable General Knowledge Fallback

By default the model falls back to its training knowledge when retrieval scores are low. To force strict RAG-only answers:

```powershell
python rag_cli.py ask `
  --index-dir index\full_optimized `
  --model models\Qwen3-8B-Q4_K_M.gguf `
  --n-gpu-layers -1 `
  --flash-attn `
  --no-allow-general-knowledge
```

### Generation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--top-k` | `8` | Number of chunks to retrieve |
| `--max-context-chars` | `1400` | Max chars per chunk injected into prompt |
| `--n-ctx` | `8192` | Model context window (Qwen3 supports up to 40960) |
| `--n-gpu-layers` | `-1` | Layers offloaded to GPU (-1 = all) |
| `--n-threads` | auto | CPU threads (auto = cpu_count/3 with GPU) |
| `--n-threads-batch` | auto | Batch processing threads |
| `--n-batch` | `1024` | Prompt processing batch size |
| `--flash-attn` | off | Enable flash attention (recommended for RTX 4060+) |
| `--no-offload-kqv` | off | Disable KV cache GPU offload (use if VRAM-limited) |
| `--max-tokens` | `512` | Maximum generation tokens |
| `--temperature` | `0.0` | Generation temperature (0 = deterministic) |
| `--top-p` | `0.9` | Nucleus sampling threshold |
| `--repeat-penalty` | `1.15` | Penalty against repeating tokens |

### General Knowledge Fallback Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--allow-general-knowledge` / `--no-allow-general-knowledge` | on | Allow model to use training knowledge when retrieval is weak |
| `--general-fallback-threshold` | `0.72` | If best retrieval score < this, skip RAG and use general knowledge |
| `--general-fallback-on-unknown` / `--no-general-fallback-on-unknown` | on | Re-answer without RAG if the RAG answer says "I don't know" |

## Prompt Format

The pipeline uses Qwen3's ChatML format with thinking mode disabled:

```
<|im_start|>system
You are an aviation assistant using RAG...<|im_end|>
<|im_start|>user
Question: ...
Context: [retrieved chunks]<|im_end|>
<|im_start|>assistant
<think>
</think>
[answer generated here]
```

The `<think></think>` prefix disables Qwen3's chain-of-thought reasoning for faster, more direct answers. Stop tokens (`<|im_end|>`, `<|endoftext|>`) ensure the model stops after one answer.

## Tuning Tips

- **More precise answers**: Lower `--top-k` (4-6) to reduce noise from weakly-related chunks
- **Broader coverage**: Raise `--top-k` (10-12) for questions spanning multiple domains
- **Longer answers**: Increase `--max-tokens` (768-1024) and `--max-context-chars` (2000)
- **Creative/exploratory answers**: Raise `--temperature` to 0.3-0.5
- **Strict factual**: Keep `--temperature 0.0` and `--no-allow-general-knowledge`
- **Faster inference**: Enable `--flash-attn`, use `--n-gpu-layers -1`
- **Low VRAM**: Reduce `--n-ctx` (4096), add `--no-offload-kqv`, reduce `--n-gpu-layers`

## VRAM Budget (RTX 4060 — 8 GB)

| Component | Approximate Size |
|-----------|-----------------|
| Qwen3-8B Q4_K_M model weights | ~4.7 GB |
| KV cache (8192 ctx, FP16) | ~1.1 GB |
| Overhead + embeddings (in-flight) | ~0.5 GB |
| **Total** | **~6.3 GB** |

This leaves headroom. If you increase `--n-ctx` beyond ~16384, you may run out of VRAM; in that case add `--no-offload-kqv` or reduce `--n-gpu-layers`.

## Current Limitations

- Simple dense retrieval over normalized embeddings (no reranking).
- No structured SQL-style querying of tabular data.
- Embedding search is brute-force (np.dot) — fast enough for ~5M chunks but a vector DB would scale better.
- CSV rows are concatenated as flat text; no column-aware filtering.
