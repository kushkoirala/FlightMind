# RAG Implementation Record and 2x GB10 Scaling Plan

Last updated: February 15, 2026
Workspace: `rag`
Data root: `.\data`

## 1) Goal and Scope

This document captures:

1. What was implemented in this workspace for local RAG.
2. Why indexing wall-clock is long on the current machine.
3. How the same workload should be restructured for 2-node execution on NVIDIA GB10 systems.
4. A practical sharding + merge operating plan to reduce overall wall-clock.

## 2) Baseline Environment

Current workstation (single-node run):

- CPU: 2 x Intel Xeon Gold 5118 (24 physical cores / 48 logical processors total)
- RAM: 64 GB
- GPU: NVIDIA GeForce RTX 4060 (8 GB VRAM)
- OS shell: PowerShell

RAG runtime environment:

- Python venv at `.venv`
- `llama-cpp-python` rebuilt with CUDA support
- Verified runtime:
  - `llama-cpp-python` version `0.3.16`
  - `llama_cpp.llama_supports_gpu_offload() == True`

Model files present:

- `Llama-xLAM-2-8B-fc-r-Q4_K_M.gguf`
- `models\Qwen3-8B-Q4_K_M.gguf`

## 3) What Was Implemented

### 3.1 Core RAG CLI

`rag_cli.py` supports:

- `index`: ingest local `.jsonl`, `.txt`, `.md`, chunk text, compute embeddings, write index.
- `ask`: retrieve top-k context and answer with GGUF model via `llama.cpp`.

Index artifacts:

- `chunks.jsonl` (chunk metadata + text)
- `embeddings.npy` (dense vectors)
- `settings.json`

### 3.2 GPU LLM Inference Enablement

Completed:

- CUDA toolkit installed.
- `llama-cpp-python` rebuilt from source with CUDA backend enabled.
- GPU offload verified from runtime output.

Operational effect:

- LLM inference now runs with GPU offload (`--n-gpu-layers -1`) and no longer depends on CPU-only execution.

### 3.3 Model Switch and Persistent Behavior

- Added and validated usage of `Qwen3-8B-Q4_K_M.gguf`.
- Clarified persistent mode: `ask` without `--question` keeps model loaded for the entire interactive session.

### 3.4 RAG-to-General Fallback Logic

`ask` behavior was enhanced to support automatic fallback to general inference:

- If retrieval is empty and general fallback is allowed, answer from model general knowledge.
- If retrieval score is below threshold, skip local-context grounding.
- If grounded answer indicates missing context, re-run as general inference.

Relevant options:

- `--allow-general-knowledge`
- `--general-fallback-threshold`
- `--general-fallback-on-unknown` / `--no-general-fallback-on-unknown`

### 3.5 Indexing Controls Added for Performance

`index` was extended with:

- `--embedding-device {auto,cpu,cuda}`
- `--exclude-glob` (repeatable absolute-path glob exclusion)

Operational effect:

- GPU can be forced for embedding.
- Duplicate or low-value corpus mirrors can be excluded to reduce wall-clock and index size.

## 4) Dataset Assessment and Tuning Decisions

Observed dataset footprint:

- Total files under `.\data`: ~94,440 files, ~8.04 GB
- Supported by current pipeline (`.jsonl/.txt/.md`): ~93,991 files, ~1.832 GB

Full-folder document scan (supported formats):

- Documents seen: `616,070`

Chunk estimates before exclusions:

- `chunk-size 900 / overlap 120`: `2,756,093`
- `chunk-size 1100 / overlap 120`: `2,274,365`
- `chunk-size 1200 / overlap 120`: `2,101,932`
- `chunk-size 1400 / overlap 140`: `1,860,035`

Batch sweep for embeddings on RTX 4060 indicated best behavior near:

- `--batch-size 384` for stable throughput on this machine

Chosen full-index profile:

- `--chunk-size 1200`
- `--chunk-overlap 120`
- `--min-chars 80`
- `--batch-size 384`
- `--embedding-device cuda`

Applied exclusions to remove obvious duplicates/redundant mirrors:

- `.\data\finetune\*.txt`
- `.\data\raw\metar\all_metars.txt`
- `.\data\raw\ntsb\narratives\avall_narratives_narratives.txt`
- `.\data\raw\fineweb_edu_sample\sample_10k.jsonl`
- `.\data\raw\faa_regulations\txt\14cfr_combined.txt`
- `.\data\raw\faa_handbooks\txt\*.txt`

Estimated workload after exclusions:

- Documents: `606,050`
- Chunks: `1,563,859`
- Expected index footprint: ~`3.58 GB`

## 5) Current Full Ingest Run (RTX 4060)

Active process:

- Command: `rag_cli.py index ... --index-dir index\full_optimized`
- PID: `47584`
- Logs:
  - `logs\index_full_optimized_20260214_231659.out.log`
  - `logs\index_full_optimized_20260214_231659.err.log`

Observed runtime behavior:

- GPU utilization near saturation during embedding phases.
- Current throughput sample: about `12.8 chunks/sec` (~`46k chunks/hour`).
- At this observed rate, one-node completion is on the order of ~`30+ hours`.

## 6) Why This Takes Long

The dominant factor is total work volume times per-chunk processing cost:

`Total wall-clock ~= total_chunks / effective_chunks_per_sec + finalize_overhead`

For this pipeline, each chunk requires:

1. Source parsing and normalization.
2. Chunk segmentation logic.
3. JSON serialization and metadata write.
4. Embedding tokenization + forward pass.
5. Final array stacking and `embeddings.npy` write.

This means real throughput is lower than raw embedding-only benchmark numbers.

## 7) How This Changes on 2x NVIDIA GB10 Systems

Official NVIDIA references (DGX Spark/GB10):

- Hardware overview: https://docs.nvidia.com/dgx/dgx-spark/hardware.html
- Spark stacking (2-system virtual cluster): https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html
- Product specs overview: https://www.nvidia.com/en-us/products/workstations/dgx-spark/

Relevant GB10 characteristics for this workload:

- Higher AI throughput than RTX 4060 class hardware.
- Large unified memory (128 GB LPDDR5x) reduces batch-memory pressure.
- Built-in path for two-system interconnect and distributed operation.

Important point:

- The second node helps only if the indexing workflow is parallelized by shard.
- Simply connecting two systems without splitting the workload does not materially reduce wall-clock.

## 8) Recommended 2-Node Sharding + Merge Plan

### 8.1 Design Principles

- Keep both nodes busy with independent shard jobs.
- Keep index settings identical across nodes.
- Merge only after both shard indexes are complete.
- Avoid cross-node synchronization during the long embedding loop.

### 8.2 Prerequisites on Both Nodes

- Same Python package versions.
- Same embedding model (`BAAI/bge-small-en-v1.5`).
- Same `rag_cli.py` revision.
- Same chunk settings and exclusion globs.
- Verified local write bandwidth to each node's local NVMe.

### 8.3 Shard Construction

Preferred method:

1. Build one canonical file manifest from the data root using the same exclusion globs.
2. Estimate cost per file (size-based or fast line-count proxy for JSONL).
3. Greedy bin-pack into shard A and shard B to equalize estimated chunk count.
4. Materialize shard roots (symlinks/junctions or manifest-driven ingestion).

Target:

- Each shard should carry approximately 50% of total estimated chunks.

### 8.4 Run Indexing on Both Nodes

Node A and Node B each run:

- Same index parameters.
- Different shard input root.
- Different output index directory (`index_shard_a`, `index_shard_b`).

### 8.5 Merge Procedure

Merge node steps:

1. Load shard A/B `settings.json` and assert setting parity.
2. Concatenate metadata rows with ID rebase:
   - keep A IDs as-is
   - offset B IDs by `len(A)`
3. Concatenate embedding matrices row-wise in identical order.
4. Write merged:
   - `chunks.jsonl`
   - `embeddings.npy`
   - merged `settings.json`
5. Validate:
   - `embeddings.shape[0] == metadata_rows`
   - retrieval smoke tests return expected sources from both shards.

### 8.6 Failure Handling

- If one shard fails, rerun only that shard.
- Merge is deterministic and restartable.
- Keep shard outputs immutable after completion to ensure reproducibility.

## 9) Expected Timeline with 2x GB10

Using current measured single-node baseline as calibration and applying realistic distributed efficiency:

- Conservative: about `10 to 11 hours` total
- Likely: about `7 to 8 hours` total
- Aggressive: about `6 to 6.5 hours` total

These ranges include:

- Both shard index runs
- Artifact transfer/collection
- Merge and validation

## 10) Operational Checklist for the 2-Node Cutover

1. Freeze code + dependency versions.
2. Produce canonical manifest + deterministic shard assignment.
3. Run a small dual-node pilot (`~50k chunks`) to validate merge and quality.
4. Run full dual-node indexing.
5. Merge shard indexes and run retrieval QA.
6. Promote merged index as production index.

## 11) Key Takeaways

- The current single RTX 4060 run is functioning correctly; long wall-clock is expected from workload size.
- The largest wall-clock reduction comes from parallel sharding across two stronger nodes.
- Two GB10 systems can reduce this job from roughly day-scale to same-day completion when sharding and merge are implemented correctly.
