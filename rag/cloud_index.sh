#!/bin/bash
# Cloud indexing script for Vast.ai H100 instance
# Run this after uploading flightmind_data_full.tar.gz and rag_cli.py
set -eu

echo "=== FlightMind RAG Cloud Indexing ==="
echo "Started: $(date -Iseconds)"

# Activate venv if present (vastai/pytorch image)
source /venv/main/bin/activate 2>/dev/null || true

# 1. Extract data
echo "[1/5] Extracting data..."
cd /workspace
tar xzf flightmind_data_full.tar.gz
echo "Files extracted: $(find data/ -type f | wc -l)"

# 2. Install dependencies (pyarrow for .arrow support)
echo "[2/5] Installing dependencies..."
pip install --quiet sentence-transformers numpy tqdm pyarrow

# 3. Verify GPU
echo "[3/5] Verifying GPU..."
python3 -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

# 4. Run full indexing
echo "[4/5] Running full index build..."
echo "Start time: $(date -Iseconds)"

python3 rag_cli.py index \
  --input /workspace/data \
  --index-dir /workspace/index_full \
  --max-chunks 0 \
  --chunk-size 1200 \
  --chunk-overlap 120 \
  --min-chars 80 \
  --batch-size 2048 \
  --embedding-device cuda \
  --exclude-glob '*/finetune/*.txt' \
  --exclude-glob '*/metar/all_metars.txt' \
  --exclude-glob '*/ntsb/narratives/avall_narratives_narratives.txt' \
  --exclude-glob '*/fineweb_edu_sample/sample_10k.jsonl' \
  --exclude-glob '*/faa_regulations/txt/14cfr_combined.txt' \
  --exclude-glob '*/faa_handbooks/txt/*.txt'

echo "End time: $(date -Iseconds)"

# 5. Validate output
echo "[5/5] Validating index..."
python3 -c "
import numpy as np, json
from pathlib import Path

idx = Path('/workspace/index_full')
emb = np.load(idx / 'embeddings.npy', mmap_mode='r')
chunks = sum(1 for _ in open(idx / 'chunks.jsonl'))
settings = json.loads((idx / 'settings.json').read_text())

print(f'Chunks: {chunks}')
print(f'Embeddings shape: {emb.shape}')
print(f'Match: {emb.shape[0] == chunks}')
print(f'Settings: {json.dumps(settings, indent=2)}')

assert emb.shape[0] == chunks, 'MISMATCH between embeddings and chunks!'
print('VALIDATION PASSED')
"

echo ""
echo "=== DONE ==="
echo "Index files ready for download in /workspace/index_full/"
ls -lh /workspace/index_full/
