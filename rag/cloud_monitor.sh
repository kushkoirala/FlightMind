#!/bin/bash
# Monitor cloud indexing, download results, destroy instance
# Run this locally — it polls the remote until done

SSH_HOST="${VASTAI_SSH_HOST:-ssh7.vast.ai}"
SSH_PORT="${VASTAI_SSH_PORT:?Set VASTAI_SSH_PORT to the SSH port of your Vast.ai instance}"
INSTANCE_ID="${VASTAI_INSTANCE_ID:?Set VASTAI_INSTANCE_ID to your Vast.ai instance ID}"
VASTAI="${VASTAI_CLI:-vastai}"
LOCAL_DIR="${RAG_INDEX_DIR:-$(cd "$(dirname "$0")" && pwd)/index/full_optimized}"
SSH_OPTS="-o StrictHostKeyChecking=no -o ConnectTimeout=10"

echo "=== Cloud Index Monitor ==="
echo "Started: $(date)"
echo "Polling every 60s until tmux session 'index' ends..."

# Phase 1: Poll until indexing completes
while true; do
    # Check if tmux session still exists
    tmux_check=$(ssh $SSH_OPTS -p $SSH_PORT root@$SSH_HOST 'tmux has-session -t index 2>&1 && echo "RUNNING" || echo "DONE"' 2>/dev/null | grep -o 'RUNNING\|DONE')

    if [ "$tmux_check" = "DONE" ]; then
        echo ""
        echo "$(date) — Indexing job FINISHED"
        break
    fi

    # Show progress
    chunks=$(ssh $SSH_OPTS -p $SSH_PORT root@$SSH_HOST 'wc -l < /workspace/index_full/chunks.jsonl 2>/dev/null || echo 0' 2>/dev/null | tr -d '[:space:]')
    echo "$(date +%H:%M:%S) — chunks: $chunks — RUNNING"
    sleep 60
done

# Phase 2: Verify output files exist
echo ""
echo "=== Verifying output files ==="
ssh $SSH_OPTS -p $SSH_PORT root@$SSH_HOST 'ls -lh /workspace/index_full/' 2>/dev/null
file_check=$(ssh $SSH_OPTS -p $SSH_PORT root@$SSH_HOST 'test -f /workspace/index_full/embeddings.npy && test -f /workspace/index_full/chunks.jsonl && test -f /workspace/index_full/settings.json && echo "OK" || echo "MISSING"' 2>/dev/null | tr -d '[:space:]')

if [ "$file_check" != "OK" ]; then
    echo "ERROR: Index files missing! Check the log:"
    ssh $SSH_OPTS -p $SSH_PORT root@$SSH_HOST 'tail -30 /workspace/index_log.txt' 2>/dev/null
    echo "NOT destroying instance — investigate manually."
    exit 1
fi

# Phase 3: Show validation from the log
echo ""
echo "=== Log tail ==="
ssh $SSH_OPTS -p $SSH_PORT root@$SSH_HOST 'tail -20 /workspace/index_log.txt' 2>/dev/null

# Phase 4: Download files
echo ""
echo "=== Downloading index files to $LOCAL_DIR ==="
echo "$(date) — Starting download..."

scp $SSH_OPTS -P $SSH_PORT root@$SSH_HOST:/workspace/index_full/settings.json "$LOCAL_DIR/" 2>&1
echo "$(date) — settings.json done"

scp $SSH_OPTS -P $SSH_PORT root@$SSH_HOST:/workspace/index_full/chunks.jsonl "$LOCAL_DIR/" 2>&1
echo "$(date) — chunks.jsonl done"

scp $SSH_OPTS -P $SSH_PORT root@$SSH_HOST:/workspace/index_full/embeddings.npy "$LOCAL_DIR/" 2>&1
echo "$(date) — embeddings.npy done"

# Phase 5: Validate local files
echo ""
echo "=== Local file verification ==="
ls -lh "$LOCAL_DIR/"

# Phase 6: Stop instance (not destroy — can restart later)
echo ""
echo "=== Stopping instance $INSTANCE_ID ==="
"$VASTAI" stop instance $INSTANCE_ID 2>&1
echo "$(date) — Instance stopped. Billing stopped."

echo ""
echo "=== ALL DONE ==="
echo "Index files are in: $LOCAL_DIR"
echo "To restart later: vastai start instance $INSTANCE_ID"
echo "To destroy permanently: vastai destroy instance $INSTANCE_ID"
echo "Finished: $(date)"
