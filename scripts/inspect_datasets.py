from datasets import load_from_disk, Audio
import json
import os

DATA_ROOT = os.environ.get(
    "FLIGHTMIND_DATA_RAW",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))

DATASETS = {
    "aviation_dataset": os.path.join(DATA_ROOT, "aircraft_performance/aviation_dataset"),
    "atc_dataset":      os.path.join(DATA_ROOT, "atc_transcripts/atc_dataset"),
    "atco2_1h":         os.path.join(DATA_ROOT, "atc_transcripts/atco2_1h"),
    "atcosim":          os.path.join(DATA_ROOT, "atc_transcripts/atcosim"),
    "uwb_atcc":         os.path.join(DATA_ROOT, "atc_transcripts/uwb_atcc"),
}

SEP = "=" * 80

def safe_preview(split, n=2):
    """Get first n rows, skipping audio columns that need decoding."""
    # Identify audio columns
    audio_cols = [c for c, f in split.features.items() if isinstance(f, Audio)]
    text_cols  = [c for c in split.column_names if c not in audio_cols]

    if audio_cols:
        print(f"  (Audio columns skipped in preview: {audio_cols})")

    for i in range(min(n, split.num_rows)):
        display = {}
        for col in text_cols:
            val = split[i][col] if len(audio_cols) == 0 else split.select_columns(text_cols)[i][col]
            s = repr(val)
            if len(s) > 300:
                s = s[:300] + "..."
            display[col] = s
        for col in audio_cols:
            display[col] = "<audio blob>"
        print(f"    [{i}] {display}")


for name, path in DATASETS.items():
    print(f"\n{SEP}")
    print(f"  DATASET: {name}")
    print(f"  PATH:    {path}")
    print(SEP)

    try:
        ds = load_from_disk(path)
    except Exception as e:
        print(f"  [ERROR] load_from_disk failed: {e}")
        continue

    # --- DatasetDict ----------------------------------------------------------
    if hasattr(ds, "keys"):
        print(f"  Type:   DatasetDict")
        print(f"  Splits: {list(ds.keys())}")
        for split_name in ds:
            split = ds[split_name]
            print(f"\n  --- split: {split_name} ({split.num_rows:,} rows) ---")
            print(f"  Columns ({len(split.column_names)}): {split.column_names}")
            print(f"  Features: {split.features}")
            print(f"  First 2 rows:")
            safe_preview(split)
    # --- Single Dataset -------------------------------------------------------
    else:
        print(f"  Type:    Dataset")
        print(f"  Rows:    {ds.num_rows:,}")
        print(f"  Columns ({len(ds.column_names)}): {ds.column_names}")
        print(f"  Features: {ds.features}")
        print(f"  First 2 rows:")
        safe_preview(ds)

print(f"\n{SEP}")
print("  DONE")
print(SEP)
