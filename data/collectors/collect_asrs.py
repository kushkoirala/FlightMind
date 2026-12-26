#!/usr/bin/env python3
"""
ASRS (Aviation Safety Reporting System) Collector for FlightMind

Downloads ASRS incident reports from HuggingFace (elihoole/asrs-aviation-reports)
and converts them into FlightMind instruction-following format (JSONL + TXT).

Each ASRS report contains:
  - Pilot/controller narratives (free-text incident descriptions)
  - Callback narratives (follow-up interviews)
  - Synopsis (brief summary)
  - Metadata (aircraft, phase, location, anomaly type, etc.)

Output: data/finetune/asrs_safety_reports.{jsonl,txt}

Author: Kushal Koirala (with Claude Code)
Date: February 2026
"""

import json
import random
import sys
from pathlib import Path

random.seed(42)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are FlightMind, an aviation AI copilot for the AIDA autonomous flight system. "
    "You have extensive knowledge of aviation safety, incident analysis, and operational procedures."
)

# Query templates for safety-related questions
SAFETY_QUERY_TEMPLATES = [
    "Tell me about a safety incident involving {topic}.",
    "What happened in this {event_type} event?",
    "Describe this aviation safety report.",
    "Explain this incident report.",
    "What are the safety lessons from this event?",
    "Analyze this safety report and identify contributing factors.",
    "What went wrong in this situation?",
    "Summarize this aviation incident.",
    "What can pilots learn from this event?",
    "Describe the safety implications of this report.",
]

# Templates for asking about specific aspects
DETAIL_QUERY_TEMPLATES = [
    "What happened during the {phase} phase of this flight?",
    "Describe the {anomaly} event at {location}.",
    "What factors contributed to this {event_type} incident?",
    "Explain what happened with the {aircraft} near {location}.",
]

# Templates for asking for analysis
ANALYSIS_QUERY_TEMPLATES = [
    "What were the contributing factors in this incident?",
    "What corrective actions were taken?",
    "How was this situation resolved?",
    "What human factors were involved?",
]


def build_context(row):
    """Build a compact context string from ASRS metadata fields."""
    parts = []

    aircraft = row.get("Aircraft 1.2_Make Model Name", "").strip()
    if aircraft:
        parts.append(f"AIRCRAFT: {aircraft}")

    phase = row.get("Aircraft 1.9_Flight Phase", "").strip()
    if phase:
        parts.append(f"PHASE: {phase}")

    location = row.get("Place_Locale Reference", "").strip()
    state = row.get("Place.1_State Reference", "").strip()
    if location:
        loc_str = location
        if state:
            loc_str += f", {state}"
        parts.append(f"LOCATION: {loc_str}")

    alt = row.get("Place.5_Altitude.MSL.Single Value", "").strip()
    if alt:
        try:
            parts.append(f"ALT: {int(float(alt))}ft MSL")
        except (ValueError, TypeError):
            pass

    conditions = row.get("Environment_Flight Conditions", "").strip()
    if conditions:
        parts.append(f"CONDITIONS: {conditions}")

    anomaly = row.get("Events_Anomaly", "").strip()
    if anomaly:
        # Truncate long anomaly strings
        if len(anomaly) > 120:
            anomaly = anomaly[:120] + "..."
        parts.append(f"EVENT: {anomaly}")

    far_part = row.get("Aircraft 1.5_Operating Under FAR Part", "").strip()
    if far_part:
        parts.append(f"FAR: {far_part}")

    return " | ".join(parts) if parts else ""


def pick_query(row):
    """Pick an appropriate query template based on available metadata."""
    anomaly = row.get("Events_Anomaly", "").strip()
    phase = row.get("Aircraft 1.9_Flight Phase", "").strip()
    location = row.get("Place_Locale Reference", "").strip()
    aircraft = row.get("Aircraft 1.2_Make Model Name", "").strip()

    # Try detail queries if we have enough metadata
    if phase and anomaly and location and random.random() < 0.3:
        tmpl = random.choice(DETAIL_QUERY_TEMPLATES)
        return tmpl.format(
            phase=phase, anomaly=anomaly.split(";")[0].strip(),
            event_type=anomaly.split(";")[0].strip(),
            location=location, aircraft=aircraft or "aircraft"
        )

    # Analysis queries sometimes
    if random.random() < 0.2:
        return random.choice(ANALYSIS_QUERY_TEMPLATES)

    # Default safety queries
    tmpl = random.choice(SAFETY_QUERY_TEMPLATES)
    topic = anomaly.split(";")[0].strip() if anomaly else "this flight"
    event_type = anomaly.split(";")[0].strip() if anomaly else "safety"
    return tmpl.format(topic=topic, event_type=event_type)


def build_response(row):
    """Build the assistant response from narrative fields."""
    parts = []

    synopsis = row.get("Report 1.2_Synopsis", "").strip()
    narrative1 = row.get("Report 1_Narrative", "").strip()
    callback1 = row.get("Report 1.1_Callback", "").strip()
    narrative2 = row.get("Report 2_Narrative", "").strip()
    callback2 = row.get("Report 2.1_Callback", "").strip()

    if synopsis:
        parts.append(f"Synopsis: {synopsis}")

    if narrative1:
        parts.append(f"\nReport: {narrative1}")

    if callback1:
        parts.append(f"\nCallback: {callback1}")

    if narrative2:
        parts.append(f"\nSecond Report: {narrative2}")

    if callback2:
        parts.append(f"\nSecond Callback: {callback2}")

    # Add contributing factors if available
    factors = row.get("Assessments_Contributing Factors / Situations", "").strip()
    primary = row.get("Assessments.1_Primary Problem", "").strip()
    if factors or primary:
        assessment = "\n\nAssessment:"
        if primary:
            assessment += f" Primary problem: {primary}."
        if factors:
            assessment += f" Contributing factors: {factors}."
        parts.append(assessment)

    return "\n".join(parts)


def convert_to_text_format(example):
    """Convert to ChatML pretraining format."""
    return (
        f"<|system|>{example['system']}<|end|>\n"
        f"<|user|>{example['user']}<|end|>\n"
        f"<|assistant|>{example['assistant']}<|end|>"
    )


def process_row(row):
    """Convert one ASRS row into a training example."""
    response = build_response(row)
    if not response or len(response) < 50:
        return None

    context = build_context(row)
    query = pick_query(row)

    user_text = f"{context}\n{query}" if context else query

    return {
        "system": SYSTEM_PROMPT,
        "user": user_text,
        "assistant": response,
    }


def main():
    print("=" * 70)
    print("  ASRS Safety Report Collector for FlightMind")
    print("=" * 70)

    # Download from HuggingFace
    print("\n[1/3] Downloading ASRS dataset from HuggingFace...")
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package required. Run: pip install datasets")
        sys.exit(1)

    ds = load_dataset("elihoole/asrs-aviation-reports")
    total_rows = sum(len(ds[s]) for s in ds)
    print(f"  Downloaded {total_rows:,} reports ({', '.join(f'{s}={len(ds[s])}' for s in ds)})")

    # Process all splits
    print("\n[2/3] Converting to FlightMind format...")
    all_examples = []
    skipped = 0

    for split in ds:
        for row in ds[split]:
            ex = process_row(row)
            if ex:
                all_examples.append(ex)
            else:
                skipped += 1

    random.shuffle(all_examples)
    print(f"  {len(all_examples):,} examples generated ({skipped} skipped - empty narratives)")

    # Write output
    print("\n[3/3] Writing output files...")
    output_dir = Path(__file__).resolve().parents[1] / "finetune"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_jsonl = output_dir / "asrs_safety_reports.jsonl"
    output_text = output_dir / "asrs_safety_reports.txt"

    total_chars = 0
    with open(output_jsonl, "w", encoding="utf-8") as fj, \
         open(output_text, "w", encoding="utf-8") as ft:
        for ex in all_examples:
            fj.write(json.dumps(ex, ensure_ascii=False) + "\n")
            text = convert_to_text_format(ex)
            ft.write(text + "\n\n")
            total_chars += len(ex["user"]) + len(ex["assistant"])

    est_tokens = total_chars // 4
    jsonl_mb = output_jsonl.stat().st_size / 1e6
    txt_mb = output_text.stat().st_size / 1e6

    print(f"\n{'=' * 70}")
    print(f"  DONE!")
    print(f"  Examples:  {len(all_examples):,}")
    print(f"  JSONL:     {output_jsonl} ({jsonl_mb:.1f} MB)")
    print(f"  Text:      {output_text} ({txt_mb:.1f} MB)")
    print(f"  Est. tokens: ~{est_tokens:,}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
