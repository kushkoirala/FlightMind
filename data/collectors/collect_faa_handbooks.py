#!/usr/bin/env python3
"""
FAA Handbook Collector for FlightMind

Reads extracted text from FAA handbooks and converts them into
FlightMind instruction-following format (JSONL + TXT).

Each handbook is chunked into ~800-char passages and paired with
topic-based questions derived from the content.

Input:  data/raw/faa_handbooks/*.txt
Output: data/finetune/faa_handbooks.{jsonl,txt}

Author: Kushal Koirala (with Claude Code)
Date: February 2026
"""

import json
import random
import re
import sys
from pathlib import Path

random.seed(42)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SYSTEM_PROMPT = (
    "You are FlightMind, an aviation AI copilot for the AIDA autonomous flight system. "
    "You have extensive knowledge of aviation regulations, procedures, and aeronautical science."
)

HANDBOOK_NAMES = {
    "phak": "Pilot's Handbook of Aeronautical Knowledge",
    "afh": "Airplane Flying Handbook",
    "ifh": "Instrument Flying Handbook",
    "iph": "Instrument Procedures Handbook",
    "awh": "Aviation Weather Handbook",
    "wbh": "Weight and Balance Handbook",
    "rmh": "Risk Management Handbook",
    "aah": "Advanced Avionics Handbook",
    "hfh": "Helicopter Flying Handbook",
    "gfh": "Glider Flying Handbook",
    "amt_airframe": "AMT Handbook - Airframe",
}

QUERY_TEMPLATES = [
    "Explain the following from the {handbook}:",
    "What does the {handbook} say about this topic?",
    "Summarize this section from the {handbook}.",
    "From the {handbook}, explain:",
    "According to the {handbook}:",
    "What are the key points in this passage from the {handbook}?",
    "Describe what the {handbook} covers here.",
    "Per the {handbook}, what should a pilot know about this?",
]


def chunk_text(text, target_size=800, overlap=100):
    """Split text into overlapping chunks at paragraph boundaries."""
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para or len(para) < 30:
            continue

        if len(current) + len(para) > target_size and current:
            chunks.append(current.strip())
            # Keep last bit for overlap
            words = current.split()
            if len(words) > 20:
                current = " ".join(words[-20:]) + "\n\n" + para
            else:
                current = para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip() and len(current.strip()) > 50:
        chunks.append(current.strip())

    return chunks


def extract_topic_hint(chunk):
    """Try to extract a topic from the first line or sentence."""
    lines = chunk.strip().split('\n')
    first = lines[0].strip()
    # If first line is short, it's likely a heading
    if len(first) < 80 and first:
        return first
    # Otherwise use first sentence
    sentences = re.split(r'[.!?]\s', chunk)
    if sentences:
        return sentences[0][:100]
    return ""


def process_handbook(txt_path, handbook_key):
    """Convert one handbook text file into training examples."""
    handbook_name = HANDBOOK_NAMES.get(handbook_key, handbook_key)
    text = txt_path.read_text(encoding="utf-8", errors="replace")

    if len(text) < 100:
        return []

    chunks = chunk_text(text)
    examples = []

    for chunk in chunks:
        if len(chunk) < 80:
            continue

        topic = extract_topic_hint(chunk)
        tmpl = random.choice(QUERY_TEMPLATES)
        query = tmpl.format(handbook=handbook_name)

        if topic:
            query += f"\n\nTopic: {topic}"

        examples.append({
            "system": SYSTEM_PROMPT,
            "user": query,
            "assistant": chunk,
        })

    return examples


def convert_to_text_format(example):
    return (
        f"<|system|>{example['system']}<|end|>\n"
        f"<|user|>{example['user']}<|end|>\n"
        f"<|assistant|>{example['assistant']}<|end|>"
    )


def main():
    print("=" * 70)
    print("  FAA Handbook Collector for FlightMind")
    print("=" * 70)

    raw_dir = Path(__file__).resolve().parents[1] / "raw" / "faa_handbooks" / "txt"
    if not raw_dir.exists():
        # Fallback: files might be directly in faa_handbooks/
        raw_dir = Path(__file__).resolve().parents[1] / "raw" / "faa_handbooks"
    output_dir = Path(__file__).resolve().parents[1] / "finetune"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all .txt files
    txt_files = sorted(raw_dir.glob("*.txt"))
    if not txt_files:
        print("ERROR: No .txt files found in", raw_dir)
        sys.exit(1)

    print(f"\n[1/2] Processing {len(txt_files)} handbook text files...")
    all_examples = []
    for txt in txt_files:
        key = txt.stem
        examples = process_handbook(txt, key)
        chars = sum(len(e["assistant"]) for e in examples)
        print(f"  {key}: {len(examples)} chunks ({chars:,} chars)")
        all_examples.extend(examples)

    random.shuffle(all_examples)
    total_chars = sum(len(e["user"]) + len(e["assistant"]) for e in all_examples)
    print(f"\n  Total: {len(all_examples)} examples ({total_chars:,} chars, ~{total_chars//4:,} tokens)")

    # Write output
    print(f"\n[2/2] Writing output files...")
    output_jsonl = output_dir / "faa_handbooks.jsonl"
    output_text = output_dir / "faa_handbooks.txt"

    with open(output_jsonl, "w", encoding="utf-8") as fj, \
         open(output_text, "w", encoding="utf-8") as ft:
        for ex in all_examples:
            fj.write(json.dumps(ex, ensure_ascii=False) + "\n")
            ft.write(convert_to_text_format(ex) + "\n\n")

    jsonl_mb = output_jsonl.stat().st_size / 1e6
    txt_mb = output_text.stat().st_size / 1e6

    print(f"\n{'=' * 70}")
    print(f"  DONE!")
    print(f"  Examples:    {len(all_examples):,}")
    print(f"  JSONL:       {output_jsonl} ({jsonl_mb:.1f} MB)")
    print(f"  Text:        {output_text} ({txt_mb:.1f} MB)")
    print(f"  Est. tokens: ~{total_chars//4:,}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
