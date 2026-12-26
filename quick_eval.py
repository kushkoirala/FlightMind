#!/usr/bin/env python3
"""Quick eval of the fine-tuned model on CPU."""
import os, sys, torch, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.environ.get("FLIGHTMIND_DIR", os.path.dirname(os.path.abspath(__file__))))

from model import FlightMindConfig, FlightMind
from tokenizers import Tokenizer

device = "cpu"
dtype = torch.float32

print(f"Device: {device}", flush=True)
print("Loading model...", flush=True)
ckpt = torch.load("checkpoints/finetune_merged_clean.pt", map_location=device, weights_only=False)
config = FlightMindConfig(**ckpt["config"])
model = FlightMind(config).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Model loaded ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)", flush=True)

tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

prompts = [
    # Raw completion style (pretrain)
    "The Cessna 172 is powered by a",
    "A METAR report showing TSRA indicates",
    # Instruction style (finetune)
    "<|system|>You are FlightMind, an aviation AI copilot.<|end|>\n<|user|>What should a pilot do during an engine failure on takeoff?<|end|>\n<|assistant|>",
    "<|system|>You are FlightMind, an aviation AI copilot.<|end|>\n<|user|>Explain the standard traffic pattern.<|end|>\n<|assistant|>",
]

for i, prompt in enumerate(prompts):
    print(f"\n{'='*60}", flush=True)
    is_inst = "<|system|>" in prompt
    label = "INSTRUCTION" if is_inst else "COMPLETION"
    display = prompt.split("<|assistant|>")[-1] if is_inst else prompt
    if is_inst:
        user_q = prompt.split("<|user|>")[1].split("<|end|>")[0]
        print(f"[{label}] Prompt {i+1}: {user_q}", flush=True)
    else:
        print(f"[{label}] Prompt {i+1}: {prompt}", flush=True)
    print("-"*60, flush=True)

    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=80, temperature=0.7, top_k=40)
    elapsed = time.time() - t0

    gen_ids = out[0].tolist()[len(ids):]
    text = tokenizer.decode(gen_ids)
    tps = len(gen_ids) / elapsed if elapsed > 0 else 0

    print(f"Output: {text}", flush=True)
    print(f"({len(gen_ids)} tokens, {tps:.1f} tok/s, {elapsed:.1f}s)", flush=True)

print(f"\n{'='*60}")
print("Done!")
