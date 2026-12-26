#!/usr/bin/env python3
"""Interactive FlightMind prompt window. Type prompts, get completions."""
import os, sys, torch, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.environ.get("FLIGHTMIND_DIR", os.path.dirname(os.path.abspath(__file__))))

from model import FlightMindConfig, FlightMind
from tokenizers import Tokenizer

CHECKPOINT = "checkpoints/finetune_merged_clean.pt"

# Settings (adjustable at runtime via /set)
settings = {
    "temperature": 0.7,
    "top_k": 50,
    "max_tokens": 200,
    "mode": "chat",  # "chat" wraps in instruction template, "raw" sends as-is
}

def load_model():
    print("Loading FlightMind on GPU (bf16)...", flush=True)
    device = "cuda"
    dtype = torch.bfloat16
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = FlightMindConfig(**ckpt["config"])
    model = FlightMind(config).to(dtype).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"FlightMind-d24 loaded: {params:.0f}M params on {device} ({dtype})", flush=True)
    return model, device

def print_help():
    print("""
Commands:
  /help          - Show this help
  /mode chat     - Chat mode (wraps prompt in instruction template)
  /mode raw      - Raw mode (sends prompt directly for completion)
  /temp <float>  - Set temperature (current: {temperature})
  /topk <int>    - Set top_k (current: {top_k})
  /tokens <int>  - Set max tokens (current: {max_tokens})
  /settings      - Show current settings
  /quit          - Exit

In chat mode, just type your question naturally.
In raw mode, type the beginning of a sentence to complete.
""".format(**settings), flush=True)

def main():
    model, device = load_model()
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

    print("\n" + "="*60)
    print("  FlightMind Interactive Prompt")
    print("  Type /help for commands, /quit to exit")
    print(f"  Mode: {settings['mode']} | Temp: {settings['temperature']} | TopK: {settings['top_k']} | MaxTokens: {settings['max_tokens']}")
    print("="*60 + "\n", flush=True)

    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue

        # Handle commands
        if prompt.startswith("/"):
            parts = prompt.split()
            cmd = parts[0].lower()

            if cmd == "/quit" or cmd == "/exit":
                print("Bye!")
                break
            elif cmd == "/help":
                print_help()
                continue
            elif cmd == "/settings":
                for k, v in settings.items():
                    print(f"  {k}: {v}")
                continue
            elif cmd == "/mode" and len(parts) > 1:
                mode = parts[1].lower()
                if mode in ("chat", "raw"):
                    settings["mode"] = mode
                    print(f"  Mode set to: {mode}")
                else:
                    print("  Valid modes: chat, raw")
                continue
            elif cmd == "/temp" and len(parts) > 1:
                try:
                    settings["temperature"] = float(parts[1])
                    print(f"  Temperature set to: {settings['temperature']}")
                except ValueError:
                    print("  Invalid temperature value")
                continue
            elif cmd == "/topk" and len(parts) > 1:
                try:
                    settings["top_k"] = int(parts[1])
                    print(f"  Top-k set to: {settings['top_k']}")
                except ValueError:
                    print("  Invalid top_k value")
                continue
            elif cmd == "/tokens" and len(parts) > 1:
                try:
                    settings["max_tokens"] = int(parts[1])
                    print(f"  Max tokens set to: {settings['max_tokens']}")
                except ValueError:
                    print("  Invalid max_tokens value")
                continue
            else:
                print("  Unknown command. Type /help for help.")
                continue

        # Build prompt based on mode
        if settings["mode"] == "chat":
            full_prompt = (
                "<|system|>You are FlightMind, an aviation AI copilot.<|end|>\n"
                f"<|user|>{prompt}<|end|>\n"
                "<|assistant|>"
            )
        else:
            full_prompt = prompt

        # Tokenize
        ids = tokenizer.encode(full_prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)

        # Generate
        print("\nFlightMind> ", end="", flush=True)
        t0 = time.time()
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
            out = model.generate(
                x,
                max_new_tokens=settings["max_tokens"],
                temperature=settings["temperature"],
                top_k=settings["top_k"],
            )
        elapsed = time.time() - t0

        gen_ids = out[0].tolist()[len(ids):]
        text = tokenizer.decode(gen_ids)
        tps = len(gen_ids) / elapsed if elapsed > 0 else 0

        print(text, flush=True)
        print(f"  [{len(gen_ids)} tokens, {tps:.1f} tok/s, {elapsed:.1f}s]\n", flush=True)

if __name__ == "__main__":
    main()
