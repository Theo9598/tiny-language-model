from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from src.train_utils import load_checkpoint


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Generate TinyStories samples from a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()

    model, tokenizer, _ = load_checkpoint(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    eos_token_id = tokenizer.token_to_id("<eos>")
    prompt_ids = tokenizer.encode(args.prompt).ids
    if not prompt_ids:
        raise ValueError("Prompt tokenized to an empty sequence.")

    for sample_index in range(args.num_samples):
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            eos_token_id=eos_token_id,
        )
        decoded = tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
        print(f"--- Sample {sample_index + 1} ---")
        print(decoded)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
