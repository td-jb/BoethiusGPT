"""Generate text samples from a trained BoethiusGPT checkpoint.

Examples:
    python scripts/sample.py --ckpt checkpoints/greek-muon/best.pt --data-dir data/eulogikon-16k \
        --prompt "ἐν ἀρχῇ" --max-new-tokens 160

    # For aligned Ancient -> English models:
    python scripts/sample.py --ckpt checkpoints/aligned-muon/best.pt --data-dir data/ancient-aligned-16k \
        --prompt "<|src|>\nGallia est omnis divisa in partes tres.\n<|tgt|>\n"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from boethius.model import GPT, GPTConfig
from boethius.utils import seed_everything, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample from a BoethiusGPT checkpoint.")
    parser.add_argument("--ckpt", required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--data-dir", required=True, help="Dataset dir containing tokenizer.json")
    parser.add_argument("--prompt", default="", help="Prompt string")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--min-p", type=float, default=0.05, help="min_p nucleus cutoff (0 disables)")
    parser.add_argument("--repetition-penalty", type=float, default=1.1, help="Penalize repeated tokens (1.0 disables)")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = select_device(args.device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    config = GPTConfig.from_dict(ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = Tokenizer.from_file(str(Path(args.data_dir) / "tokenizer.json"))
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    prompt_ids = tokenizer.encode(args.prompt).ids if args.prompt else [eot_id]

    for i in range(args.num_samples):
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            min_p=args.min_p,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=eot_id,
        )[0].tolist()
        if args.num_samples > 1:
            print(f"\n=== Sample {i + 1} ===")
        print(tokenizer.decode(out_ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()
