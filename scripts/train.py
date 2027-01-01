"""Train BoethiusGPT on prepared uint16 token files.

Examples:
    # 1. Sanity check: overfit a single batch to verify pipeline & loss drop
    python scripts/train.py --data-dir data/eulogikon-16k --preset tiny --overfit-one-batch

    # 2. Baseline modern GPT with AdamW (4 epochs)
    python scripts/train.py --data-dir data/eulogikon-16k --preset small --epochs 4 --run-name greek-adamw

    # 3. Same config swapped to hybrid Muon optimizer
    python scripts/train.py --data-dir data/eulogikon-16k --preset small --epochs 4 \
        --optimizer muon --run-name greek-muon
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from boethius.model import GPT, GPTConfig
from boethius.optim import build_optimizer
from boethius.utils import (
    autocast_ctx,
    get_lr_scale,
    nats_to_bpb,
    seed_everything,
    select_amp_dtype,
    select_device,
)

PRESETS: dict[str, dict] = {
    "tiny": dict(n_layer=4, d_model=256, n_head=4, seq_len=512),
    "small": dict(n_layer=6, d_model=384, n_head=6, seq_len=512),
    "base": dict(n_layer=8, d_model=512, n_head=8, seq_len=512),
}


def load_memmap(path: Path) -> np.memmap:
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token array too short ({len(data)}) for seq_len={seq_len}")
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
    y_np = np.stack([data[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


@torch.inference_mode()
def estimate_loss(
    model: GPT,
    data: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    seed: int = 1234,
) -> float:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    try:
        for _ in range(eval_batches):
            x, y = get_batch(data, batch_size, seq_len, device, rng)
            with autocast_ctx(device, amp_dtype):
                _, loss = model(x, y)
            losses.append(loss.item())
    finally:
        if was_training:
            model.train()
    return float(np.mean(losses))


def save_checkpoint(
    path: Path,
    model: GPT,
    optimizer,
    step: int,
    best_val_bpb: float,
    args: argparse.Namespace,
    meta: dict,
) -> None:
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "model": raw_model.state_dict(),
            "config": raw_model.config.to_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_val_bpb": best_val_bpb,
            "args": vars(args),
            "meta": meta,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BoethiusGPT.")
    parser.add_argument("--data-dir", required=True, help="Directory containing train.bin, val.bin, meta.json")
    parser.add_argument("--run-name", default="run", help="Subdirectory under checkpoints/")
    parser.add_argument("--out-dir", default=None, help="Override full checkpoint output directory")
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="small")
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--mlp", choices=("relu2", "swiglu"), default="relu2")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--logit-softcap", type=float, default=0.0)
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--no-tie-weights", action="store_true")

    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--lr", type=float, default=6e-4, help="AdamW peak learning rate")
    parser.add_argument("--muon-lr", type=float, default=0.02, help="Muon peak learning rate (2D block weights)")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine")
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--stable-frac", type=float, default=0.8, help="Plateau fraction for WSD schedule")

    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size per forward/backward")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=float, default=None, help="Total epochs over train.bin")
    parser.add_argument("--max-steps", type=int, default=None, help="Explicit optimizer steps (overrides --epochs)")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--sample-every", type=int, default=200)
    parser.add_argument("--prompt", default="", help="Optional prompt text for periodic samples")
    parser.add_argument("--sample-tokens", type=int, default=100)

    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--dtype", default="auto", help="auto | bfloat16 | float16 | float32")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (best on Linux/CUDA)")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--overfit-one-batch", action="store_true", help="Sanity check: overfit 1 batch")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = select_device(args.device)
    amp_dtype = select_amp_dtype(device, args.dtype)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    train_data = load_memmap(data_dir / "train.bin")
    val_data = load_memmap(data_dir / "val.bin")
    tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    train_bpt = float(meta["train_bytes_per_token"])
    val_bpt = float(meta["val_bytes_per_token"])

    preset_cfg = dict(PRESETS[args.preset])
    n_layer = args.n_layer or preset_cfg["n_layer"]
    d_model = args.d_model or preset_cfg["d_model"]
    n_head = args.n_head or preset_cfg["n_head"]
    seq_len = args.seq_len or preset_cfg["seq_len"]

    config = GPTConfig(
        vocab_size=int(meta["vocab_size"]),
        seq_len=seq_len,
        n_layer=n_layer,
        d_model=d_model,
        n_head=n_head,
        mlp_type=args.mlp,
        dropout=0.0 if args.overfit_one_batch else args.dropout,
        logit_softcap=args.logit_softcap,
        tie_weights=not args.no_tie_weights,
        use_qk_norm=not args.no_qk_norm,
    )

    model = GPT(config).to(device)
    optimizer = build_optimizer(
        model,
        name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=0.0 if args.overfit_one_batch else args.weight_decay,
        device_type=device.type,
    )

    start_step = 0
    best_val_bpb = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        best_val_bpb = float(ckpt.get("best_val_bpb", float("inf")))
        print(f"Resumed from {args.resume} at step {start_step} (best_val_bpb={best_val_bpb:.4f})")

    tokens_per_step = args.batch_size * seq_len * args.grad_accum
    if args.overfit_one_batch:
        max_steps = args.max_steps or 150
        warmup_steps = 0
    elif args.max_steps is not None:
        max_steps = args.max_steps
        warmup_steps = int(max_steps * args.warmup_frac)
    else:
        epochs = args.epochs if args.epochs is not None else 4.0
        max_steps = max(1, int(math.ceil(epochs * len(train_data) / tokens_per_step)))
        warmup_steps = max(1, int(max_steps * args.warmup_frac))

    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if args.compile:
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    out_dir = Path(args.out_dir) if args.out_dir else Path("checkpoints") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "metrics.csv"
    write_header = not csv_path.exists()

    print(
        f"BoethiusGPT | device={device} | amp={amp_dtype or 'float32'} | "
        f"params={model.count_parameters():,} (non-emb={model.count_parameters(True):,})\n"
        f"  config: {n_layer}L d={d_model} {n_head}H seq={seq_len} mlp={args.mlp} vocab={config.vocab_size}\n"
        f"  opt={args.optimizer} lr={args.lr} muon_lr={args.muon_lr} sched={args.schedule} "
        f"tokens/step={tokens_per_step:,} max_steps={max_steps:,} "
        f"(~{max_steps * tokens_per_step / len(train_data):.2f} epochs)\n"
        f"  data: {data_dir} | train={len(train_data):,} tok | val={len(val_data):,} tok"
    )

    rng = np.random.default_rng(args.seed + start_step)
    fixed_batch = (
        get_batch(train_data, args.batch_size, seq_len, device, rng)
        if args.overfit_one_batch
        else None
    )

    eot_id = meta["special_tokens"]["<|endoftext|>"]
    prompt_ids = tokenizer.encode(args.prompt).ids if args.prompt else [eot_id]

    t0 = time.perf_counter()
    t_log = t0
    tokens_seen_since_log = 0
    model.train()

    with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if write_header:
            writer.writerow(["step", "epoch", "train_loss", "train_bpb", "val_loss", "val_bpb", "tok_per_s", "elapsed_s"])

        for step in range(start_step, max_steps):
            lr_scale = 1.0 if args.overfit_one_batch else get_lr_scale(
                step=step,
                total_steps=max_steps,
                warmup_steps=warmup_steps,
                min_lr_ratio=args.min_lr_ratio,
                schedule=args.schedule,
                stable_frac=args.stable_frac,
            )
            optimizer.set_lr_scale(lr_scale)
            optimizer.zero_grad(set_to_none=True)

            step_loss = 0.0
            accum = 1 if args.overfit_one_batch else args.grad_accum
            for _ in range(accum):
                if fixed_batch is not None:
                    x, y = fixed_batch
                else:
                    x, y = get_batch(train_data, args.batch_size, seq_len, device, rng)

                with autocast_ctx(device, amp_dtype):
                    _, loss = model(x, y)
                    scaled_loss = loss / accum

                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                step_loss += loss.item() / accum
                tokens_seen_since_log += x.numel()

            if args.grad_clip > 0.0:
                if use_scaler:
                    for opt in optimizer.optimizers:
                        scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            if use_scaler:
                for opt in optimizer.optimizers:
                    scaler.step(opt)
                scaler.update()
            else:
                optimizer.step()

            step_num = step + 1
            epoch = (step_num * (args.batch_size * seq_len if args.overfit_one_batch else tokens_per_step)) / len(train_data)
            is_last = step_num == max_steps

            if step_num % args.log_every == 0 or step_num == 1 or is_last:
                now = time.perf_counter()
                elapsed = now - t0
                tok_s = tokens_seen_since_log / max(elapsed, 1e-6) if step_num == 1 else tokens_seen_since_log / max(now - t_log, 1e-6)
                t_log = now
                tokens_seen_since_log = 0
                train_bpb = nats_to_bpb(step_loss, train_bpt)
                lrs = "/".join(f"{v:.2e}" for v in optimizer.get_primary_lrs())
                print(
                    f"step {step_num:5d}/{max_steps} | ep {epoch:4.2f} | "
                    f"loss {step_loss:.4f} (bpb {train_bpb:.3f}) | lr {lrs} | {tok_s:,.0f} tok/s"
                )
                if args.overfit_one_batch:
                    writer.writerow([step_num, f"{epoch:.4f}", f"{step_loss:.5f}", f"{train_bpb:.5f}", "", "", f"{tok_s:.1f}", f"{elapsed:.2f}"])

            if not args.overfit_one_batch and (step_num % args.eval_every == 0 or is_last):
                val_loss = estimate_loss(
                    model, val_data, args.batch_size, seq_len, args.eval_batches, device, amp_dtype
                )
                val_bpb = nats_to_bpb(val_loss, val_bpt)
                train_bpb = nats_to_bpb(step_loss, train_bpt)
                elapsed = time.perf_counter() - t0
                marker = ""
                if val_bpb < best_val_bpb:
                    best_val_bpb = val_bpb
                    save_checkpoint(out_dir / "best.pt", model, optimizer, step_num, best_val_bpb, args, meta)
                    marker = " *best*"
                save_checkpoint(out_dir / "last.pt", model, optimizer, step_num, best_val_bpb, args, meta)
                print(f"  [eval] val_loss {val_loss:.4f} | val_bpb {val_bpb:.4f}{marker}")
                writer.writerow([step_num, f"{epoch:.4f}", f"{step_loss:.5f}", f"{train_bpb:.5f}", f"{val_loss:.5f}", f"{val_bpb:.5f}", "", f"{elapsed:.2f}"])
                csv_file.flush()

            if not args.overfit_one_batch and args.sample_every > 0 and (step_num % args.sample_every == 0 or is_last):
                raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
                idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out_ids = raw_model.generate(
                    idx,
                    max_new_tokens=args.sample_tokens,
                    temperature=0.8,
                    top_k=40,
                    eos_token_id=eot_id,
                )[0].tolist()
                text = tokenizer.decode(out_ids, skip_special_tokens=False)
                print(f"  [sample] {text[:400]!r}")

    print(f"Finished! Best val_bpb={best_val_bpb:.4f} | checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
