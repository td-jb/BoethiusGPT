# BoethiusGPT

A minimal, modern tiny language model workbench for public-domain ancient and aligned classical texts (`eulogikon/ancient-greek-texts`, `sol-r/ancient-aligned`, `storytracer/LoC-PD-Books`).

## Architecture & Training Features

- **Modern GPT (`boethius/model.py`)**: RoPE (float32 trig tables), `RMSNorm`, QK-Norm, `ReLU^2` or `SwiGLU` MLPs (bias-free), tied embeddings, optional logit soft-capping, and PyTorch's built-in `F.scaled_dot_product_attention` (FlashAttention when available).
- **Optimizers (`boethius/optim.py`)**: Grouped `AdamW` (2D weight decay / 1D no-decay) and a dependency-free hybrid **Muon** (Newton-Schulz orthogonalized updates for 2D block weights) + `AdamW` (embeddings & norms).
- **Small-Corpus Discipline**: Custom byte-level BPE tokenizer trained *only* on train docs, Unicode `NFC` normalization, author/work-grouped validation splits, and **bits-per-byte (bpb)** evaluation so runs with different tokenizers stay directly comparable.
- **Portable**: Auto-selects `cuda` (`bfloat16` on RTX 3060 Ampere), `mps` (M4 Pro), or `cpu`.

## Hardware Notes

| Machine | Memory & Bandwidth | Best Use |
| :--- | :--- | :--- |
| **RTX 3060 (8 GB)** | 8 GB VRAM, ~240 GB/s, CUDA + native `bf16` | Fast CUDA/SDPA training for `tiny` (4-8M) & `small` (15-20M) models right away |
| **M4 Pro (24 GB)** | 24 GB unified, ~273 GB/s, Metal/MPS | Larger models (`base` 40-50M+), longer contexts, bigger micro-batches, quiet laptop runs |

## Setup

### Windows (NVIDIA RTX 3060)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

### macOS (Apple Silicon M4 Pro)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch
pip install -e .
```

## Quickstart

### 1. Inspect the dataset schema first

```bash
python scripts/inspect_data.py --dataset eulogikon/ancient-greek-texts
python scripts/inspect_data.py --dataset sol-r/ancient-aligned
```

### 2. Tokenize and pack into `np.uint16` memmaps

**Option A — Monolingual Ancient Greek (`eulogikon/ancient-greek-texts`, ~47M words):**
```bash
python scripts/prepare_data.py \
    --dataset eulogikon/ancient-greek-texts --config works \
    --mode mono --out-name eulogikon-16k --vocab-size 16384
```

**Option B — Bilingual Ancient ↔ English (`sol-r/ancient-aligned`):**
Pass `--src-col` / `--tgt-col` / `--group-col` if auto-detection asks after inspection.
```bash
python scripts/prepare_data.py \
    --dataset sol-r/ancient-aligned \
    --mode aligned --out-name ancient-aligned-16k --vocab-size 16384
```

*(Tip: add `--max-docs 500` first for a 5-second smoke test!)*

### 3. Sanity check: overfit one batch

```bash
python scripts/train.py --data-dir data/eulogikon-16k --preset tiny --overfit-one-batch
```

Loss should drop steadily toward ~0.0. That confirms the architecture, loss, and optimizer are wired cleanly before committing to a full run.

### 4. Baseline training run (AdamW)

```bash
python scripts/train.py \
    --data-dir data/eulogikon-16k \
    --preset small --epochs 4 \
    --batch-size 16 --grad-accum 4 \
    --optimizer adamw --schedule cosine \
    --run-name greek-adamw
```

### 5. Ablate with hybrid Muon

```bash
python scripts/train.py \
    --data-dir data/eulogikon-16k \
    --preset small --epochs 4 \
    --batch-size 16 --grad-accum 4 \
    --optimizer muon --muon-lr 0.02 --schedule cosine \
    --run-name greek-muon
```

Compare `val_bpb` in `checkpoints/<run-name>/metrics.csv`!

### 6. Sample text

```bash
python scripts/sample.py \
    --ckpt checkpoints/greek-muon/best.pt \
    --data-dir data/eulogikon-16k \
    --prompt "ἐν ἀρχῇ" --max-new-tokens 160
```

For `aligned` models:
```bash
python scripts/sample.py \
    --ckpt checkpoints/aligned-muon/best.pt \
    --data-dir data/ancient-aligned-16k \
    --prompt $'<|src|>\nGallia est omnis divisa in partes tres.\n<|tgt|>\n'
```
