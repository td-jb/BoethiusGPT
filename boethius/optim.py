"""Optimizers for BoethiusGPT: grouped AdamW and hybrid Muon + AdamW.

Muon orthogonalizes momentum updates on 2D hidden weight matrices using a few
fast Newton-Schulz iterations (approximating the polar factor UV^T of the
momentum matrix). Embeddings, LM head, and 1D normalization weights stay on
AdamW.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal polar factor of a 2D matrix G via quintic Newton-Schulz."""
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Use bf16 on CUDA for speed; float32 on MPS/CPU for portability and accuracy
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T

    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class Muon(torch.optim.Optimizer):
    """Minimal single-device Muon optimizer for 2D hidden weight matrices."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"Muon only supports 2D parameters, got shape {tuple(p.shape)}")

                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - beta)
                update = g.lerp(buf, beta) if nesterov else buf

                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                # Match RMS update scale across rectangular matrices
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * scale)

        return loss


class OptimizerSuite:
    """Thin wrapper over one or more optimizers so LR scheduling works uniformly."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        self.optimizers = optimizers
        self.base_lrs: list[list[float]] = [
            [g["lr"] for g in opt.param_groups] for opt in optimizers
        ]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, scale: float) -> None:
        for opt, bases in zip(self.optimizers, self.base_lrs):
            for group, base_lr in zip(opt.param_groups, bases):
                group["lr"] = base_lr * scale

    def get_primary_lrs(self) -> list[float]:
        return [opt.param_groups[0]["lr"] for opt in self.optimizers]

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict: dict) -> None:
        for opt, sd in zip(self.optimizers, state_dict["optimizers"]):
            opt.load_state_dict(sd)


def build_optimizer(
    model: nn.Module,
    name: str = "adamw",
    lr: float = 6e-4,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    device_type: str = "cpu",
) -> OptimizerSuite:
    """Build either pure grouped AdamW or hybrid Muon (2D block weights) + AdamW (rest)."""
    use_fused = device_type == "cuda"

    if name == "adamw":
        decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            fused=use_fused,
        )
        return OptimizerSuite([opt])

    if name == "muon":
        muon_params: list[torch.nn.Parameter] = []
        adam_decay: list[torch.nn.Parameter] = []
        adam_nodecay: list[torch.nn.Parameter] = []

        for param_name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_block_matrix = param_name.startswith("blocks.") and p.ndim == 2
            if is_block_matrix:
                muon_params.append(p)
            elif p.ndim >= 2:
                # Embeddings / lm_head stay on AdamW
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        muon_opt = Muon(muon_params, lr=muon_lr, momentum=0.95, nesterov=True, weight_decay=0.01)
        adam_opt = torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": weight_decay},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            fused=use_fused,
        )
        return OptimizerSuite([muon_opt, adam_opt])

    raise ValueError(f"Unknown optimizer {name!r}; expected 'adamw' or 'muon'")
