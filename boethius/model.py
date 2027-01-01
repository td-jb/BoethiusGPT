"""Modern tiny GPT architecture.

Implements:
- RoPE (Rotary Position Embeddings) computed in float32
- RMSNorm (pre-norm) + optional QK-Norm for training stability
- ReLU^2 or SwiGLU MLP blocks (no bias terms)
- Tied input/output embeddings
- PyTorch built-in F.scaled_dot_product_attention (FlashAttention when available)
- Optional Gemma-2-style logit soft-capping
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 16384
    seq_len: int = 512
    n_layer: int = 6
    d_model: int = 384
    n_head: int = 6
    mlp_type: Literal["relu2", "swiglu"] = "relu2"
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    rope_base: float = 10000.0
    logit_softcap: float = 0.0  # 0.0 disables soft-capping; e.g. 30.0 enables it
    tie_weights: bool = True
    use_qk_norm: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("head_dim (d_model // n_head) must be even for RoPE")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GPTConfig":
        return cls(**data)


def _round_up(x: int, multiple: int = 64) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def _precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) tables of shape (1, 1, seq_len, head_dim // 2) in float32."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (seq_len, half)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, T, D)."""
    x1, x2 = x.chunk(2, dim=-1)
    c = cos.to(dtype=x.dtype)
    s = sin.to(dtype=x.dtype)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.dropout = config.dropout
        self.use_qk_norm = config.use_qk_norm

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_drop = nn.Dropout(config.dropout)

        if self.use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.proj(y))


class ReLU2MLP(nn.Module):
    """Simple 2-layer MLP with squared ReLU activation (popular in modded-nanogpt)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden = _round_up(int(config.d_model * config.mlp_ratio), 64)
        self.fc1 = nn.Linear(config.d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, config.d_model, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.relu(self.fc1(x)).square()))


class SwiGLUMLP(nn.Module):
    """Llama-style gated MLP with SiLU gating."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        # Match approximate param count of a standard 4x MLP
        hidden = _round_up(int(config.d_model * config.mlp_ratio * 2 / 3), 64)
        self.w_gate_up = nn.Linear(config.d_model, 2 * hidden, bias=False)
        self.proj = nn.Linear(hidden, config.d_model, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.proj(F.silu(gate) * up))


class Block(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.RMSNorm(config.d_model)
        if config.mlp_type == "relu2":
            self.mlp = ReLU2MLP(config)
        elif config.mlp_type == "swiglu":
            self.mlp = SwiGLUMLP(config)
        else:
            raise ValueError(f"Unknown mlp_type: {config.mlp_type!r}")

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.norm_f = nn.RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = _precompute_rope(config.seq_len, config.d_model // config.n_head, config.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer) to control variance growth
        resid_std = 0.02 / math.sqrt(2.0 * config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, non_embedding: bool = False) -> int:
        # Dict comprehension deduplicates tied weights automatically
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = idx.shape
        if seq_len > self.config.seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds model seq_len {self.config.seq_len}")

        x = self.emb_drop(self.tok_emb(idx))
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]

        for block in self.blocks:
            x = block(x, cos, sin)

        logits = self.lm_head(self.norm_f(x))
        if self.config.logit_softcap > 0.0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if targets is not None:
            # Compute CE in float32 for clean bf16/fp16 stability and accurate bpb metrics
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Simple autoregressive sampling with optional min_p and repetition penalty."""
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.config.seq_len :]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :].float()

                if repetition_penalty != 1.0:
                    # Penalize tokens already present in the context window
                    for b in range(idx_cond.size(0)):
                        seen = torch.unique(idx_cond[b])
                        seen_logits = logits[b, seen]
                        logits[b, seen] = torch.where(
                            seen_logits < 0,
                            seen_logits * repetition_penalty,
                            seen_logits / repetition_penalty,
                        )

                if temperature <= 0.0:
                    next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        v, _ = torch.topk(logits, k)
                        logits[logits < v[:, [-1]]] = float("-inf")
                    if min_p > 0.0:
                        probs_raw = F.softmax(logits, dim=-1)
                        max_prob = probs_raw.max(dim=-1, keepdim=True).values
                        logits[probs_raw < (min_p * max_prob)] = float("-inf")
                    probs = F.softmax(logits, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)

                idx = torch.cat((idx, next_tok), dim=1)
                if eos_token_id is not None and idx.size(0) == 1 and next_tok.item() == eos_token_id:
                    break
        finally:
            if was_training:
                self.train()
        return idx
