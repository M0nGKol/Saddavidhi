"""Pre-LN Transformer blocks. Written out (instead of nn.Transformer) so they export cleanly to ONNX."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None,
                pad: torch.Tensor | None = None, causal: bool = False) -> torch.Tensor:
        """x: [B, T, D] queries; memory: [B, S, D] keys/values (x when None); pad: [B, S] True = padding."""
        memory = x if memory is None else memory
        b, t, d = x.shape
        s = memory.shape[1]
        q = self.q(x).view(b, t, self.heads, -1).transpose(1, 2)
        k, v = self.kv(memory).view(b, s, 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        mask = None
        if pad is not None:
            mask = ~pad[:, None, None, :]
        if causal:
            tri = torch.ones(t, s, dtype=torch.bool, device=x.device).tril()
            mask = tri if mask is None else mask & tri
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    """Self-attention, optional cross-attention, feed-forward; each with pre-LayerNorm and a residual."""

    def __init__(self, d_model: int, heads: int, ffn: int, dropout: float, cross: bool = False):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(d_model), Attention(d_model, heads, dropout)
        self.cross = cross
        if cross:
            self.norm2, self.cross_attn = nn.LayerNorm(d_model), Attention(d_model, heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad: torch.Tensor | None = None, causal: bool = False,
                memory: torch.Tensor | None = None, memory_pad: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), pad=pad, causal=causal))
        if self.cross:
            x = x + self.drop(self.cross_attn(self.norm2(x), memory=memory, pad=memory_pad))
        return x + self.drop(self.ff(self.norm3(x)))


def init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=module.embedding_dim ** -0.5)


def smoothed_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, smoothing: float) -> torch.Tensor:
    """Mean label-smoothed cross-entropy over the positions where `mask` is True."""
    loss = F.cross_entropy(logits.float().transpose(1, -1) if logits.dim() > 2 else logits.float(),
                           target, reduction="none", label_smoothing=smoothing)
    return (loss * mask).sum() / mask.sum().clamp(min=1)
