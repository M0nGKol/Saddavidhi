"""Baseline: a flat character encoder-decoder, the design shared by Samdei Type and Akkhara-Mini.

It reads the typed piece letter by letter and writes Khmer letter by letter, copying English words
and digits itself. It is trained on exactly the same records as the word-syllable model, so the
difference between the two measures the architecture and nothing else.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from .layers import Block, init_weights, smoothed_ce
from .vocab import BASELINE_SRC, BASELINE_TGT, BOS, EOS, PAD


class BaselineModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        args = (d, cfg.heads, cfg.ffn, cfg.dropout)
        self.src_emb = nn.Embedding(len(BASELINE_SRC), d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(len(BASELINE_TGT), d, padding_idx=PAD)
        self.src_pos = nn.Embedding(cfg.max_len, d)
        self.tgt_pos = nn.Embedding(cfg.max_len + 1, d)
        self.enc_layers = nn.ModuleList(Block(*args) for _ in range(cfg.enc_layers))
        self.enc_norm = nn.LayerNorm(d)
        self.dec_layers = nn.ModuleList(Block(*args, cross=True) for _ in range(cfg.dec_layers))
        self.dec_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, len(BASELINE_TGT))
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(init_weights)

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = src == PAD
        x = self.drop(self.src_emb(src) + self.src_pos(torch.arange(src.shape[1], device=src.device)))
        for layer in self.enc_layers:
            x = layer(x, pad=pad)
        return self.enc_norm(x), pad

    def decode(self, memory: torch.Tensor, memory_pad: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        y = self.drop(self.tgt_emb(tgt) + self.tgt_pos(torch.arange(tgt.shape[1], device=tgt.device)))
        pad = tgt == PAD
        for layer in self.dec_layers:
            y = layer(y, pad=pad, causal=True, memory=memory, memory_pad=memory_pad)
        return self.out(self.dec_norm(y))

    def loss(self, batch: dict, smoothing: float = 0.1, keep_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
        memory, memory_pad = self.encode(batch["src"])
        logits = self.decode(memory, memory_pad, batch["tgt"][:, :-1])
        target = batch["tgt"][:, 1:]
        loss = smoothed_ce(logits, target, target != PAD, smoothing)
        return loss, {"char": loss.item()}

    @torch.no_grad()
    def generate(self, memory: torch.Tensor, memory_pad: torch.Tensor, beam: int = 1,
                 max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Beam search. Returns ids [B, K, T] (best first, PAD after EOS) and normalized scores [B, K]."""
        b, k, dev = memory.shape[0], beam, memory.device
        max_len = max_len or min(self.cfg.max_len, 2 * memory.shape[1] + 10)
        memory, memory_pad = memory.repeat_interleave(k, 0), memory_pad.repeat_interleave(k, 0)
        ids = torch.full((b * k, 1), BOS, dtype=torch.long, device=dev)
        score = torch.zeros(b, k, device=dev)
        score[:, 1:] = float("-inf")
        done = torch.zeros(b * k, dtype=torch.bool, device=dev)
        length = torch.zeros(b * k, device=dev)
        for _ in range(max_len):
            logp = self.decode(memory, memory_pad, ids)[:, -1].float().log_softmax(-1)
            logp[:, BOS] = float("-inf")
            logp[:, PAD] = float("-inf")
            logp[done] = float("-inf")
            logp[done, PAD] = 0.0
            cand, tok = logp.topk(k, dim=-1)
            score, pick = (score.view(-1, 1) + cand).view(b, k * k).topk(k, dim=-1)
            parent = (pick // k + torch.arange(b, device=dev).unsqueeze(1) * k).view(-1)
            tok = tok.view(b, k * k).gather(1, pick).view(-1)
            ids, done, length = ids[parent], done[parent], length[parent]
            length = length + (~done).float()
            done = done | (tok == EOS) | (tok == PAD)
            ids = torch.cat([ids, tok.unsqueeze(1)], dim=1)
            if bool(done.all()):
                break
        norm, order = (score / length.view(b, k).clamp(min=1)).sort(dim=-1, descending=True)
        out = ids[:, 1:].view(b, k, -1).gather(1, order.unsqueeze(-1).expand(-1, -1, ids.shape[1] - 1))
        return out.masked_fill(out <= EOS, PAD), norm
