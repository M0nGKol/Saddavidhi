"""The word-syllable model: this project's architecture.

Three ideas, each of which can be switched off for an ablation (see ModelConfig):

1. Two-level encoder. A character encoder reads every typed word separately (shared weights), then a
   word encoder reads the whole message. Word sequences are ~6x shorter than character sequences,
   so a long message is encoded in one go instead of in 8-word pieces.
2. Keep head. A classifier on each word decides CONVERT or KEEP (English, brands). A kept word is
   copied from the input, so it can never be misspelled.
3. Syllable decoder. Each typed word is decoded on its own, one Khmer cluster per step. A step
   predicts four slots (base, subscripts, vowel, signs); the last three are conditioned on the base.
   Words are decoded in parallel, and far fewer steps are needed than with characters.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from .layers import Block, init_weights, smoothed_ce
from .vocab import BOS, EOS, PAD, WORD_VOCAB

# Training pads each length group only to its own longest word: on stage-1 batches this lifts the share of
# real positions from 27% to 89% (letters) and from 32% to 94% (decoder steps). Rows are independent, so the
# loss is the same as with one padded grid.
CHAR_EDGES = (3, 5, 7, 10, 14)
STEP_EDGES = (2, 3, 4, 6, 10)


def length_groups(lengths: torch.Tensor, edges: tuple[int, ...]) -> list[tuple[torch.Tensor, int]]:
    """Row indices of each length group, with the group's longest length."""
    bucket = torch.bucketize(lengths, torch.tensor(edges, device=lengths.device))
    groups = []
    for b in bucket.unique().tolist():
        rows = (bucket == b).nonzero().squeeze(1)
        groups.append((rows, int(lengths[rows].max())))
    return groups


class WordSyllableModel(nn.Module):
    def __init__(self, cfg: ModelConfig, slot_sizes: tuple[int, int, int, int]):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        args = (d, cfg.heads, cfg.ffn, cfg.dropout)
        self.char_emb = nn.Embedding(len(WORD_VOCAB), d, padding_idx=PAD)
        self.char_pos = nn.Embedding(cfg.max_chars, d)
        self.case_emb = nn.Embedding(3, d)
        self.char_layers = nn.ModuleList(Block(*args) for _ in range(cfg.char_layers))
        self.word_pos = nn.Embedding(cfg.max_words, d)
        self.word_layers = nn.ModuleList(Block(*args) for _ in range(cfg.word_layers if cfg.word_context else 0))
        self.word_norm = nn.LayerNorm(d)
        self.context = nn.Linear(d, d)
        self.keep_out = nn.Linear(d, 2)
        self.slot_emb = nn.ModuleList(nn.Embedding(n, d, padding_idx=0) for n in slot_sizes)
        self.step_pos = nn.Embedding(cfg.max_steps + 1, d)
        self.dec_layers = nn.ModuleList(Block(*args, cross=True) for _ in range(cfg.dec_layers))
        self.dec_norm = nn.LayerNorm(d)
        self.base_out = nn.Linear(d, slot_sizes[0])
        self.cond_norm = nn.LayerNorm(d)
        self.slot_out = nn.ModuleList(nn.Linear(d, n) for n in slot_sizes[1:])
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(init_weights)

    # ------------------------------------------------------------------ encoder
    def read_chars(self, chars: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.char_emb(chars) + self.char_pos(torch.arange(chars.shape[1], device=chars.device)))
        for layer in self.char_layers:
            x = layer(x, pad=pad)
        return x

    def encode_words(self, chars: torch.Tensor, case: torch.Tensor,
                     grouped: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Character encoder. chars [N, L], case [N] -> char states [N, L, D], padding mask, word vectors [N, D].
        grouped=True runs words in length groups (faster, data-dependent shapes: training only, not ONNX)."""
        pad = chars == PAD
        if grouped:
            x = None
            for rows, width in length_groups((~pad).sum(1), CHAR_EDGES):
                h = self.read_chars(chars[rows, :width], pad[rows, :width])
                if x is None:
                    x = h.new_zeros(*chars.shape, h.shape[-1])      # padding positions stay 0; they are masked
                x[rows, :width] = h
        else:
            x = self.read_chars(chars, pad)
        live = (~pad).unsqueeze(-1)
        word = (x * live).sum(1) / live.sum(1).clamp(min=1) + self.case_emb(case)
        return x, pad, word

    def contextualize(self, grid: torch.Tensor, grid_pad: torch.Tensor | None) -> torch.Tensor:
        """Word encoder over word vectors laid out as [messages, words, D]."""
        for layer in self.word_layers:
            grid = layer(grid, pad=grid_pad)
        return grid

    def memory(self, x: torch.Tensor, pad: torch.Tensor,
               word: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decoder memory [N, 1 + L, D] (word context first, then its letters), its mask, keep logits."""
        ctx = self.word_norm(word)
        memory = torch.cat([ctx.unsqueeze(1), x + self.context(ctx).unsqueeze(1)], dim=1)
        memory_pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1)
        return memory, memory_pad, self.keep_out(ctx)

    def encode(self, chars: torch.Tensor, case: torch.Tensor, msg: torch.Tensor, pos: torch.Tensor,
               n_msgs: int, grouped: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """chars [N, L], case [N], msg [N] (message of each word), pos [N] (position in its message)."""
        x, pad, word = self.encode_words(chars, case, grouped)
        if self.word_layers:
            width = int(pos.max()) + 1
            grid = word.new_zeros(n_msgs, width, word.shape[-1])
            grid_pad = torch.ones(n_msgs, width, dtype=torch.bool, device=word.device)
            grid[msg, pos] = word + self.word_pos(pos)
            grid_pad[msg, pos] = False
            word = self.contextualize(grid, grid_pad)[msg, pos]
        return self.memory(x, pad, word)

    # ------------------------------------------------------------------ decoder
    def decode(self, memory: torch.Tensor, memory_pad: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """steps [M, T, 4]: the steps written so far (BOS first). Returns hidden states [M, T, D]."""
        y = sum(emb(steps[..., i]) for i, emb in enumerate(self.slot_emb))
        y = self.drop(y + self.step_pos(torch.arange(steps.shape[1], device=steps.device)))
        pad = steps[..., 0] == PAD
        for layer in self.dec_layers:
            y = layer(y, pad=pad, causal=True, memory=memory, memory_pad=memory_pad)
        return self.dec_norm(y)

    def slot_logits(self, hidden: torch.Tensor, base: torch.Tensor) -> list[torch.Tensor]:
        """Subscript, vowel and sign logits given the hidden state and the chosen base."""
        cond = self.cond_norm(hidden + self.slot_emb[0](base))
        return [out(cond) for out in self.slot_out]

    # ------------------------------------------------------------------ training
    def loss(self, batch: dict, smoothing: float = 0.1, keep_weight: float = 1.0,
             grouped: bool = True) -> tuple[torch.Tensor, dict]:
        memory, memory_pad, keep_logits = self.encode(batch["chars"], batch["case"], batch["msg"],
                                                      batch["pos"], batch["n_msgs"], grouped)
        idx, steps = batch["convert"], batch["steps"]           # steps: BOS, s1..sn, EOS, PAD...
        memory, memory_pad = memory[idx], memory_pad[idx]
        if grouped:     # each group cut to its own longest step sequence and longest word (padding is at the end)
            groups = length_groups((steps[..., 0] != PAD).sum(1) - 1, STEP_EDGES)
        else:
            groups = [(torch.arange(len(idx), device=idx.device), steps.shape[1] - 1)]
        hidden, target = [], []
        for rows, t in groups:
            width = int((~memory_pad[rows]).sum(1).max()) if grouped else memory.shape[1]
            h = self.decode(memory[rows, :width], memory_pad[rows, :width], steps[rows, :t])
            tgt = steps[rows, 1: t + 1]
            real = tgt[..., 0] != PAD
            hidden.append(h[real])
            target.append(tgt[real])
        hidden, target = torch.cat(hidden), torch.cat(target)  # [R, D], [R, 4]: real positions only
        mask = torch.ones(len(target), dtype=torch.bool, device=target.device)
        base = smoothed_ce(self.base_out(hidden), target[..., 0], mask, smoothing)
        slots = [smoothed_ce(lg, target[..., i + 1], mask, smoothing)
                 for i, lg in enumerate(self.slot_logits(hidden, target[..., 0]))]
        logs = {"base": base.item(), "sub": slots[0].item(), "vowel": slots[1].item(), "mark": slots[2].item()}
        total = base + sum(slots)
        if self.cfg.keep_head:
            keep = smoothed_ce(keep_logits, batch["keep"], torch.ones_like(batch["keep"], dtype=torch.bool), 0.0)
            logs["keep"] = keep.item()
            total = total + keep_weight * keep
        return total, logs

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate(self, memory: torch.Tensor, memory_pad: torch.Tensor, beam: int = 1,
                 max_steps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode every word in parallel. Returns steps [M, K, T, 4] (best first, BOS stripped, padded
        after EOS) and their length-normalized log-probabilities [M, K]."""
        max_steps = max_steps or self.cfg.max_steps
        m, k, dev = memory.shape[0], beam, memory.device
        memory = memory.repeat_interleave(k, 0)
        memory_pad = memory_pad.repeat_interleave(k, 0)
        steps = torch.zeros(m * k, 1, 4, dtype=torch.long, device=dev)
        steps[:, 0, 0] = BOS
        score = torch.zeros(m, k, device=dev)
        score[:, 1:] = float("-inf")                              # all beams start identical: keep one
        done = torch.zeros(m * k, dtype=torch.bool, device=dev)
        length = torch.zeros(m * k, device=dev)
        for _ in range(max_steps):
            hidden = self.decode(memory, memory_pad, steps)[:, -1]
            logp = self.base_out(hidden).float().log_softmax(-1)
            logp[:, BOS] = float("-inf")
            logp[:, PAD] = float("-inf")
            logp[done] = float("-inf")
            logp[done, PAD] = 0.0                                 # a finished beam only continues with PAD
            cand, base = logp.topk(k, dim=-1)                     # [M*K, K]
            total = (score.view(-1, 1) + cand).view(m, k * k)
            score, pick = total.topk(k, dim=-1)                   # [M, K]
            parent = pick // k + torch.arange(m, device=dev).unsqueeze(1) * k
            parent = parent.view(-1)
            base = base.view(m, k * k).gather(1, pick).view(-1)
            hidden, steps, done, length = hidden[parent], steps[parent], done[parent], length[parent]
            slot_lp = [lg.float().log_softmax(-1).max(-1) for lg in self.slot_logits(hidden, base)]
            real = base > EOS                                     # slots only matter on real steps
            step = torch.stack([base] + [torch.where(real, s.indices, 0) for s in slot_lp], dim=-1)
            score = score + sum(torch.where(real, s.values, 0.0) for s in slot_lp).view(m, k)
            length = length + (~done).float()
            done = done | (base == EOS) | (base == PAD)
            steps = torch.cat([steps, step.unsqueeze(1)], dim=1)
            if bool(done.all()):
                break
        norm = score / length.view(m, k).clamp(min=1)
        norm, order = norm.sort(dim=-1, descending=True)
        out = steps[:, 1:].view(m, k, -1, 4).gather(1, order[..., None, None].expand(-1, -1, steps.shape[1] - 1, 4))
        out = out.masked_fill((out[..., :1] <= EOS), 0)
        return out, norm
