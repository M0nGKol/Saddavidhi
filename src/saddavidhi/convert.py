"""Convert typed messages to Khmer script with a trained checkpoint.

    from saddavidhi.convert import Converter
    conv = Converter.from_checkpoint("models/neural/best.pt")
    conv.convert("nh jg tv ABA bank").text
"""

from __future__ import annotations

import math

import torch

from .khmer.normalize import drop_commas
from .neural.checkpoint import load_checkpoint
from .neural.vocab import BASELINE_SRC, BASELINE_TGT, KEEP_SYMBOL, PAD, word_features
from .results import Conversion, Word, build_conversion
from .tokens import tokenize


class Converter:
    def __init__(self, model, cfg, vocab, device: str = "cpu", beam: int = 4, keep_threshold: float = 0.5):
        self.model, self.cfg, self.vocab, self.device = model.to(device).eval(), cfg, vocab, device
        self.beam, self.keep_threshold = beam, keep_threshold

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "cpu", **kwargs) -> Converter:
        model, cfg, vocab, _ = load_checkpoint(path, device)
        return cls(model, cfg, vocab, device, **kwargs)

    def convert(self, text: str) -> Conversion:
        return self.convert_batch([text])[0]

    def convert_batch(self, texts: list[str], batch_size: int = 64) -> list[Conversion]:
        run = self._baseline if self.cfg.kind == "baseline" else self._word_syllable
        out: list[Conversion] = []
        for i in range(0, len(texts), batch_size):
            out.extend(run(texts[i:i + batch_size]))
        return out

    # ------------------------------------------------------------------ word-syllable model
    @torch.no_grad()
    def _word_syllable(self, texts: list[str]) -> list[Conversion]:
        cfg, dev = self.cfg, self.device
        tokens = [tokenize(t) for t in texts]
        rows: list[tuple[list[int], int, int, int]] = []          # (letters, case, chunk, position)
        owner: list[tuple[int, int]] = []                         # (text index, token index) of each row
        chunk = -1
        for ti, toks in enumerate(tokens):
            n = cfg.max_words                                     # forces a new chunk for every text
            for ki, tok in enumerate(toks):
                if not tok.is_word:
                    continue
                if n >= cfg.max_words:
                    chunk, n = chunk + 1, 0
                ids, case = word_features(tok.text, cfg.max_chars)
                rows.append((ids, case, chunk, n))
                owner.append((ti, ki))
                n += 1
        words: dict[tuple[int, int], Word] = {}
        if rows:
            width = max(len(r[0]) for r in rows)
            chars = torch.tensor([r[0] + [PAD] * (width - len(r[0])) for r in rows], device=dev)
            case, msg, pos = (torch.tensor([r[i] for r in rows], device=dev) for i in (1, 2, 3))
            memory, memory_pad, keep_logits = self.model.encode(chars, case, msg, pos, chunk + 1)
            p_keep = keep_logits.float().softmax(-1)[:, 1].tolist() if cfg.keep_head else [0.0] * len(rows)
            idx = [i for i, p in enumerate(p_keep) if p < self.keep_threshold]
            steps = score = None
            if idx:
                sel = torch.tensor(idx, device=dev)
                steps, score = self.model.generate(memory[sel], memory_pad[sel], beam=self.beam)
                steps, score = steps.tolist(), score.tolist()
            where = {i: j for j, i in enumerate(idx)}
            for i, key in enumerate(owner):
                typed = tokens[key[0]][key[1]].text
                if i not in where:
                    words[key] = Word(typed, typed, "keep", round(p_keep[i], 4))
                    continue
                beams = [[tuple(s) for s in b] for b in steps[where[i]]]
                if beams[0] and beams[0][0][0] == KEEP_SYMBOL:    # "no keep head" ablation
                    words[key] = Word(typed, typed, "keep", round(math.exp(score[where[i]][0]), 4))
                    continue
                texts_k = [self.vocab.decode(b) for b in beams]
                alts = [t for n, t in enumerate(texts_k[1:], 1)
                        if t and t != texts_k[0] and t not in texts_k[1:n] and score[where[i]][n] > -1e9]
                words[key] = Word(typed, texts_k[0], "convert", round(math.exp(score[where[i]][0]), 4), alts[:3])
        return [build_conversion(toks, {ki: w for (t, ki), w in words.items() if t == ti})
                for ti, toks in enumerate(tokens)]

    # ------------------------------------------------------------------ baseline
    @torch.no_grad()
    def _baseline(self, texts: list[str]) -> list[Conversion]:
        cfg, dev = self.cfg, self.device
        pieces, owner = [], []
        for ti, text in enumerate(texts):
            cur: list[str] = []
            for word in text.split():
                cur.append(word)
                if len(cur) >= cfg.piece_words or word[-1] in ",.;:?!":
                    pieces.append(" ".join(cur)[: cfg.max_len])
                    owner.append(ti)
                    cur = []
            if cur:
                pieces.append(" ".join(cur)[: cfg.max_len])
                owner.append(ti)
        outputs: list[list[str]] = [[] for _ in texts]
        if pieces:
            width = max(map(len, pieces))
            src = torch.tensor([BASELINE_SRC.encode(p) + [PAD] * (width - len(p)) for p in pieces], device=dev)
            ids, _ = self.model.generate(*self.model.encode(src), beam=self.beam)
            for ti, best in zip(owner, ids[:, 0].tolist(), strict=True):
                outputs[ti].append(BASELINE_TGT.decode(best))
        return [Conversion(drop_commas(" ".join(parts))) for parts in outputs]
