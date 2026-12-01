"""Run the exported word-syllable model with onnxruntime only (no PyTorch at serving time)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..config import model_config_from
from ..results import Conversion, Word, build_conversion
from ..tokens import tokenize
from .vocab import BOS, EOS, PAD, SyllableVocab, word_features


class OnnxConverter:
    """Greedy decoding on CPU. Same tokenization, keep rule and assembly as `convert.Converter`."""

    def __init__(self, model_dir: str, int8: bool = True, threads: int = 1, keep_threshold: float = 0.5):
        import onnxruntime as ort

        d = Path(model_dir)
        self.cfg = model_config_from(json.loads((d / "model_config.json").read_text(encoding="utf-8")))
        self.vocab = SyllableVocab.from_json((d / "vocab.json").read_text(encoding="utf-8"))
        self.keep_threshold, self.beam = keep_threshold, 1
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        suffix = ".int8.onnx" if int8 and (d / "encoder.int8.onnx").exists() else ".onnx"
        self.encoder = ort.InferenceSession(str(d / f"encoder{suffix}"), opts, providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(d / f"decoder{suffix}"), opts, providers=["CPUExecutionProvider"])

    def convert(self, text: str) -> Conversion:
        tokens = tokenize(text)
        index = [i for i, t in enumerate(tokens) if t.is_word]
        converted: dict[int, Word] = {}
        for start in range(0, len(index), self.cfg.max_words):
            chunk = index[start:start + self.cfg.max_words]
            converted.update(zip(chunk, self._chunk([tokens[i].text for i in chunk]), strict=True))
        return build_conversion(tokens, converted)

    def convert_batch(self, texts: list[str], batch_size: int = 0) -> list[Conversion]:
        return [self.convert(t) for t in texts]

    def _chunk(self, typed: list[str]) -> list[Word]:
        feats = [word_features(w, self.cfg.max_chars) for w in typed]
        width = max(len(f[0]) for f in feats)
        chars = np.array([f[0] + [PAD] * (width - len(f[0])) for f in feats], dtype=np.int64)
        case = np.array([f[1] for f in feats], dtype=np.int64)
        memory, memory_pad, keep_logits = self.encoder.run(None, {"chars": chars, "case": case})
        e = np.exp(keep_logits - keep_logits.max(-1, keepdims=True))
        p_keep = (e[:, 1] / e.sum(-1)).tolist() if self.cfg.keep_head else [0.0] * len(typed)
        idx = [i for i, p in enumerate(p_keep) if p < self.keep_threshold]
        out = [Word(w, w, "keep", round(p, 4)) for w, p in zip(typed, p_keep, strict=True)]
        if not idx:
            return out
        mem, mem_pad = memory[idx], memory_pad[idx]
        steps = np.zeros((len(idx), 1, 4), dtype=np.int64)
        steps[:, 0, 0] = BOS
        done = np.zeros(len(idx), dtype=bool)
        total, length = np.zeros(len(idx)), np.zeros(len(idx))
        for _ in range(self.cfg.max_steps):
            step, logprob = self.decoder.run(None, {"memory": mem, "memory_pad": mem_pad, "steps": steps})
            step[done] = 0
            total += np.where(done, 0.0, logprob)
            length += ~done
            done |= step[:, 0] <= EOS
            step[step[:, 0] <= EOS] = 0
            steps = np.concatenate([steps, step[:, None]], axis=1)
            if done.all():
                break
        for j, i in enumerate(idx):
            text = self.vocab.decode(map(tuple, steps[j, 1:].tolist()))
            out[i] = Word(typed[i], text, "convert", round(math.exp(total[j] / max(1.0, length[j])), 4))
        return out
