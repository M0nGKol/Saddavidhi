"""Export a word-syllable checkpoint to two ONNX graphs for CPU serving without PyTorch.

    encoder.onnx   letters and case of the words of one message -> decoder memory + keep logits
    decoder.onnx   memory + steps written so far -> the next step of every word (greedy)

Both are quantized to int8 by default (about 4x smaller). `infer_onnx.OnnxConverter` runs them.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .checkpoint import load_checkpoint
from .word_syllable import WordSyllableModel


class _Encoder(nn.Module):
    def __init__(self, model: WordSyllableModel):
        super().__init__()
        self.m = model

    def forward(self, chars: torch.Tensor, case: torch.Tensor):
        x, pad, word = self.m.encode_words(chars, case)
        if self.m.word_layers:
            pos = torch.arange(chars.shape[0], device=chars.device)
            word = self.m.contextualize((word + self.m.word_pos(pos)).unsqueeze(0), None).squeeze(0)
        return self.m.memory(x, pad, word)


class _DecoderStep(nn.Module):
    def __init__(self, model: WordSyllableModel):
        super().__init__()
        self.m = model

    def forward(self, memory: torch.Tensor, memory_pad: torch.Tensor, steps: torch.Tensor):
        hidden = self.m.decode(memory, memory_pad, steps)[:, -1]
        base_lp, base = self.m.base_out(hidden).log_softmax(-1)[:, 2:].max(-1)   # never BOS or PAD
        base = base + 2
        slots = [lg.log_softmax(-1).max(-1) for lg in self.m.slot_logits(hidden, base)]
        step = torch.stack([base] + [s.indices for s in slots], dim=-1)
        return step, base_lp + sum(s.values for s in slots)


def export(checkpoint: str, out_dir: str, quantize: bool = True, opset: int = 17) -> dict:
    model, cfg, vocab, _ = load_checkpoint(checkpoint)
    if cfg.kind != "word_syllable":
        raise SystemExit("ONNX export is implemented for the word_syllable model")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chars = torch.randint(5, 20, (3, 7))
    case = torch.zeros(3, dtype=torch.long)
    memory, memory_pad, _ = _Encoder(model)(chars, case)
    steps = torch.zeros(3, 2, 4, dtype=torch.long)
    steps[:, 0, 0] = 1
    common = dict(opset_version=opset, dynamo=False, do_constant_folding=True)
    torch.onnx.export(_Encoder(model), (chars, case), str(out / "encoder.onnx"),
                      input_names=["chars", "case"], output_names=["memory", "memory_pad", "keep_logits"],
                      dynamic_axes={"chars": {0: "words", 1: "letters"}, "case": {0: "words"},
                                    "memory": {0: "words", 1: "slots"}, "memory_pad": {0: "words", 1: "slots"},
                                    "keep_logits": {0: "words"}}, **common)
    torch.onnx.export(_DecoderStep(model), (memory, memory_pad, steps), str(out / "decoder.onnx"),
                      input_names=["memory", "memory_pad", "steps"], output_names=["step", "logprob"],
                      dynamic_axes={"memory": {0: "words", 1: "slots"}, "memory_pad": {0: "words", 1: "slots"},
                                    "steps": {0: "words", 1: "time"}, "step": {0: "words"},
                                    "logprob": {0: "words"}}, **common)
    files = ["encoder.onnx", "decoder.onnx"]
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        for name in list(files):
            quantize_dynamic(str(out / name), str(out / name.replace(".onnx", ".int8.onnx")),
                             weight_type=QuantType.QInt8)
            files.append(name.replace(".onnx", ".int8.onnx"))
    (out / "vocab.json").write_text(vocab.to_json(), encoding="utf-8")
    (out / "model_config.json").write_text(json.dumps(asdict(cfg), indent=1) + "\n", encoding="utf-8")
    return {"out_dir": str(out), "files": {f: (out / f).stat().st_size for f in files}}
