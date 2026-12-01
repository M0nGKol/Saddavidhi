"""Typed configuration, loaded from YAML files with `key=value` overrides from the command line."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    kind: str = "word_syllable"   # "word_syllable" (this project's design) or "baseline" (flat char enc-dec)
    d_model: int = 256
    heads: int = 4
    ffn: int = 1024
    dropout: float = 0.1
    # word_syllable
    char_layers: int = 3          # per-word character encoder
    word_layers: int = 3          # message-level word encoder
    dec_layers: int = 2           # syllable decoder (also the baseline's decoder depth)
    max_chars: int = 28           # typed letters per word
    max_words: int = 64           # words per message chunk
    max_steps: int = 32           # syllable steps per typed word
    # ablations
    word_context: bool = True     # False: no word encoder (every word converted on its own)
    factored: bool = True         # False: the decoder writes one Khmer character per step
    keep_head: bool = True        # False: KEEP is an output symbol of the decoder instead of a classifier
    # baseline
    enc_layers: int = 6
    max_len: int = 256            # characters per piece, both sides
    piece_words: int = 8          # words per piece at inference


@dataclass
class TrainConfig:
    shards: list[str] = field(default_factory=lambda: ["data/shards/stage1/shard-*.jsonl.gz"])
    dev: str = "data/shards/stage1/dev.jsonl"
    out_dir: str = "runs/word_syllable_stage1"
    init_from: str | None = None  # checkpoint to start from (stage 2 and 3); `out_dir/last.pt` always wins
    max_steps: int = 200_000
    max_tokens: int = 12_000      # source characters per batch
    lr: float = 7e-4
    warmup: int = 4000
    weight_decay: float = 0.01
    label_smoothing: float = 0.1
    keep_weight: float = 1.0
    grad_clip: float = 1.0
    amp: bool = True              # fp16 autocast on CUDA (a T4 has no bf16)
    workers: int = 2
    log_every: int = 100
    eval_every: int = 5000
    eval_items: int = 1000
    save_minutes: float = 15.0    # Colab can disconnect at any time
    seed: int = 13
    vocab_records: int = 300_000  # records read to build the syllable vocabulary
    vocab_min_count: int = 5


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _apply(obj: Any, data: dict) -> None:
    names = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            raise KeyError(f"unknown config key: {key!r} in {type(obj).__name__}")
        cur = getattr(obj, key)
        if is_dataclass(cur):
            _apply(cur, value)
        else:
            setattr(obj, key, value)


def load_config(paths: list[str | Path] = (), overrides: list[str] = ()) -> Config:
    """Merge YAML files in order, then apply overrides such as `train.lr=3e-4` or `model.kind=baseline`."""
    cfg = Config()
    for path in paths:
        _apply(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    for item in overrides:
        key, _, raw = item.partition("=")
        node: dict = {}
        cur = node
        parts = key.split(".")
        for part in parts[:-1]:
            cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = yaml.safe_load(raw)
        _apply(cfg, node)
    return cfg


def model_config_from(data: dict) -> ModelConfig:
    cfg = ModelConfig()
    _apply(cfg, data)
    return cfg
