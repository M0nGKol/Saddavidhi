"""Training loop built for Colab's free GPU: fp16 autocast, batches sized by characters, a checkpoint
every few minutes, and automatic resume from `out_dir/last.pt` after a disconnect.

    saddavidhi train --config configs/model/word_syllable_mini.yaml configs/train/colab_t4.yaml
"""

from __future__ import annotations

import glob
import itertools
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..convert import Converter
from ..evaluate import evaluate_records
from ..neural.checkpoint import build_model, count_parameters, save_checkpoint
from ..neural.data import ShardBatches, read_records
from ..neural.vocab import SyllableVocab
from ..tokens import CONVERT


def lr_at(step: int, base: float, warmup: int, max_steps: int, floor: float = 0.05) -> float:
    """Linear warm-up, then cosine decay to `floor * base`."""
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def build_vocab(patterns: list[str], max_records: int, min_count: int) -> SyllableVocab:
    files = sorted(f for p in patterns for f in glob.glob(p))
    records = itertools.islice(itertools.chain.from_iterable(read_records(f) for f in files), max_records)
    return SyllableVocab.build((w[1] for r in records for w in r["w"] if w[2] == CONVERT and w[1]), min_count)


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def train(cfg: Config, device: str | None = None) -> dict:
    """Train until `max_steps`. Returns the last evaluation. Safe to call again: it resumes."""
    tc, mc = cfg.train, cfg.model
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(tc.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(tc.seed)
    torch.manual_seed(tc.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    last = out / "last.pt"
    source = last if last.exists() else Path(tc.init_from) if tc.init_from else None
    state = torch.load(source, map_location="cpu", weights_only=False) if source else {}
    resuming = source == last and last.exists()

    vocab = None
    if mc.kind != "baseline":
        vocab = (SyllableVocab.from_json(state["vocab"]) if state.get("vocab")
                 else build_vocab(tc.shards, tc.vocab_records, tc.vocab_min_count))
    model = build_model(mc, vocab).to(device)
    if state:
        model.load_state_dict(state["model"])
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optim = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                               {"params": no_decay, "weight_decay": 0.0}], lr=tc.lr, betas=(0.9, 0.98), eps=1e-9)
    use_amp = tc.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, best = 0, float("inf")
    if resuming:
        optim.load_state_dict(state["optim"])
        scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state.get("best", best)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1) + "\n", encoding="utf-8")
    print(f"{mc.kind}: {count_parameters(model) / 1e6:.2f}M parameters on {device}; "
          f"{'resuming at' if resuming else 'starting at'} step {step}", flush=True)

    dev = list(itertools.islice(read_records(tc.dev), tc.eval_items)) if Path(tc.dev).exists() else []
    data = ShardBatches(tc.shards, mc, vocab, tc.max_tokens, seed=tc.seed + step)
    loader = DataLoader(data, batch_size=None, num_workers=tc.workers, pin_memory=device == "cuda",
                        prefetch_factor=4 if tc.workers else None, persistent_workers=bool(tc.workers))

    def save(path: Path, **extra) -> None:
        save_checkpoint(path, model, mc, vocab, optim=optim.state_dict(), scaler=scaler.state_dict(),
                        step=step, best=best, **extra)

    def evaluate() -> dict:
        model.eval()
        result = evaluate_records(Converter(model, mc, vocab, device, beam=1), dev)
        model.train()
        return result

    log_path = out / "metrics.jsonl"
    result: dict = {}
    model.train()
    saved_at = started = time.time()
    running: dict[str, float] = {}
    for batch in loader:
        if step >= tc.max_steps:
            break
        lr = lr_at(step, tc.lr, tc.warmup, tc.max_steps)
        for group in optim.param_groups:
            group["lr"] = lr
        batch = _to(batch, device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            loss, logs = model.loss(batch, tc.label_smoothing, tc.keep_weight)
        optim.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(optim)
        scaler.update()
        step += 1
        for k, v in {"loss": loss.item(), **logs}.items():
            running[k] = running.get(k, 0.0) + v
        if step % tc.log_every == 0:
            row = {"step": step, "lr": round(lr, 6), **{k: round(v / tc.log_every, 4) for k, v in running.items()},
                   "steps_per_s": round(tc.log_every / (time.time() - started), 2)}
            print(json.dumps(row), flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            running, started = {}, time.time()
        if dev and (step % tc.eval_every == 0 or step == tc.max_steps):
            result = {"step": step, "dev": evaluate()}
            print(json.dumps(result), flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
            if result["dev"]["cer"] < best:
                best = result["dev"]["cer"]
                save(out / "best.pt", dev=result["dev"])
            save(last)
            saved_at = time.time()
        elif time.time() - saved_at > tc.save_minutes * 60:
            save(last)
            saved_at = time.time()
    save(last)
    return result
