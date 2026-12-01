"""Generate training shards: real Khmer sentences -> word-aligned typed/Khmer records.

Output layout (``out_dir``):
    shard-00000.jsonl.gz ...   training records, `shard_size` per file
    dev.jsonl                  held-out records from sentences never used for training
    stats.json                 counts, coverage and the exact configuration, for DATA.md

Sentences are assigned to train or dev by a hash of their text, so the split never changes and no
sentence can sit on both sides. Records whose Khmer equals a benchmark item are dropped.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

from ..khmer.normalize import canon
from ..khmer.segment import segment
from ..tokens import CONVERT
from .generate import GenConfig, make_record, romanizable_spans, sample_window
from .resources import Resources
from .romanizer import PERSONAS, Typist
from .sources import iter_sentences

_STATE: dict = {}


def target_text(record: dict) -> str:
    return "".join(w[1] for w in record["w"])


def load_banned(bench_path: str | Path | None, min_chars: int = 8) -> set[str]:
    """Canonical Khmer of every benchmark message long enough to be more than a common word."""
    if not bench_path or not Path(bench_path).exists():
        return set()
    banned = set()
    for line in Path(bench_path).open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            for text in [row["khmer"], *row.get("khmer_variants", [])]:
                c = canon(text).rstrip("។")
                if len(c) >= min_chars:
                    banned.add(c)
    return banned


def _init(lexicon: str, resources_dir: str, cfg: dict, banned: set[str], variants: int, dev_permille: int, seed: int):
    _STATE.update(res=Resources.load(lexicon, resources_dir), cfg=GenConfig(**cfg), banned=banned,
                  variants=variants, dev_permille=dev_permille, seed=seed)


def _work(sentences: list[str]) -> tuple[list[dict], list[dict], Counter]:
    res, cfg = _STATE["res"], _STATE["cfg"]
    probe = Typist(res, PERSONAS["careful"], random.Random(0))
    train, dev, stats = [], [], Counter()
    for sent in sentences:
        digest = hashlib.sha1(sent.encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big") ^ _STATE["seed"])
        is_dev = int.from_bytes(digest[8:12], "big") % 1000 < _STATE["dev_permille"]
        tokens = segment(sent)
        spans = [s for s in romanizable_spans(tokens, probe) if s[1] > s[0]]
        stats["sentences"] += 1
        stats["tokens"] += len(tokens)
        stats["tokens_covered"] += sum(e - s for s, e in spans)
        if not spans:
            stats["sentences_skipped"] += 1
            continue
        for _ in range(1 if is_dev else _STATE["variants"]):
            s, e = rng.choices(spans, weights=[e - s for s, e in spans], k=1)[0]
            a, b = sample_window(e - s, cfg, rng)
            rec = make_record(tokens[s + a:s + b], res, cfg, rng)
            if rec is None:
                stats["records_empty"] += 1
            elif canon(target_text(rec)) in _STATE["banned"]:
                stats["records_banned"] += 1
            else:
                (dev if is_dev else train).append(rec)
                stats[f"persona_{rec['p']}"] += 1
                stats["words"] += len(rec["w"])
                stats["words_convert"] += sum(w[2] == CONVERT for w in rec["w"])
    return train, dev, stats


def _chunks(it, size: int):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def build(inputs: list[str], out_dir: str, lexicon: str, resources_dir: str, cfg: GenConfig,
          bench: str | None = None, variants: int = 4, max_records: int | None = None,
          shard_size: int = 200_000, dev_permille: int = 2, max_dev: int = 3000, workers: int = 2,
          seed: int = 13, source: str = "rule") -> dict:
    """Write shards under `out_dir` and return the statistics that were saved to stats.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    banned = load_banned(bench)
    args = (lexicon, resources_dir, asdict(cfg), banned, variants, dev_permille, seed)
    stats: Counter = Counter()
    dev: list[dict] = []
    shard, n_shards, n_train = [], 0, 0
    shuffle = random.Random(seed)

    def flush() -> None:
        nonlocal shard, n_shards
        if shard:
            shuffle.shuffle(shard)
            with gzip.open(out / f"shard-{n_shards:05d}.jsonl.gz", "wt", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in shard)
            n_shards += 1
            shard = []

    chunks = _chunks(iter_sentences(inputs), 500)
    pool = Pool(workers, initializer=_init, initargs=args) if workers > 1 else None
    if pool is None:
        _init(*args)
    try:
        for train, dev_part, part in (pool.imap(_work, chunks) if pool else map(_work, chunks)):
            stats.update(part)
            dev.extend(dev_part[: max(0, max_dev - len(dev))])
            for rec in train:
                rec["src"] = source
                shard.append(rec)
                n_train += 1
                if len(shard) >= shard_size:
                    flush()
            if max_records and n_train >= max_records:
                break
    finally:
        if pool:
            pool.terminate()
    flush()
    with (out / "dev.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in dev)
    summary = {"records_train": n_train, "records_dev": len(dev), "shards": n_shards,
               "token_coverage": round(stats["tokens_covered"] / max(1, stats["tokens"]), 4),
               "banned_benchmark_items": len(banned), "config": asdict(cfg), "variants": variants,
               "seed": seed, "inputs": [str(p) for p in inputs], **dict(sorted(stats.items()))}
    (out / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary
