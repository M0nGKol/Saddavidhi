"""Turn word-aligned records into training batches for either model.

Shards are streamed, so the whole dataset never has to fit in memory: each worker reads a slice of
every shard, gathers a bucket of examples, sorts the bucket by length and cuts it into batches of
about `max_tokens` source characters. Batches of similar length waste little padding.
"""

from __future__ import annotations

import glob
import gzip
import json
import random
from collections.abc import Iterator

import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..config import ModelConfig
from ..tokens import CONVERT, KEEP, PASS, assemble
from .vocab import BASELINE_SRC, BASELINE_TGT, BOS, EOS, KEEP_SYMBOL, PAD, SyllableVocab, word_features


def read_records(path: str) -> Iterator[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def record_strings(words: list[list]) -> tuple[str, str]:
    """The typed message and its Khmer target, as plain strings (punctuation attaches to the left)."""
    src: list[str] = []
    pieces: list[tuple[str, str]] = []
    for typed, km, tag in words:
        punct = tag == PASS and len(typed) == 1 and not typed.isalnum()
        if punct and src and typed not in "([{":
            src[-1] += typed
        else:
            src.append(typed)
        pieces.append((km, "km") if tag == CONVERT else (typed, "punct" if punct else "kept"))
    return " ".join(src), assemble(pieces)


# ------------------------------------------------------------------ word-syllable model
def featurize_words(words: list[list], cfg: ModelConfig, vocab: SyllableVocab) -> dict:
    """One message chunk: letters and case of each typed word, keep labels, syllable steps."""
    chars, case, keep, steps = [], [], [], []
    for typed, km, tag in words:
        if tag == PASS:
            continue
        ids, cs = word_features(typed, cfg.max_chars)
        if not ids:
            continue
        chars.append(ids)
        case.append(cs)
        keep.append(int(tag == KEEP))
        if tag == KEEP:
            steps.append(None if cfg.keep_head else [(KEEP_SYMBOL, 0, 0, 0)])
        else:
            steps.append(vocab.encode(km, cfg.factored)[: cfg.max_steps - 1])
    return {"chars": chars, "case": case, "keep": keep, "steps": steps, "size": sum(map(len, chars))}


def split_words(words: list[list], max_words: int) -> Iterator[list[list]]:
    """Chunks of at most `max_words` model words; a chunk never starts with the empty half of a split word."""
    chunk, n = [], 0
    for w in words:
        starts_new = w[2] != PASS and n >= max_words and not (w[2] == CONVERT and not w[1])
        if starts_new:
            yield chunk
            chunk, n = [], 0
        chunk.append(w)
        n += w[2] != PASS
    if chunk:
        yield chunk


def collate_words(items: list[dict]) -> dict:
    n = sum(len(it["chars"]) for it in items)
    width = max(len(c) for it in items for c in it["chars"])
    chars = torch.zeros(n, width, dtype=torch.long)
    case, keep = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    msg, pos = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    convert, all_steps = [], []
    i = 0
    for m, it in enumerate(items):
        for p, ids in enumerate(it["chars"]):
            chars[i, : len(ids)] = torch.tensor(ids)
            case[i], keep[i], msg[i], pos[i] = it["case"][p], it["keep"][p], m, p
            if it["steps"][p] is not None:
                convert.append(i)
                all_steps.append(it["steps"][p])
            i += 1
    depth = max(map(len, all_steps), default=0) + 2
    steps = torch.zeros(len(all_steps), depth, 4, dtype=torch.long)
    for j, st in enumerate(all_steps):
        steps[j, 0, 0] = BOS
        if st:
            steps[j, 1: len(st) + 1] = torch.tensor(st)
        steps[j, len(st) + 1, 0] = EOS
    return {"chars": chars, "case": case, "keep": keep, "msg": msg, "pos": pos, "n_msgs": len(items),
            "convert": torch.tensor(convert, dtype=torch.long), "steps": steps}


# ------------------------------------------------------------------ baseline
def featurize_chars(words: list[list], cfg: ModelConfig) -> dict | None:
    src, tgt = record_strings(words)
    if not src or not tgt or len(src) > cfg.max_len or len(tgt) > cfg.max_len - 1:
        return None
    return {"src": BASELINE_SRC.encode(src), "tgt": [BOS, *BASELINE_TGT.encode(tgt), EOS], "size": len(src)}


def collate_chars(items: list[dict]) -> dict:
    def pad(seqs: list[list[int]]) -> torch.Tensor:
        out = torch.full((len(seqs), max(map(len, seqs))), PAD, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s)
        return out

    return {"src": pad([it["src"] for it in items]), "tgt": pad([it["tgt"] for it in items])}


def examples(record: dict, cfg: ModelConfig, vocab: SyllableVocab | None, rng: random.Random) -> Iterator[dict]:
    """Training examples of one record for the configured model."""
    words = record["w"]
    if cfg.kind == "baseline":       # trained on pieces, as it is decoded: at most ~1.5x piece_words
        for chunk in split_words(words, rng.randint(cfg.piece_words, cfg.piece_words + 4)):
            ex = featurize_chars(chunk, cfg)
            if ex:
                yield ex
    else:
        for chunk in split_words(words, cfg.max_words):
            ex = featurize_words(chunk, cfg, vocab)
            if ex["chars"] and any(s is not None for s in ex["steps"]):
                yield ex


class ShardBatches(IterableDataset):
    """Endless stream of collated batches from gzip JSONL shards."""

    def __init__(self, patterns: list[str], cfg: ModelConfig, vocab: SyllableVocab | None, max_tokens: int,
                 seed: int = 0, bucket: int = 4096):
        self.files = sorted(f for p in patterns for f in glob.glob(p))
        if not self.files:
            raise FileNotFoundError(f"no shards match {patterns}")
        self.cfg, self.vocab, self.max_tokens, self.seed, self.bucket = cfg, vocab, max_tokens, seed, bucket
        self.collate = collate_chars if cfg.kind == "baseline" else collate_words

    def _batches(self, pool: list[dict], rng: random.Random) -> list[dict]:
        pool.sort(key=lambda ex: ex["size"])
        batches, cur, longest = [], [], 0
        for ex in pool:
            longest = max(longest, ex["size"])
            if cur and longest * (len(cur) + 1) > self.max_tokens:
                batches.append(cur)
                cur, longest = [], ex["size"]
            cur.append(ex)
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return [self.collate(b) for b in batches]

    def __iter__(self) -> Iterator[dict]:
        info = get_worker_info()
        wid, n_workers = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        while True:
            files = self.files[:]
            rng.shuffle(files)
            pool: list[dict] = []
            for path in files:
                for i, record in enumerate(read_records(path)):
                    if i % n_workers != wid:
                        continue
                    pool.extend(examples(record, self.cfg, self.vocab, rng))
                    if len(pool) >= self.bucket:
                        yield from self._batches(pool, rng)
                        pool = []
            if pool:
                yield from self._batches(pool, rng)
