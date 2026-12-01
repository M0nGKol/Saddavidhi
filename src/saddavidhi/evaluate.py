"""Score a converter on word-aligned records (the dev set written by the data generator)."""

from __future__ import annotations

import time

from .convert import Converter
from .metrics import english_kept, latin_left, score
from .neural.data import record_strings
from .tokens import CONVERT, KEEP


def evaluate_records(converter: Converter, records: list[dict], batch_size: int = 64) -> dict:
    """CER and exact match on the whole pipeline, plus how well the keep/convert decision is made."""
    pairs = [record_strings(r["w"]) for r in records]
    start = time.perf_counter()
    results = converter.convert_batch([p[0] for p in pairs], batch_size)
    seconds = time.perf_counter() - start
    hyps, refs = [r.text for r in results], [p[1] for p in pairs]
    out = {**score(hyps, refs), "english_kept": english_kept(hyps, refs)["kept"],
           "latin_left": latin_left(hyps, refs), "ms_per_message": round(1000 * seconds / max(1, len(pairs)), 2)}
    right = total = 0
    for rec, res in zip(records, results, strict=True):
        gold = [w[2] for w in rec["w"] if w[2] in (CONVERT, KEEP)]
        pred = [w.action for w in res.words if w.action != "pass"]
        if len(gold) == len(pred):
            total += len(gold)
            right += sum((g == KEEP) == (p == "keep") for g, p in zip(gold, pred, strict=True))
    if total:
        out["keep_accuracy"] = round(right / total, 4)
    return out
