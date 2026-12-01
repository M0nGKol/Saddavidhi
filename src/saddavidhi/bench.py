"""Samdei Type Bench (CC BY 4.0, https://huggingface.co/datasets/samdei/samdei-type-bench).

The benchmark is a locked test set: it is never used for training, tuning or picking a checkpoint.
Scores follow the dataset card: main `latin` input against main `khmer` target, outputs scored after
`drop_commas`. Two item sets are reported:

* all 2,155 items - valid here, because Saddavidhi is not trained on Samdei Type data;
* the 2,094 items the card uses for the Samdei Type models (61 leaked items removed), for a like-for-like row.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .metrics import english_kept, latin_left, score

BENCH_PATH = "data/external/samdei-type-bench/test.jsonl"
BENCH_URL = "https://huggingface.co/datasets/samdei/samdei-type-bench/resolve/main/data/test.jsonl"
EXCLUDED = frozenset("""
sb-0056 sb-0063 sb-0069 sb-0088 sb-0114 sb-0146 sb-0180 sb-0221 sb-0249 sb-0300
sb-0320 sb-0455 sb-0459 sb-0461 sb-0513 sb-0525 sb-0539 sb-0562 sb-0596 sb-0612
sb-0710 sb-0755 sb-0770 sb-0795 sb-0853 sb-0858 sb-0885 sb-0912 sb-0941 sb-0948
sb-1038 sb-1068 sb-1189 sb-1193 sb-1202 sb-1230 sb-1292 sb-1330 sb-1355 sb-1400
sb-1403 sb-1415 sb-1461 sb-1524 sb-1558 sb-1592 sb-1620 sb-1692 sb-1770 sb-1800
sb-1845 sb-1847 sb-1852 sb-1873 sb-1896 sb-1914 sb-1946 sb-1965 sb-2019 sb-2033
sb-2120
""".split())


def load_bench(path: str | Path = BENCH_PATH) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found. Download it first:\n  mkdir -p {p.parent} && curl -L -o {p} {BENCH_URL}")
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]


def subsets(row: dict) -> list[str]:
    """Groups for error analysis (an item can be in several). Headline numbers use the whole set."""
    n = len(row["latin"])
    out = ["len<=40" if n <= 40 else "len41-80" if n <= 80 else "len81-132" if n <= 132 else "len>132"]
    if len(row["latin"].split()) == 1:
        out.append("single_word")
    if any(c.isdigit() for c in row["latin"]):
        out.append("has_digits")
    if any("a" <= c.lower() <= "z" for c in row["khmer"]):
        out.append("keeps_english")
    if not row.get("latin_variants"):
        out.append("no_variants")
    return out


def summarize(system: str, rows: list[dict], hyps: list[str], **extra) -> dict:
    refs = [r["khmer"] for r in rows]
    keep = [i for i, r in enumerate(rows) if r["id"] not in EXCLUDED]
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        for g in subsets(row):
            groups.setdefault(g, []).append(i)
    return {
        "system": system,
        "benchmark": "samdei-type-bench test, scored after drop_commas",
        "all_2155": score(hyps, refs),
        "card_2094": score([hyps[i] for i in keep], [refs[i] for i in keep]),
        "english_kept": english_kept(hyps, refs),
        "latin_left": latin_left(hyps, refs),
        "subsets": {g: score([hyps[i] for i in idx], [refs[i] for i in idx]) for g, idx in sorted(groups.items())},
        **extra,
    }


def write_run(out_dir: str | Path, rows: list[dict], hyps: list[str], summary: dict) -> None:
    """Every output is saved next to the summary, so anyone can re-score a published number."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "hyps.jsonl").open("w", encoding="utf-8") as f:
        for row, hyp in zip(rows, hyps, strict=True):
            f.write(json.dumps({"id": row["id"], "latin": row["latin"], "khmer": row["khmer"], "hyp": hyp},
                               ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def run_bench(converter, system: str, out_dir: str | Path, bench: str | Path = BENCH_PATH,
              limit: int | None = None) -> dict:
    rows = load_bench(bench)[:limit]
    start = time.perf_counter()
    hyps = [c.text for c in converter.convert_batch([r["latin"] for r in rows])]
    ms = 1000 * (time.perf_counter() - start) / max(1, len(rows))
    summary = summarize(system, rows, hyps, ms_per_message=round(ms, 2), beam=converter.beam,
                        model_kind=converter.cfg.kind)
    write_run(out_dir, rows, hyps, summary)
    return summary


def score_file(hyps_path: str | Path, system: str, bench: str | Path = BENCH_PATH) -> dict:
    """Score another system's outputs: a JSONL file of {"id", "hyp"}."""
    rows = load_bench(bench)
    by_id = {d["id"]: d["hyp"] for d in map(json.loads, Path(hyps_path).open(encoding="utf-8"))}
    missing = [r["id"] for r in rows if r["id"] not in by_id]
    if missing:
        raise SystemExit(f"{hyps_path}: {len(missing)} items have no output (first: {missing[0]})")
    hyps = [by_id[r["id"]] for r in rows]
    summary = summarize(system, rows, hyps)
    write_run(Path(hyps_path).parent, rows, hyps, summary)
    return summary


def table(summary_paths: list[str]) -> str:
    runs = sorted((json.loads(Path(p).read_text(encoding="utf-8")) for p in summary_paths),
                  key=lambda s: s["all_2155"]["cer"])
    lines = ["| System | CER (2,155) | Exact | CER (2,094) | Exact | English kept | Latin left |",
             "|---|---|---|---|---|---|---|"]
    for s in runs:
        a, c = s["all_2155"], s["card_2094"]
        lines.append(f"| {s['system']} | {a['cer']:.3f} | {a['exact']:.0%} | {c['cer']:.3f} | {c['exact']:.0%} "
                     f"| {s['english_kept']['kept']:.0%} | {s['latin_left']} |")
    return "\n".join(lines)
