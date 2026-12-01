"""Run a Samdei Type model on the benchmark with its own package, then score it here.

    pip install "samdei-type[deploy]"
    python scripts/bench_samdei.py samdei-type-mini "Samdei Type Mini v4.0"

Decoding (8-word pieces, beam 5, reranking) is the package's own, so this reproduces the published rows.
"""
import json
import sys
from pathlib import Path

from samdei_type.pipeline import Converter

from saddavidhi.bench import load_bench, score_file

name = sys.argv[1] if len(sys.argv) > 1 else "samdei-type-mini"
label = sys.argv[2] if len(sys.argv) > 2 else name
rows = load_bench()
conv = Converter(f"samdei/{name}")
out = Path("reports/bench") / label.lower().replace(" ", "-")
out.mkdir(parents=True, exist_ok=True)
with (out / "hyps.jsonl").open("w", encoding="utf-8") as f:
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        for row, hyp in zip(chunk, conv.convert_batch([r["latin"] for r in chunk]), strict=True):
            f.write(json.dumps({"id": row["id"], "hyp": hyp}, ensure_ascii=False) + "\n")
summary = score_file(out / "hyps.jsonl", label)
print(json.dumps({k: summary[k] for k in ("system", "all_2155", "card_2094", "english_kept")}, ensure_ascii=False))
