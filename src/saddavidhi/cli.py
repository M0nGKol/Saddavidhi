"""Command line: `saddavidhi <command> --help`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def cmd_download(a) -> None:
    from .datagen.sources import download_fineweb2
    _print({"documents": download_fineweb2(a.out, a.docs), "out": a.out})


def cmd_coverage(a) -> None:
    from .datagen.coverage import syllable_coverage
    _print(syllable_coverage(a.input, a.limit, a.min_count))


def cmd_generate(a) -> None:
    import yaml

    from .datagen.build import build
    from .datagen.generate import GenConfig
    spec = yaml.safe_load(open(a.config, encoding="utf-8"))
    gen = GenConfig(**spec.pop("gen", {}))
    # Config paths are relative to the repository that holds the config, so any working directory works.
    # Paths given on the command line stay relative to the working directory, as usual.
    cfg_path = Path(a.config).resolve()
    root = next((d for d in cfg_path.parents if (d / "pyproject.toml").exists()), cfg_path.parent)
    spec["inputs"] = [str(root / p) for p in spec.get("inputs", [])]
    for key in ("out_dir", "lexicon", "resources_dir", "bench"):
        if spec.get(key):
            spec[key] = str(root / spec[key])   # an absolute path stays as it is
    for key in ("inputs", "out_dir", "max_records", "workers"):
        if getattr(a, key, None) is not None:
            spec[key] = getattr(a, key)
    summary = build(cfg=gen, **spec)
    _print({k: v for k, v in summary.items() if k not in ("config", "inputs")})


def cmd_llm_romanize(a) -> None:
    import gzip
    from collections import Counter

    from .datagen.llm_romanize import ollama_client, romanize_sentences
    from .datagen.resources import Resources
    from .datagen.sources import iter_sentences
    from .khmer.segment import segment
    res = Resources.load(a.lexicon, a.resources)
    sentences = (segment(s) for i, s in enumerate(iter_sentences(a.input)) if i < a.limit)
    status: Counter = Counter()
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for record, why in romanize_sentences(sentences, ollama_client(a.model, a.host), res):
            status[why] += 1
            if record:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    _print(dict(status))


def cmd_train(a) -> None:
    from .config import load_config
    from .train.trainer import train
    _print(train(load_config(a.config, a.overrides), a.device))


def _converter(a):
    from .convert import Converter
    return Converter.from_checkpoint(a.checkpoint, a.device, beam=a.beam)


def cmd_evaluate(a) -> None:
    import itertools

    from .evaluate import evaluate_records
    from .neural.data import read_records
    _print(evaluate_records(_converter(a), list(itertools.islice(read_records(a.data), a.limit))))


def cmd_convert(a) -> None:
    conv = _converter(a)
    for text in a.text or (line.rstrip("\n") for line in sys.stdin):
        result = conv.convert(text)
        if a.json:
            _print({"input": text, "khmer": result.text, "words": [w.__dict__ for w in result.words]})
        else:
            print(result.text)


def cmd_bench(a) -> None:
    from . import bench
    if a.action == "run":
        summary = bench.run_bench(_converter(a), a.system, a.out, a.bench, a.limit)
    elif a.action == "score":
        summary = bench.score_file(a.hyps, a.system, a.bench)
    else:
        print(bench.table(a.summaries))
        return
    _print({k: summary[k] for k in ("system", "all_2155", "card_2094", "english_kept", "latin_left")})


def cmd_export(a) -> None:
    from .neural.export_onnx import export
    _print(export(a.checkpoint, a.out, quantize=not a.no_quantize))


def cmd_gate(a) -> None:
    from .gate import gate
    report = gate(a.checkpoint, a.summary, a.models_dir, a.version, tolerance=a.tolerance, force=a.force)
    _print(report)
    if not report["passed"]:
        raise SystemExit(1)


def cmd_serve(a) -> None:
    import os

    import uvicorn
    os.environ.setdefault("SADDAVIDHI_CHECKPOINT", a.checkpoint)
    uvicorn.run("saddavidhi.server:app", host=a.host, port=a.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="saddavidhi", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def model_args(s) -> None:
        s.add_argument("--checkpoint", required=True)
        s.add_argument("--device", default="cpu")
        s.add_argument("--beam", type=int, default=4)

    s = sub.add_parser("download", help="stream Khmer FineWeb-2 documents into a text file")
    s.add_argument("--out", default="data/raw/fineweb2_km.txt")
    s.add_argument("--docs", type=int, default=50_000)
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("coverage", help="how much Khmer text the syllable slots cover")
    s.add_argument("--input", nargs="+", required=True)
    s.add_argument("--limit", type=int, default=20_000)
    s.add_argument("--min-count", type=int, default=5)
    s.set_defaults(func=cmd_coverage)

    s = sub.add_parser("generate", help="build training shards from Khmer text")
    s.add_argument("--config", required=True, help="a file in configs/data/")
    s.add_argument("--inputs", nargs="+")
    s.add_argument("--out-dir", dest="out_dir")
    s.add_argument("--max-records", dest="max_records", type=int)
    s.add_argument("--workers", type=int)
    s.set_defaults(func=cmd_generate)

    s = sub.add_parser("llm-romanize", help="stage-2 records from a local LLM (Ollama)")
    s.add_argument("--input", nargs="+", required=True)
    s.add_argument("--out", required=True, help="e.g. data/shards/stage2/shard-llm.jsonl.gz")
    s.add_argument("--model", default="gemma3:12b")
    s.add_argument("--host", default="http://localhost:11434")
    s.add_argument("--limit", type=int, default=20_000)
    s.add_argument("--lexicon", default="data/raw/google_km_lexicon.tsv")
    s.add_argument("--resources", default="data/resources")
    s.set_defaults(func=cmd_llm_romanize)

    s = sub.add_parser("train", help="train or resume a model")
    s.add_argument("--config", nargs="+", required=True)
    s.add_argument("--device", default=None)
    s.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set train.lr=3e-4 model.factored=false")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("evaluate", help="score a checkpoint on word-aligned records")
    model_args(s)
    s.add_argument("--data", required=True)
    s.add_argument("--limit", type=int, default=None)
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("convert", help="convert text (arguments, or lines on stdin)")
    model_args(s)
    s.add_argument("text", nargs="*")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_convert)

    s = sub.add_parser("bench", help="Samdei Type Bench: run a checkpoint, score a file, print the table")
    bs = s.add_subparsers(dest="action", required=True)
    r = bs.add_parser("run")
    model_args(r)
    r.add_argument("--system", required=True, help="name in the results table")
    r.add_argument("--out", required=True, help="e.g. reports/bench/word-syllable-stage1")
    r.add_argument("--limit", type=int, default=None)
    r = bs.add_parser("score")
    r.add_argument("--hyps", required=True)
    r.add_argument("--system", required=True)
    r = bs.add_parser("table")
    r.add_argument("summaries", nargs="+")
    for r in bs.choices.values():
        r.add_argument("--bench", default="data/external/samdei-type-bench/test.jsonl")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("export", help="export a word-syllable checkpoint to (int8) ONNX")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--out", default="models/neural")
    s.add_argument("--no-quantize", action="store_true")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("gate", help="release a model only if it is not worse than the last release")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--summary", required=True, help="summary.json written by `bench run`")
    s.add_argument("--version", required=True)
    s.add_argument("--models-dir", default="models")
    s.add_argument("--tolerance", type=float, default=0.002)
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_gate)

    s = sub.add_parser("serve", help="run the web API")
    s.add_argument("--checkpoint", default="models/release/model.pt")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
