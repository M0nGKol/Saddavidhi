"""Read real Khmer sentences from text or parquet files, and download FineWeb-2 (ODC-By)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from ..khmer.normalize import normalize_khmer

_SENTENCE_END = re.compile(r"(?<=[។៕?!])\s*|\n+")
_KHMER = re.compile(r"[ក-៓]")


def split_sentences(text: str, min_chars: int = 6, max_chars: int = 300, min_khmer: float = 0.6) -> Iterator[str]:
    """Normalized sentences that are mostly Khmer and of a usable length."""
    for raw in _SENTENCE_END.split(text):
        sent = normalize_khmer(raw)
        if min_chars <= len(sent) <= max_chars and len(_KHMER.findall(sent)) >= min_khmer * len(sent):
            yield sent


def iter_sentences(paths: list[str | Path], text_column: str = "text") -> Iterator[str]:
    """Sentences from .txt files (free text) and .parquet files (one document per row)."""
    for path in map(Path, paths):
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=[text_column]):
                for doc in batch.column(0).to_pylist():
                    yield from split_sentences(doc or "")
        else:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    yield from split_sentences(line)


def download_fineweb2(out: str | Path, docs: int = 50_000, split: str = "train") -> int:
    """Stream Khmer FineWeb-2 documents into a text file (one document per line). Returns the count."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-2", name="khm_Khmr", split=split, streaming=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for row in ds:
            f.write(row["text"].replace("\n", " ") + "\n")
            n += 1
            if n >= docs:
                break
    return n
