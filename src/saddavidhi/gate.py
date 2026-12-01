"""Release gate: a model is released only if its benchmark score is not worse than the last release.

`saddavidhi gate` copies the checkpoint (and ONNX files, if exported next to it) to
`models/release/`, writes a MANIFEST.json with SHA-256 digests and the scores, and archives the
release under `models/archive/<version>/` so any version can be restored.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

SMOKE = [  # must-convert sentences; extend with every bug you fix
    ("khnhom tov phsar", "ខ្ញុំទៅផ្សារ"),
    ("sok sabay te bong", "សុខសប្បាយទេបង"),
    ("orkun chran", "អរគុណច្រើន"),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(checkpoint: str, summary_path: str, models_dir: str, version: str, tolerance: float = 0.002,
         force: bool = False, smoke: list[tuple[str, str]] | None = None) -> dict:
    from .convert import Converter
    from .khmer.normalize import canon

    models = Path(models_dir)
    release, archive = models / "release", models / "archive" / version
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    manifest_path = release / "MANIFEST.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    problems = []
    if previous:
        old, new = previous["scores"]["all_2155"], summary["all_2155"]
        if new["cer"] > old["cer"] + tolerance:
            problems.append(f"CER rose from {old['cer']} to {new['cer']}")
        if summary["english_kept"]["kept"] < previous["scores"]["english_kept"]["kept"] - 0.02:
            problems.append("English-kept rate dropped by more than 2 points")
    converter = Converter.from_checkpoint(checkpoint)
    for typed, expected in smoke if smoke is not None else SMOKE:
        got = converter.convert(typed).text
        if canon(got) != canon(expected):
            problems.append(f"smoke: {typed!r} -> {got!r}, expected {expected!r}")
    passed = not problems or force
    report = {"version": version, "passed": passed, "forced": force and bool(problems), "problems": problems,
              "previous": previous["version"] if previous else None}
    if not passed:
        return report
    release.mkdir(parents=True, exist_ok=True)
    for old_file in release.iterdir():
        if old_file.is_file():
            old_file.unlink()
    shutil.copy2(checkpoint, release / "model.pt")
    for extra in ("encoder.onnx", "decoder.onnx", "encoder.int8.onnx", "decoder.int8.onnx", "vocab.json",
                  "model_config.json"):
        src = Path(checkpoint).parent / extra
        if src.exists():
            shutil.copy2(src, release / extra)
    files = {p.name: _sha256(p) for p in sorted(release.iterdir()) if p.is_file()}
    manifest = {"version": version, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "files": files,
                "scores": {k: summary[k] for k in ("all_2155", "card_2094", "english_kept", "latin_left")},
                "system": summary["system"], "gate": report}
    (release / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if archive.exists():
        shutil.rmtree(archive)
    shutil.copytree(release, archive)
    return report
