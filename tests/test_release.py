"""The path a model takes to production: benchmark summary -> gate -> manifest -> web API."""

import json

import pytest
import torch

from saddavidhi.config import ModelConfig
from saddavidhi.gate import gate
from saddavidhi.neural.checkpoint import build_model, save_checkpoint
from saddavidhi.neural.data import collate_words, featurize_words
from saddavidhi.neural.vocab import SyllableVocab
from saddavidhi.tokens import CONVERT, KEEP

RECORD = [["knhom", "ខ្ញុំ", CONVERT], ["tov", "ទៅ", CONVERT], ["phsar", "ផ្សារ", CONVERT], ["ABA", "", KEEP]]
SMOKE = [("knhom tov phsar ABA", "ខ្ញុំទៅផ្សារ ABA")]
SCORES = {"system": "tiny", "all_2155": {"cer": 0.05, "exact": 0.3, "n": 2155},
          "card_2094": {"cer": 0.05, "exact": 0.3, "n": 2094},
          "english_kept": {"words": 645, "kept": 0.95}, "latin_left": 10}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    vocab = SyllableVocab.build([w[1] for w in RECORD if w[1]] * 5, min_count=1)
    cfg = ModelConfig(d_model=32, heads=2, ffn=64, char_layers=1, word_layers=1, dec_layers=1, dropout=0.0)
    model = build_model(cfg, vocab)
    batch = collate_words([featurize_words(RECORD, cfg, vocab)])
    optim = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(250):
        loss, _ = model.loss(batch, smoothing=0.0)
        optim.zero_grad()
        loss.backward()
        optim.step()
    path = tmp_path_factory.mktemp("run") / "best.pt"
    save_checkpoint(path, model, cfg, vocab)
    return path


def test_gate_releases_then_blocks_a_worse_model(checkpoint, tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(SCORES))
    models = tmp_path / "models"
    first = gate(str(checkpoint), str(summary), str(models), "v1", smoke=SMOKE)
    assert first["passed"] and (models / "release" / "MANIFEST.json").exists() and (models / "archive" / "v1").is_dir()
    summary.write_text(json.dumps({**SCORES, "all_2155": {"cer": 0.09, "exact": 0.2, "n": 2155}}))
    worse = gate(str(checkpoint), str(summary), str(models), "v2", smoke=SMOKE)
    assert not worse["passed"] and "CER rose" in worse["problems"][0]
    assert json.loads((models / "release" / "MANIFEST.json").read_text())["version"] == "v1"
    failing = gate(str(checkpoint), str(tmp_path / "summary.json"), str(tmp_path / "m2"), "v1", smoke=[("tov", "មក")])
    assert not failing["passed"] and failing["problems"][0].startswith("smoke")


def test_server_serves_only_gated_models(checkpoint, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from saddavidhi import server

    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(SCORES))
    gate(str(checkpoint), str(summary), str(tmp_path / "models"), "v1", smoke=SMOKE)
    monkeypatch.setenv("SADDAVIDHI_MODEL_DIR", str(tmp_path / "models" / "release"))
    monkeypatch.delenv("SADDAVIDHI_CHECKPOINT", raising=False)
    with TestClient(server.app) as client:
        assert client.get("/health").json()["model_version"] == "v1"
        body = client.post("/api/convert", json={"text": "knhom tov phsar ABA 😅"}).json()
        assert body["khmer"] == "ខ្ញុំទៅផ្សារ ABA 😅"
        assert [w["action"] for w in body["words"]] == ["convert", "convert", "convert", "keep", "pass"]
        assert client.post("/api/convert", json={"text": ""}).status_code == 422
    (tmp_path / "models" / "release" / "model.pt").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="does not match"), TestClient(server.app):
        pass
