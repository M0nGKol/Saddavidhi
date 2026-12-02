import torch

from saddavidhi.config import ModelConfig, load_config
from saddavidhi.convert import Converter
from saddavidhi.neural.checkpoint import build_model, count_parameters, load_checkpoint, save_checkpoint
from saddavidhi.neural.data import collate_chars, collate_words, featurize_chars, featurize_words, split_words
from saddavidhi.neural.vocab import SyllableVocab
from saddavidhi.neural.word_syllable import CHAR_EDGES, STEP_EDGES, length_groups
from saddavidhi.tokens import CONVERT, KEEP, PASS

RECORD = [["knhom", "ខ្ញុំ", CONVERT], ["jg", "ចង់", CONVERT], ["tov", "ទៅ", CONVERT], ["ABA", "", KEEP],
          ["5,000$", "", PASS], ["or", "អរគុណ", CONVERT], ["kun", "", CONVERT], ["?", "", PASS]]
VOCAB = SyllableVocab.build([w[1] for w in RECORD if w[1]] * 5, min_count=1)
TINY = dict(d_model=32, heads=2, ffn=64, char_layers=1, word_layers=1, dec_layers=1, enc_layers=1, dropout=0.0)


def test_vocab_round_trip_and_raw_fallback():
    for _, km, _ in RECORD:
        assert VOCAB.decode(VOCAB.encode(km)) == km
    assert VOCAB.decode(VOCAB.encode("ស្ត្រី")) == "ស្ត្រី"          # slots unseen: written as raw characters
    assert len(VOCAB.encode("ខ្ញុំ")) == 1 and len(VOCAB.encode("ខ្ញុំ", factored=False)) == 5


def test_full_size_models_are_about_seven_million_parameters():
    big = SyllableVocab(sub=[""] * 60, vowel=[""] * 25, mark=[""] * 25)
    for kind in ("word_syllable", "baseline"):
        n = count_parameters(build_model(ModelConfig(kind=kind), big))
        assert 6.0e6 < n < 8.0e6, (kind, n)


def test_word_syllable_overfits_one_batch_and_decodes_it(tmp_path):
    torch.manual_seed(0)
    cfg = ModelConfig(kind="word_syllable", **TINY)
    model = build_model(cfg, VOCAB)
    batch = collate_words([featurize_words(RECORD, cfg, VOCAB)])
    assert batch["chars"].shape[0] == 6 and batch["convert"].tolist() == [0, 1, 2, 4, 5]
    optim = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(250):
        loss, _ = model.loss(batch, smoothing=0.0)
        optim.zero_grad()
        loss.backward()
        optim.step()
    assert loss.item() < 0.1
    save_checkpoint(tmp_path / "m.pt", model, cfg, VOCAB, step=1)
    model2, cfg2, vocab2, state = load_checkpoint(tmp_path / "m.pt")
    assert state["step"] == 1 and cfg2 == cfg
    for beam in (1, 3):
        result = Converter(model2, cfg2, vocab2, beam=beam).convert("knhom jg tov ABA 5,000$ or kun?")
        assert result.text == "ខ្ញុំចង់ទៅ ABA 5,000$ អរគុណ?"
    assert [w.action for w in result.words] == ["convert"] * 3 + ["keep", "pass", "convert", "convert", "pass"]


def test_grouped_training_loss_equals_one_padded_grid():
    torch.manual_seed(0)
    cfg = ModelConfig(kind="word_syllable", **TINY)
    model = build_model(cfg, VOCAB)
    extra = [["sabbaythe", "សប្បាយទេ", CONVERT], ["chhnam", "ឆ្នាំ", CONVERT], ["Facebook", "", KEEP]]
    batch = collate_words([featurize_words(RECORD, cfg, VOCAB), featurize_words(extra, cfg, VOCAB)])
    assert len(length_groups((batch["chars"] != 0).sum(1), CHAR_EDGES)) > 1
    assert len(length_groups((batch["steps"][..., 0] != 0).sum(1) - 1, STEP_EDGES)) > 1
    results = []
    for grouped in (True, False):
        model.zero_grad()
        loss, _ = model.loss(batch, grouped=grouped)
        loss.backward()
        results.append((loss.detach(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])))
    assert torch.allclose(results[0][0], results[1][0], atol=1e-5)
    assert torch.allclose(results[0][1], results[1][1], atol=1e-5)


def test_ablation_without_keep_head_emits_keep_symbol():
    torch.manual_seed(0)
    cfg = ModelConfig(kind="word_syllable", keep_head=False, word_context=False, factored=False, **TINY)
    model = build_model(cfg, VOCAB)
    batch = collate_words([featurize_words(RECORD, cfg, VOCAB)])
    assert batch["convert"].numel() == 6                       # every word goes through the decoder
    optim = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss, _ = model.loss(batch, smoothing=0.0)
        optim.zero_grad()
        loss.backward()
        optim.step()
    result = Converter(model.eval(), cfg, VOCAB, beam=1).convert("knhom jg tov ABA")
    assert result.text == "ខ្ញុំចង់ទៅ ABA"


def test_baseline_overfits_one_batch():
    torch.manual_seed(0)
    cfg = ModelConfig(kind="baseline", **TINY)
    model = build_model(cfg, None)
    batch = collate_chars([featurize_chars(RECORD, cfg)])
    optim = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss, _ = model.loss(batch, smoothing=0.0)
        optim.zero_grad()
        loss.backward()
        optim.step()
    out = Converter(model.eval(), cfg, None, beam=2).convert("knhom jg tov ABA 5,000$ or kun?").text
    assert out == "ខ្ញុំចង់ទៅ ABA 5,000$ អរគុណ?"


def test_split_words_never_starts_with_an_empty_half():
    chunks = list(split_words(RECORD, 5))
    assert all(not (c[0][2] == CONVERT and not c[0][1]) for c in chunks)
    assert sum(map(len, chunks)) == len(RECORD)


def test_config_overrides():
    cfg = load_config(["configs/model/baseline_mini.yaml"], ["train.lr=0.001", "model.dropout=0.2"])
    assert cfg.model.kind == "baseline" and cfg.train.lr == 0.001 and cfg.model.dropout == 0.2
