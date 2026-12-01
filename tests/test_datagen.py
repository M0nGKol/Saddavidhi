import json
import random
from pathlib import Path

import pytest

from saddavidhi.datagen import noise
from saddavidhi.datagen.generate import GenConfig, make_record
from saddavidhi.datagen.llm_romanize import romanize_sentences
from saddavidhi.datagen.resources import Resources
from saddavidhi.datagen.romanizer import PERSONAS, Typist
from saddavidhi.neural.data import record_strings
from saddavidhi.tokens import CONVERT, KEEP

LEXICON = Path("data/raw/google_km_lexicon.tsv")
pytestmark = pytest.mark.skipif(not LEXICON.exists(), reason="run `make resources` first")
TOKENS = ["ខ្ញុំ", "ចង់", "ទៅ", "ផ្សារ", "ជាមួយ", "បង", "ស្រី", "ថ្ងៃ", "នេះ", "។"]


@pytest.fixture(scope="module")
def res():
    return Resources.load(LEXICON, "data/resources")


def test_spellings_are_plain_letters(res):
    rng = random.Random(0)
    for name in PERSONAS:
        typist = Typist(res, PERSONAS[name], rng)
        for word in TOKENS[:-1]:
            assert typist.spell(word).isalpha()


def test_formal_typist_is_stable(res):
    pron = res.pronunciations["ផ្សារ"][0]
    spell = {Typist(res, PERSONAS["formal"], random.Random(s)).spell_pronunciation("ផ្សារ", pron) for s in range(20)}
    assert spell <= {"phsar", "psar", "phsa", "psa"}


def test_records_keep_the_khmer_intact(res):
    rng = random.Random(1)
    for _ in range(300):
        rec = make_record(TOKENS, res, GenConfig(place=0, brand=0, english=0), rng)
        assert "".join(w[1] for w in rec["w"]) == "".join(TOKENS[:-1])
        assert all(w[0] for w in rec["w"])


def test_inserted_english_is_labelled_keep(res):
    rng = random.Random(2)
    cfg = GenConfig(english=1.0, brand=1.0, place=0)
    rec = make_record(TOKENS, res, cfg, rng)
    kept = [w for w in rec["w"] if w[2] == KEEP]
    assert kept and all(w[1] == "" for w in kept)
    src, tgt = record_strings(rec["w"])
    assert all(w[0] in tgt for w in kept)


def test_reserved_abbreviations_stay_with_their_word(res):
    rng = random.Random(3)
    cfg = GenConfig(abbreviate=dict.fromkeys(PERSONAS, 1.0), typo=dict.fromkeys(PERSONAS, 0.0),
                    place=0, brand=0, english=0, glue=0, split=0)
    for _ in range(300):
        for typed, km, tag in make_record(TOKENS, res, cfg, rng)["w"]:
            if tag == CONVERT and typed.lower() in res.reserved:
                assert res.reserved[typed.lower()] == km


def test_noise_functions():
    rng = random.Random(4)
    assert noise.stretch("ot", rng).startswith("ott")
    assert len(noise.abbreviate("bong", rng)) <= 4
    assert noise.typo("ab", rng) == "ab"


def test_generate_fails_fast_on_missing_files(tmp_path):
    from saddavidhi.datagen.build import build
    with pytest.raises(FileNotFoundError, match="no_lexicon.tsv") as err:   # before any worker pool starts
        build([str(tmp_path / "no_text.txt")], str(tmp_path / "out"), str(tmp_path / "no_lexicon.tsv"),
              str(tmp_path), GenConfig(), workers=2)
    assert "no_text.txt" in str(err.value) and "brands.txt" in str(err.value)
    assert not (tmp_path / "out").exists()


def test_generate_works_from_any_directory(tmp_path, monkeypatch):
    from saddavidhi.cli import main
    config = Path("configs/data/debug.yaml").resolve()
    monkeypatch.chdir(tmp_path)
    main(["generate", "--config", str(config), "--out-dir", "out", "--max-records", "20", "--workers", "1"])
    assert list((tmp_path / "out").glob("shard-*.jsonl.gz"))


def test_generate_resumes_after_a_crash(tmp_path, monkeypatch):
    import gzip

    from saddavidhi.datagen import build as b

    def run(out):
        return b.build(["data/raw/fineweb2_km_sample.parquet"], str(out), str(LEXICON), "data/resources",
                       GenConfig(), variants=1, max_records=1500, shard_size=100, workers=1)

    def files(out):
        return {p.name: gzip.open(p, "rt").read() for p in sorted(out.glob("shard-*"))} | {
            "dev": (out / "dev.jsonl").read_text()}

    reference = run(tmp_path / "a")
    work, calls = b._work, []

    def crash_on_third_chunk(sentences):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt   # like a Colab disconnect
        return work(sentences)

    monkeypatch.setattr(b, "_work", crash_on_third_chunk)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "b")
    assert json.loads((tmp_path / "b" / "progress.json").read_text())["shards"] == 2
    monkeypatch.setattr(b, "_work", work)
    assert run(tmp_path / "b") == reference
    assert files(tmp_path / "b") == files(tmp_path / "a")
    assert not (tmp_path / "b" / "progress.json").exists()


def test_llm_answers_are_validated(res):
    words = ["ខ្ញុំ", "ទៅ", "ផ្សារ"]
    answers = iter(['{"words": ["knhom", "tov", "psar"]}', '{"words": ["knhom", "tov"]}',
                    '{"words": ["I", "go", "market"]}', "not json"])
    out = list(romanize_sentences(iter([words] * 4), lambda prompt: next(answers), res))
    assert [status for _, status in out] == ["ok", "wrong_count", "implausible", "bad_json"]
    assert out[0][0]["w"][0] == ["knhom", "ខ្ញុំ", CONVERT]
