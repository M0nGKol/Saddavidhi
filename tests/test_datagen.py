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


def test_llm_answers_are_validated(res):
    words = ["ខ្ញុំ", "ទៅ", "ផ្សារ"]
    answers = iter(['{"words": ["knhom", "tov", "psar"]}', '{"words": ["knhom", "tov"]}',
                    '{"words": ["I", "go", "market"]}', "not json"])
    out = list(romanize_sentences(iter([words] * 4), lambda prompt: next(answers), res))
    assert [status for _, status in out] == ["ok", "wrong_count", "implausible", "bad_json"]
    assert out[0][0]["w"][0] == ["knhom", "ខ្ញុំ", CONVERT]
