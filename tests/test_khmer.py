from saddavidhi.khmer.normalize import canon, drop_commas, normalize_khmer
from saddavidhi.khmer.syllables import factor_word, split_clusters

WORDS = ["ខ្ញុំ", "ចង់", "ស្ត្រី", "ធម៌", "ប៉ុន្តែ", "ឲ្យ", "សាកលវិទ្យាល័យ", "ញ៉ាំ", "ស៊ី", "កម្ពុជា", "អរគុណ", "ៗ"]


def test_factoring_round_trips():
    for word in WORDS:
        assert "".join(s.text() for s in factor_word(word)) == word


def test_one_step_per_cluster():
    assert len(factor_word("ខ្ញុំ")) == 1
    assert [len(c) for c in split_clusters("ចង់")] == [1, 2]
    assert factor_word("ស្ត្រី")[0].sub == "្ត្រ"


def test_non_khmer_falls_back_to_raw_steps():
    steps = factor_word("កa1")
    assert [s.text() for s in steps] == ["ក", "a", "1"]


def test_canon_rules_match_the_benchmark():
    assert canon("ខ្ញុំ ទៅ  ផ្សារ") == canon("ខ្ញុំទៅផ្សារ")
    assert canon("ក្ដៅ") == canon("ក្តៅ")
    assert canon("ឲ្យ") == canon("ឱ្យ")
    assert canon("៣ ដុល្លារ") == canon("3ដុល្លារ")
    assert canon("ចាស។") != canon("ចាស")


def test_drop_commas_keeps_digit_commas():
    assert drop_commas("បាទ, ទៅ 5,000") == "បាទ ទៅ 5,000"
    assert normalize_khmer("  ក​ខ ") == "កខ"
