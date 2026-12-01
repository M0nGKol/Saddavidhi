from saddavidhi.bench import EXCLUDED, subsets, summarize
from saddavidhi.metrics import english_kept, latin_left, score


def test_score():
    s = score(["ខ្ញុំទៅ", "abc"], ["ខ្ញុំទៅ", "abd"])
    assert s["exact"] == 0.5 and s["n"] == 2 and abs(s["cer"] - 1 / 10) < 1e-4


def test_commas_are_dropped_before_scoring():
    assert score(["បាទ, ទៅ"], ["បាទ ទៅ"])["exact"] == 1.0
    assert score(["បាទ, ទៅ"], ["បាទ ទៅ"], commas=False)["exact"] == 0.0


def test_english_kept_and_latin_left():
    refs, good, bad = ["អត់មាន wifi ទេ"], ["អត់មាន wifi ទេ"], ["អត់ mean វ៉ាយហ្វាយទេ"]
    assert english_kept(good, refs)["kept"] == 1.0 and english_kept(bad, refs)["kept"] == 0.0
    assert latin_left(good, refs) == 0 and latin_left(bad, refs) == 1


def test_summary_reports_both_item_sets():
    assert len(EXCLUDED) == 61
    rows = [{"id": "sb-0001", "latin": "ot mean wifi te", "khmer": "អត់មាន wifi ទេ", "latin_variants": []},
            {"id": "sb-0056", "latin": "jas", "khmer": "ចាស", "latin_variants": []}]
    s = summarize("x", rows, ["អត់មាន wifi ទេ", "ចា"])
    assert s["all_2155"]["n"] == 2 and s["card_2094"]["n"] == 1 and s["card_2094"]["exact"] == 1.0
    assert "single_word" in subsets(rows[1]) and "keeps_english" in subsets(rows[0])
