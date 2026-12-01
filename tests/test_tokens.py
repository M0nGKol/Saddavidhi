from saddavidhi.tokens import assemble, tokenize


def kinds(text):
    return [(t.text, t.kind) for t in tokenize(text)]


def test_only_alphabetic_words_go_to_the_model():
    got = kinds("nh jg tv ABA 😅, tlai 5,000$ te? @sok https://x.co/a don't")
    assert ("nh", "word") in got and ("don't", "word") in got
    assert ("5,000$", "number") in got and ("@sok", "mention") in got
    assert ("https://x.co/a", "url") in got and ("😅", "emoji") in got and (",", "punct") in got


def test_assemble_spacing():
    pieces = [("ខ្ញុំ", "km"), ("ចង់", "km"), ("ABA", "kept"), ("bank", "kept"), (",", "punct"),
              ("5,000$", "kept"), ("ទេ", "km"), ("?", "punct")]
    assert assemble(pieces) == "ខ្ញុំចង់ ABA bank 5,000$ ទេ?"


def test_empty_pieces_are_skipped():
    assert assemble([("អរគុណ", "km"), ("", "km"), ("បង", "km")]) == "អរគុណបង"
