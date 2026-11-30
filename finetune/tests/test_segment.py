"""finetune/vieneu_lora/segment.py — cutting word timestamps into 3–15 s clips (no torch)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vieneu_lora.segment import PAD, Word, segment_words   # noqa: E402


def words_from(spec, word_len=0.4, gap=0.05, t0=0.0):
    """spec: list of tokens; a float token inserts that much extra silence."""
    out, t = [], t0
    for tok in spec:
        if isinstance(tok, float):
            t += tok; continue
        out.append(Word(t, t + word_len, tok)); t += word_len + gap
    return out


def sentence(n, end="."):
    return [f"w{i}" for i in range(n - 1)] + [f"w{n - 1}{end}"]


def test_cuts_at_sentence_end():
    ws = words_from(sentence(10) + sentence(10))   # each sentence ~4.5 s
    segs = segment_words(ws)
    assert [s.text.endswith(".") for s in segs] == [True, True]
    assert all(3 <= s.duration <= 15 for s in segs)


def test_short_sentences_merge_into_one_clip():
    ws = words_from(sentence(3) + sentence(3) + sentence(3) + sentence(3))   # ~1.3 s each
    segs = segment_words(ws)
    assert all(3 <= s.duration <= 15 for s in segs)
    assert sum(s.text.count(".") for s in segs) == 4      # nothing dropped


def test_long_run_without_punctuation_never_exceeds_max():
    ws = words_from([f"w{i}" for i in range(120)])        # ~54 s, no punctuation, no pauses
    segs = segment_words(ws)
    assert segs and all(3 <= s.duration <= 15 for s in segs)


def test_hard_cut_uses_largest_pause():
    toks = [f"a{i}" for i in range(20)] + [0.25] + [f"b{i}" for i in range(15)]
    segs = segment_words(words_from(toks), soft_sec=100)   # disable the soft cut
    assert segs[0].text.split()[-1] == "a19"


def test_comma_cut_after_soft_sec():
    toks = [f"w{i}" for i in range(19)] + ["w19,"] + [f"x{i}" for i in range(10)] + ["x10."]
    segs = segment_words(words_from(toks))
    assert segs[0].text.endswith("w19,")


def test_long_pause_splits_and_isolated_short_bit_is_dropped():
    toks = sentence(10) + [3.0] + ["oops"] + [3.0] + sentence(10)
    segs = segment_words(words_from(toks))
    assert all("oops" not in s.text for s in segs)
    assert len(segs) == 2


def test_padding_never_crosses_into_neighbour_words():
    ws = words_from(sentence(10) + sentence(10), gap=0.1)
    segs = segment_words(ws, total=ws[-1].end + 1)
    for s in segs:
        inside = [w for w in ws if w.start >= s.start and w.end <= s.end]
        partial = [w for w in ws if w.start < s.end and w.end > s.start and w not in inside]
        assert not partial
    assert segs[0].start == 0.0                       # clamped at file start
    assert abs(segs[-1].end - (ws[-1].end + PAD)) < 1e-6


def test_low_confidence_unchecked():
    ws = words_from(sentence(10))
    for w in ws:
        w.prob = 0.3
    assert segment_words(ws)[0].keep is False
    assert segment_words(words_from(sentence(10)))[0].keep is True


def test_empty():
    assert segment_words([]) == []
