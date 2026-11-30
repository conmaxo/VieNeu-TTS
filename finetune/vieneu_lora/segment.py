"""Cut a long recording into 3–15 s training clips from its word timestamps (pure, no I/O).

The Gradio app (``finetune/gradio_app.py``) feeds the words faster-whisper returns for one
file; each returned :class:`Segment` becomes one ``raw_audio/*.wav`` + one metadata line.
"""
from __future__ import annotations

from dataclasses import dataclass

SENT_END = (".", "?", "!", "…")
SOFT_END = (",", ";", ":")
PAD = 0.15          # silence kept around a clip, each side (never past the middle of a gap)
PAUSE = 0.3         # gap that counts as a natural break for clips past `soft_sec`
MAX_GAP = 1.0       # never keep a pause this long inside one clip


@dataclass
class Word:
    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    prob: float
    keep: bool

    @property
    def duration(self) -> float:
        return self.end - self.start


def segment_words(words: list[Word], min_sec: float = 3.0, max_sec: float = 15.0,
                  min_prob: float = 0.6, soft_sec: float = 8.0,
                  total: float | None = None) -> list[Segment]:
    """Group word timestamps of ONE file into training clips.

    Cuts after a sentence end once a clip is ``min_sec`` long, after a comma or a pause once it
    is ``soft_sec`` long, and at the largest pause inside it before it would pass ``max_sec``.
    Clips still shorter than ``min_sec`` are merged into a neighbour or dropped. A clip whose
    mean word probability is below ``min_prob`` comes back with ``keep=False`` for review.
    ``total`` (file length in seconds) clamps the padding of the last clip.
    """
    words = [w for w in words if w.text.strip() and w.end > w.start]
    if not words:
        return []
    limit = max_sec - 2 * PAD          # padding must not push a clip past max_sec

    def gap(i: int) -> float:          # silence after word i
        return words[i + 1].start - words[i].end if i + 1 < len(words) else float("inf")

    def span(g: list[int]) -> float:
        return words[g[-1]].end - words[g[0]].start

    groups: list[list[int]] = []
    cur: list[int] = []
    for i, w in enumerate(words):
        if cur and w.end - words[cur[0]].start > limit:
            # Hard cut at the largest pause inside the current clip.
            j = max(range(len(cur) - 1), key=lambda k: gap(cur[k]), default=None)
            if j is None:
                groups.append(cur); cur = []
            else:
                groups.append(cur[:j + 1]); cur = cur[j + 1:]
            if cur and w.end - words[cur[0]].start > limit:
                groups.append(cur); cur = []
        cur.append(i)
        dur, t = span(cur), w.text.strip()
        if (dur >= min_sec and (t.endswith(SENT_END) or gap(i) >= MAX_GAP)) \
                or (dur >= soft_sec and (t.endswith(SOFT_END) or gap(i) >= PAUSE)) \
                or gap(i) >= MAX_GAP:
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)

    # Merge clips shorter than min_sec into a neighbour (previous first) or drop them.
    out: list[list[int]] = []
    for g in groups:
        if span(g) >= min_sec:
            if out and span(out[-1]) < min_sec and _joinable(out[-1], g, words, limit):
                g = out.pop() + g
            out.append(g)
        elif out and _joinable(out[-1], g, words, limit):
            out[-1] = out[-1] + g
        else:
            out.append(g)
    out = [g for g in out if span(g) >= min_sec]

    segs = []
    for g in out:
        first, last = g[0], g[-1]
        before = words[first].start - words[first - 1].end if first > 0 else words[first].start
        after = gap(last) if last + 1 < len(words) else (
            (total - words[last].end) * 2 if total is not None else 2 * PAD)
        start = words[first].start - min(PAD, before / 2)
        end = words[last].end + min(PAD, after / 2)
        prob = sum(words[k].prob for k in g) / len(g)
        text = " ".join(words[k].text.strip() for k in g)
        segs.append(Segment(round(float(start), 3), round(float(end), 3), text, round(float(prob), 3),
                            bool(prob >= min_prob)))
    return segs


def _joinable(a: list[int], b: list[int], words: list[Word], limit: float) -> bool:
    return (words[b[-1]].end - words[a[0]].start <= limit
            and words[b[0]].start - words[a[-1]].end < MAX_GAP)
