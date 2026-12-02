"""Edit decision lists.

An LLM (or a person) decides *what* to keep; this module validates the
decision and turns it into something a deterministic engine can execute.
Cut points are snapped to pauses between sentences so words and thoughts are
not chopped in half.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    reason: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class EDL:
    source: str
    duration: float
    keep: list[Segment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def output_duration(self) -> float:
        return sum(s.duration for s in self.keep)

    def validate(self, tolerance: float = 0.01) -> list[str]:
        problems = []
        prev_end = -1.0
        for i, s in enumerate(self.keep):
            if s.end <= s.start:
                problems.append(f"segment {i}: end {s.end} <= start {s.start}")
            if s.start < -tolerance or s.end > self.duration + tolerance:
                problems.append(f"segment {i}: outside 0..{self.duration}")
            if s.start < prev_end - tolerance:
                problems.append(f"segment {i}: overlaps or is out of order")
            prev_end = s.end
        return problems

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "EDL":
        d = json.loads(text)
        return cls(d["source"], d["duration"], [Segment(**s) for s in d["keep"]],
                   d.get("notes", []))

    @classmethod
    def load(cls, path: str | Path) -> "EDL":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def from_silences(source: str, duration: float, silences: list[tuple[float, float]],
                  min_silence: float = 4.0, keep_pad: float = 2.0) -> EDL:
    """Cut silences longer than ``min_silence``, leaving ``keep_pad`` seconds on each side.

    Silences shorter than the threshold are left alone so natural pauses stay.
    """
    if keep_pad * 2 >= min_silence:
        raise ValueError("keep_pad * 2 must be smaller than min_silence")
    cuts = [(s + keep_pad, e - keep_pad) for s, e in silences
            if e - s >= min_silence]
    keep, cursor = [], 0.0
    for cs, ce in cuts:
        if cs > cursor:
            keep.append(Segment(round(cursor, 3), round(cs, 3), "content"))
        cursor = max(cursor, ce)
    if cursor < duration:
        keep.append(Segment(round(cursor, 3), round(duration, 3), "content"))
    removed = duration - sum(s.duration for s in keep)
    return EDL(source, duration, keep,
               [f"removed {len(cuts)} silence(s) >= {min_silence}s, {removed:.1f}s total"])


def pauses(words: list[Word], min_pause: float = 0.8) -> list[tuple[float, float]]:
    """Gaps between consecutive words that are long enough to be sentence breaks."""
    out = []
    for a, b in zip(words, words[1:]):
        if b.start - a.end >= min_pause:
            out.append((a.end, b.start))
    return out


def snap_to_pause(t: float, words: list[Word], min_pause: float = 0.8,
                  max_shift: float = 6.0) -> float:
    """Move a cut time to the middle of the nearest sentence-level pause.

    If ``t`` already falls outside speech it is returned unchanged. If no
    pause is within ``max_shift`` seconds the nearest word boundary is used,
    so at least no word is split.
    """
    inside = next((w for w in words if w.start < t < w.end), None)
    gaps = pauses(words, min_pause)
    in_gap = any(gs <= t <= ge for gs, ge in gaps)
    speaking = inside is not None or any(
        a.end <= t <= b.start and b.start - a.end < min_pause for a, b in zip(words, words[1:]))
    if in_gap or not speaking:
        return t
    best = min(gaps, key=lambda g: abs((g[0] + g[1]) / 2 - t), default=None)
    if best and abs((best[0] + best[1]) / 2 - t) <= max_shift:
        return round((best[0] + best[1]) / 2, 3)
    if inside:
        return inside.end if t - inside.start > inside.end - t else inside.start
    return t


def snap_edl(edl: EDL, words: list[Word], min_pause: float = 0.8,
             max_shift: float = 6.0) -> EDL:
    """Snap every segment boundary to sentence pauses; merge segments that now touch."""
    snapped: list[Segment] = []
    for s in edl.keep:
        start = 0.0 if s.start <= 0 else snap_to_pause(s.start, words, min_pause, max_shift)
        end = edl.duration if s.end >= edl.duration else snap_to_pause(s.end, words, min_pause, max_shift)
        if end - start <= 0.05:
            continue
        if snapped and start <= snapped[-1].end:
            snapped[-1].end = max(snapped[-1].end, end)
        else:
            snapped.append(Segment(start, end, s.reason))
    return EDL(edl.source, edl.duration, snapped, edl.notes + ["boundaries snapped to pauses"])


def boundary_report(edl: EDL, words: list[Word], context_words: int = 6) -> list[dict]:
    """Text just before/after every cut so a human (or test) can check sentences stay whole."""
    report = []
    for s in edl.keep:
        before = [w.text for w in words if s.start <= w.start < s.start + 30][:context_words]
        after = [w.text for w in words if s.end - 30 < w.end <= s.end][-context_words:]
        report.append({"start": s.start, "end": s.end,
                       "first_words": " ".join(before), "last_words": " ".join(after)})
    return report
