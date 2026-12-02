"""Subtitle building from word timings, with readability and sync checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .edl import EDL, Word


@dataclass
class Cue:
    start: float
    end: float
    text: str

    @property
    def cps(self) -> float:
        d = self.end - self.start
        return len(self.text.replace("\n", "")) / d if d > 0 else float("inf")


def build_cues(words: list[Word], max_chars: int = 42, max_lines: int = 2,
               max_dur: float = 6.0, gap_break: float = 0.8) -> list[Cue]:
    """Group words into cues; break on long pauses, length or duration."""
    cues: list[Cue] = []
    cur: list[Word] = []

    def flush():
        if cur:
            cues.append(Cue(cur[0].start, cur[-1].end, wrap(" ".join(w.text for w in cur),
                                                           max_chars)))
            cur.clear()

    for w in words:
        if cur:
            text_len = len(" ".join(x.text for x in cur)) + 1 + len(w.text)
            if (w.start - cur[-1].end >= gap_break or text_len > max_chars * max_lines
                    or w.end - cur[0].start > max_dur):
                flush()
        cur.append(w)
        if w.text.rstrip().endswith((".", "?", "!", "…")):
            flush()
    flush()
    return cues


def wrap(text: str, max_chars: int = 42) -> str:
    if len(text) <= max_chars:
        return text
    words, lines, line = text.split(), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > max_chars:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    lines.append(line)
    if len(lines) > 2:   # rebalance into two lines
        mid = len(words) // 2
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]
    return "\n".join(lines)


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(cues: list[Cue]) -> str:
    return "\n".join(f"{i}\n{_ts(c.start)} --> {_ts(c.end)}\n{c.text}\n"
                     for i, c in enumerate(cues, 1))


def write_srt(cues: list[Cue], path: str | Path) -> Path:
    p = Path(path)
    p.write_text(to_srt(cues), encoding="utf-8")
    return p


def parse_srt(text: str) -> list[Cue]:
    cues = []
    for block in text.strip().split("\n\n"):
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        a, b = lines[1].split(" --> ")
        cues.append(Cue(_parse_ts(a), _parse_ts(b), "\n".join(lines[2:])))
    return cues


def _parse_ts(s: str) -> float:
    hms, ms = s.strip().split(",")
    h, m, sec = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000


def remap_to_edl(words: list[Word], edl: EDL) -> list[Word]:
    """Shift word timings from source time to edited-output time; drop cut words."""
    out, offset_base = [], 0.0
    for seg in edl.keep:
        for w in words:
            if w.start >= seg.start and w.end <= seg.end:
                out.append(Word(round(w.start - seg.start + offset_base, 3),
                                round(w.end - seg.start + offset_base, 3), w.text))
        offset_base += seg.duration
    return out


def check(cues: list[Cue], max_cps: float = 17.0, max_line: int = 42,
          media_duration: float | None = None) -> dict:
    """Readability and sync sanity: overlaps, reading speed, line length, bounds."""
    issues = []
    for i, c in enumerate(cues):
        if c.end <= c.start:
            issues.append(f"cue {i + 1}: non-positive duration")
        if i and c.start < cues[i - 1].end - 0.001:
            issues.append(f"cue {i + 1}: overlaps previous cue")
        if c.cps > max_cps:
            issues.append(f"cue {i + 1}: {c.cps:.1f} chars/s > {max_cps}")
        if any(len(line) > max_line for line in c.text.splitlines()):
            issues.append(f"cue {i + 1}: line longer than {max_line}")
        if media_duration is not None and c.end > media_duration + 0.05:
            issues.append(f"cue {i + 1}: ends after media ({c.end:.2f}s > {media_duration:.2f}s)")
    return {"cues": len(cues), "issues": issues,
            "subtitle_max_cps": max((c.cps for c in cues), default=0.0),
            "subtitle_max_line_chars": max((len(l) for c in cues for l in c.text.splitlines()),
                                           default=0)}
