"""Deterministic first-pass highlight finder for Shorts.

It does not pretend to understand the video. It turns measurable signals
(speech density, reaction words, loudness peaks, nearby scene changes, events
from a video-understanding model) into ranked, explained candidates whose
boundaries sit on sentence pauses. An LLM agent then reviews and rewrites the
list, and a human approves it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .edl import Word, pauses

REACTION_WORDS = {
    # en
    "wow", "what", "no", "yes", "omg", "insane", "finally", "help", "run", "look",
    # tr
    "vay", "yok", "evet", "hayır", "inanılmaz", "sonunda", "koş", "bak", "aman", "eyvah",
    "nasıl", "neden", "olamaz",
}


@dataclass
class Candidate:
    start: float
    end: float
    score: float
    reasons: list[str] = field(default_factory=list)
    text: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


def sentences(words: list[Word], min_pause: float = 0.8) -> list[tuple[float, float, list[Word]]]:
    """Split the transcript into units separated by sentence-level pauses."""
    if not words:
        return []
    gaps = {round(a, 3) for a, _ in pauses(words, min_pause)}
    out, cur = [], [words[0]]
    for w in words[1:]:
        if round(cur[-1].end, 3) in gaps or cur[-1].text.rstrip().endswith((".", "?", "!")):
            out.append((cur[0].start, cur[-1].end, cur))
            cur = []
        cur.append(w)
    out.append((cur[0].start, cur[-1].end, cur))
    return out


def find(words: list[Word], duration: float, target: float = 30.0, max_len: float = 60.0,
         min_len: float = 12.0, events: list[tuple[float, str, float]] | None = None,
         loud_peaks: list[float] | None = None, scene_changes: list[float] | None = None,
         top: int = 4) -> list[Candidate]:
    """Rank non-overlapping windows built from whole sentences.

    ``events``: (time, label, weight 0..1) from a video/game-event model.
    """
    sents = sentences(words)
    events, loud_peaks, scene_changes = events or [], loud_peaks or [], scene_changes or []
    cands: list[Candidate] = []
    for i in range(len(sents)):
        j, start = i, sents[i][0]
        while j < len(sents) and sents[j][1] - start < target:
            j += 1
        j = min(j, len(sents) - 1)
        end = sents[j][1]
        if end - start > max_len:
            # trim from the end, sentence by sentence
            while j > i and sents[j][1] - start > max_len:
                j -= 1
            end = sents[j][1]
        if end - start < min_len:
            continue
        ws = [w for s in sents[i:j + 1] for w in s[2]]
        text = " ".join(w.text for w in ws)
        reasons, score = [], 0.0
        reacts = sum(1 for w in ws if w.text.strip(".,!?…").casefold() in REACTION_WORDS)
        if reacts:
            score += min(3.0, reacts * 0.6)
            reasons.append(f"{reacts} reaction word(s)")
        if text.count("!") + text.count("?"):
            score += min(1.5, 0.3 * (text.count("!") + text.count("?")))
            reasons.append("exclamations/questions")
        density = len(ws) / max(1.0, end - start)
        score += min(1.5, density / 2)
        reasons.append(f"{density:.1f} words/s")
        for t, label, weight in events:
            if start <= t <= end:
                score += 3.0 * weight
                reasons.append(f"event: {label} @ {t:.0f}s")
        peaks = sum(1 for t in loud_peaks if start <= t <= end)
        if peaks:
            score += min(2.0, peaks * 0.7)
            reasons.append(f"{peaks} loudness peak(s)")
        cuts = sum(1 for t in scene_changes if start <= t <= end)
        if cuts:
            score += min(1.0, cuts * 0.25)
            reasons.append(f"{cuts} scene change(s)")
        if j == len(sents) - 1 and end >= duration - 0.5:
            reasons.append("runs to end of video")
        cands.append(Candidate(round(start, 3), round(end, 3), round(score, 3), reasons, text))

    cands.sort(key=lambda c: -c.score)
    chosen: list[Candidate] = []
    for c in cands:
        if all(c.end <= o.start or c.start >= o.end for o in chosen):
            chosen.append(c)
        if len(chosen) == top:
            break
    return sorted(chosen, key=lambda c: c.start)
