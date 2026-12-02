"""Explainable content quality scoring.

A rubric is a weighted list of criteria. Each criterion is scored 0-10 either
by a measurable heuristic (subtitle reading speed, loudness, hook timing...)
or by a reviewer (human or LLM) who must give evidence. The report explains
every number. Scores describe craft, they do NOT predict how the YouTube
algorithm or audience will respond.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from typing import Callable

DISCLAIMER = ("Scores rate production craft against this rubric. They are not a "
              "prediction of views, retention or YouTube algorithm performance.")


@dataclass(frozen=True)
class Criterion:
    name: str
    weight: float
    description: str
    heuristic: str | None = None      # name in HEURISTICS, else reviewer-scored


@dataclass(frozen=True)
class Rubric:
    name: str
    criteria: tuple[Criterion, ...]

    @classmethod
    def from_toml(cls, path) -> "Rubric":
        with open(path, "rb") as fh:
            d = tomllib.load(fh)
        return cls(d["name"], tuple(Criterion(**c) for c in d["criterion"]))

    def reweighted(self, weights: dict[str, float]) -> "Rubric":
        return Rubric(self.name, tuple(
            Criterion(c.name, weights.get(c.name, c.weight), c.description, c.heuristic)
            for c in self.criteria))


@dataclass
class CriterionScore:
    name: str
    score: float | None
    weight: float
    explanation: str
    source: str            # "heuristic" | "reviewer" | "missing"


@dataclass
class QualityReport:
    rubric: str
    items: list[CriterionScore]
    total: float | None
    disclaimer: str = DISCLAIMER
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"rubric": self.rubric, "total": self.total, "disclaimer": self.disclaimer,
                "suggestions": self.suggestions,
                "criteria": [i.__dict__ for i in self.items]}


# ------------------------------------------------------------ heuristics
# Each takes the measured signals dict and returns (score 0-10, explanation) or None.
Heuristic = Callable[[dict], "tuple[float, str] | None"]


def _clamp(x: float) -> float:
    return max(0.0, min(10.0, x))


def h_hook_timing(s: dict):
    t = s.get("first_speech_or_event_s")
    if t is None:
        return None
    score = _clamp(10 - max(0.0, t - 1.0) * 3)
    return score, f"first speech/event at {t:.1f}s (best within 1s; -3 per extra second)"


def h_subtitle_readability(s: dict):
    cps = s.get("subtitle_max_cps")
    if cps is None:
        return None
    line = s.get("subtitle_max_line_chars", 0)
    score = _clamp(10 - max(0.0, cps - 17) * 1.0 - max(0, line - 42) * 0.3)
    return score, f"peak {cps:.1f} chars/s (comfortable <= 17), longest line {line} chars (<= 42)"


def h_loudness(s: dict):
    lufs = s.get("integrated_lufs")
    if lufs is None:
        return None
    target = s.get("target_lufs", -14.0)
    peak = s.get("true_peak_db")
    score = _clamp(10 - abs(lufs - target) * 1.5)
    why = f"integrated {lufs:.1f} LUFS vs target {target:.0f}"
    if peak is not None and peak > -1.0:
        score = _clamp(score - 3)
        why += f"; true peak {peak:.1f} dBTP above -1 (clipping risk)"
    return score, why


def h_vertical_composition(s: dict):
    w, h = s.get("width"), s.get("height")
    if not w or not h:
        return None
    ratio = w / h
    score = _clamp(10 - abs(ratio - 9 / 16) * 40)
    return score, f"{w}x{h} (ratio {ratio:.3f}, 9:16 = 0.5625)"


def h_pacing(s: dict):
    r = s.get("silence_ratio")
    if r is None:
        return None
    score = _clamp(10 - max(0.0, r - 0.05) * 40)
    return score, f"{r:.0%} of runtime is silence/dead air (<= 5% ideal)"


def h_ending(s: dict):
    cut = s.get("ends_mid_sentence")
    if cut is None:
        return None
    return (3.0, "clip ends mid-sentence") if cut else (9.0, "clip ends on a sentence boundary")


def h_context_clarity(s: dict):
    cut = s.get("starts_mid_sentence")
    if cut is None:
        return None
    return (3.0, "clip starts mid-sentence") if cut else (9.0, "clip starts on a sentence boundary")


HEURISTICS: dict[str, Heuristic] = {
    "hook_timing": h_hook_timing,
    "subtitle_readability": h_subtitle_readability,
    "loudness": h_loudness,
    "vertical_composition": h_vertical_composition,
    "pacing": h_pacing,
    "ending": h_ending,
    "context_clarity": h_context_clarity,
}


def score(rubric: Rubric, signals: dict | None = None,
          reviews: dict[str, tuple[float, str]] | None = None) -> QualityReport:
    """Combine heuristic signals and reviewer scores into an explained report.

    ``reviews`` maps criterion -> (score 0-10, evidence). Reviewer scores win
    over heuristics. Criteria with neither are reported as missing and left
    out of the weighted total rather than guessed.
    """
    signals, reviews = signals or {}, reviews or {}
    items: list[CriterionScore] = []
    for c in rubric.criteria:
        if c.name in reviews:
            val, ev = reviews[c.name]
            if not ev.strip():
                raise ValueError(f"review for {c.name} needs evidence, not just a number")
            items.append(CriterionScore(c.name, _clamp(val), c.weight, ev, "reviewer"))
            continue
        res = HEURISTICS[c.heuristic](signals) if c.heuristic in HEURISTICS else None
        if res:
            items.append(CriterionScore(c.name, round(res[0], 2), c.weight, res[1], "heuristic"))
        else:
            items.append(CriterionScore(c.name, None, c.weight, "no signal or review", "missing"))
    scored = [i for i in items if i.score is not None]
    wsum = sum(i.weight for i in scored)
    total = round(sum(i.score * i.weight for i in scored) / wsum, 2) if wsum else None
    sugg = [f"{i.name}: {i.explanation}" for i in sorted(scored, key=lambda i: i.score) if i.score < 6]
    missing = [i.name for i in items if i.score is None]
    if missing:
        sugg.append("not scored (add signals or a review): " + ", ".join(missing))
    return QualityReport(rubric.name, items, total, suggestions=sugg)


SHORTS_RUBRIC = Rubric("shorts", (
    Criterion("opening_hook", 2.0, "Viewer knows within ~1s why to keep watching", "hook_timing"),
    Criterion("moment_quality", 2.0, "The moment itself is interesting, funny or surprising"),
    Criterion("context_clarity", 1.5, "Understandable without the long video", "context_clarity"),
    Criterion("pacing", 1.0, "No dead air", "pacing"),
    Criterion("subtitle_readability", 1.0, "Readable speed and line length", "subtitle_readability"),
    Criterion("visual_composition", 1.0, "Correct 9:16 framing on the action", "vertical_composition"),
    Criterion("audio_quality", 1.0, "Speech clear, loudness on target", "loudness"),
    Criterion("ending", 1.0, "Ends on a payoff, not mid-sentence", "ending"),
))

LONG_FORM_RUBRIC = Rubric("long_form", (
    Criterion("narrative_structure", 2.0, "Clear beginning, development and payoff"),
    Criterion("introduction", 1.5, "Intro sets up the episode without spoiling it", "hook_timing"),
    Criterion("story_continuity", 1.5, "Cuts do not lose the thread"),
    Criterion("pacing", 1.5, "Dead air removed, momentum kept", "pacing"),
    Criterion("audio_quality", 1.0, "Loudness and speech clarity", "loudness"),
    Criterion("visual_consistency", 0.5, "Consistent framing, overlays and colour"),
    Criterion("editing_quality", 1.0, "Clean transitions, no clipped words"),
    Criterion("retention_opportunities", 1.0, "Hooks, payoffs and chapter points placed well"),
))
