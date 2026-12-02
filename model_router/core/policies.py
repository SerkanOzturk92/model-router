"""Routing policies: how much each factor counts when ranking candidates."""

from __future__ import annotations

from dataclasses import dataclass, field

COST_SCORE = {"free": 1.0, "low": 0.8, "medium": 0.5, "high": 0.2, "unknown": 0.4}
LATENCY_SCORE = {"low": 1.0, "medium": 0.6, "high": 0.25, "unknown": 0.4}


@dataclass(frozen=True)
class Policy:
    name: str
    description: str
    quality: float = 1.0        # weight of capability strength
    cost: float = 0.3           # weight of cheapness
    latency: float = 0.2        # weight of speed
    local: float = 0.0          # bonus for local execution
    automation: float = 0.0     # bonus for API/tool entries that run unattended
    capability_boosts: dict[str, float] = field(default_factory=dict)
    allow_candidates: bool = True   # unverified integration candidates may be picked (flagged)
    auto_approve_low_risk: bool = True
    min_quality: float = 0.0        # escalate when the best candidate is below this

    def capability_weight(self, capability: str) -> float:
        return 1.0 + self.capability_boosts.get(capability, 0.0)


SHARED_POLICIES: dict[str, Policy] = {p.name: p for p in [
    Policy("balanced", "Default trade-off between quality, cost and speed."),
    Policy("quality_first", "Best capability match regardless of cost.",
           quality=1.0, cost=0.05, latency=0.05, min_quality=0.7),
    Policy("cost_optimized", "Cheapest acceptable option; prefers local tools.",
           quality=0.6, cost=1.0, latency=0.2, local=0.3, min_quality=0.5),
    Policy("fast", "Lowest latency for interactive work.", quality=0.6, cost=0.2, latency=1.0),
]}

CONTENT_POLICIES: dict[str, Policy] = {p.name: p for p in [
    Policy("content_quality_first",
           "Narrative quality, video understanding and output quality first.",
           quality=1.0, cost=0.05, latency=0.05, min_quality=0.7,
           capability_boosts={"video_understanding": 0.3, "storytelling": 0.3}),
    Policy("creator_efficiency",
           "Minimise manual editing and repetitive production work.",
           quality=0.8, cost=0.2, latency=0.3, automation=0.4),
    Policy("cost_optimized_production",
           "Local and inexpensive tools where quality stays acceptable.",
           quality=0.6, cost=1.0, latency=0.1, local=0.5, min_quality=0.5),
    Policy("shorts_growth",
           "Highlight quality, opening hooks, retention and vertical composition.",
           quality=1.0, cost=0.15, latency=0.1,
           capability_boosts={"highlight_detection": 0.5, "hook_writing": 0.5,
                              "vertical_reframing": 0.3, "subtitle_generation": 0.2}),
    Policy("long_form_production",
           "Storytelling, pacing, continuity and viewer retention.",
           quality=1.0, cost=0.15, latency=0.05,
           capability_boosts={"storytelling": 0.5, "long_context": 0.3, "temporal_reasoning": 0.3}),
    Policy("automated_production",
           "Maximum end-to-end automation; human approval kept for important decisions.",
           quality=0.8, cost=0.2, latency=0.2, automation=0.6, auto_approve_low_risk=True),
]}

ALL_POLICIES: dict[str, Policy] = {**SHARED_POLICIES, **CONTENT_POLICIES}


def get_policy(name: str) -> Policy:
    try:
        return ALL_POLICIES[name]
    except KeyError:
        raise KeyError(f"unknown policy {name!r}; choose from {sorted(ALL_POLICIES)}") from None
