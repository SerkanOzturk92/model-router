"""The shared routing engine.

Given the capabilities a step needs, a policy and the job's constraints, the
router ranks registry entries and returns an explainable ``RouteDecision``:
a primary pick, ordered fallbacks, rejected entries with reasons, and whether
the job must escalate. When no single entry covers every capability, the
decision splits the job and routes each capability on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .policies import COST_SCORE, LATENCY_SCORE, Policy
from .registry import ModelEntry, Registry

COST_ORDER = ("free", "low", "medium", "high")


@dataclass(frozen=True)
class Constraints:
    duration_s: float | None = None      # media length the entry must accept
    file_size_mb: float | None = None
    language: str | None = None          # e.g. "tr", "en"
    require_local: bool = False
    require_api: bool = False
    max_cost: str | None = None          # "free" | "low" | "medium" | "high"
    kinds: tuple[str, ...] = ()          # restrict to these entry kinds
    exclude: tuple[str, ...] = ()        # entry ids to skip (e.g. after a failure)


@dataclass
class Candidate:
    entry: ModelEntry
    score: float
    quality: float
    reasons: list[str]

    @property
    def id(self) -> str:
        return self.entry.id


@dataclass
class RouteDecision:
    capabilities: tuple[str, ...]
    policy: str
    primary: Candidate | None
    fallbacks: list[Candidate] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)
    split: dict[str, "RouteDecision"] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    escalate: bool = False

    @property
    def ok(self) -> bool:
        return self.primary is not None or (bool(self.split) and all(d.ok for d in self.split.values()))

    def assignments(self) -> dict[str, str]:
        """capability -> entry id."""
        if self.primary:
            return {c: self.primary.id for c in self.capabilities}
        return {c: d.primary.id for c, d in self.split.items() if d.primary}

    def to_dict(self) -> dict:
        def cand(c: Candidate | None):
            return None if c is None else {"id": c.id, "score": round(c.score, 3),
                                           "quality": round(c.quality, 3), "why": c.reasons}
        return {
            "capabilities": list(self.capabilities),
            "policy": self.policy,
            "primary": cand(self.primary),
            "fallbacks": [cand(c) for c in self.fallbacks],
            "split": {k: v.to_dict() for k, v in self.split.items()},
            "rejected": self.rejected,
            "warnings": self.warnings,
            "escalate": self.escalate,
        }


class NoRouteError(RuntimeError):
    pass


class Router:
    def __init__(self, registry: Registry):
        self.registry = registry

    # -- filtering -------------------------------------------------------
    def _reject_reason(self, e: ModelEntry, policy: Policy, c: Constraints,
                       domain: str | None) -> str | None:
        if e.status == "disabled":
            return "disabled"
        if e.status == "candidate" and not policy.allow_candidates:
            return "unverified candidate (policy disallows)"
        if domain and domain not in e.domains:
            return f"not registered for domain {domain}"
        if e.id in c.exclude:
            return "excluded (previous failure or user choice)"
        if c.kinds and e.kind not in c.kinds:
            return f"kind {e.kind} not in {list(c.kinds)}"
        if c.require_local and not e.local:
            return "requires local execution"
        if c.require_api and not e.api:
            return "requires API access"
        if c.duration_s and e.max_input_duration_s and c.duration_s > e.max_input_duration_s:
            return f"input {c.duration_s:.0f}s exceeds max {e.max_input_duration_s:.0f}s"
        if c.file_size_mb and e.max_file_size_mb and c.file_size_mb > e.max_file_size_mb:
            return f"file {c.file_size_mb:.0f}MB exceeds max {e.max_file_size_mb:.0f}MB"
        if not e.supports_language(c.language):
            return f"language {c.language} not supported"
        if c.max_cost and e.cost in COST_ORDER and COST_ORDER.index(e.cost) > COST_ORDER.index(c.max_cost):
            return f"cost {e.cost} above limit {c.max_cost}"
        return None

    # -- scoring ---------------------------------------------------------
    def _score(self, e: ModelEntry, caps: tuple[str, ...], policy: Policy) -> Candidate | None:
        missing = [cap for cap in caps if e.strength(cap) <= 0]
        if missing:
            return None
        wsum = sum(policy.capability_weight(cap) for cap in caps)
        quality = sum(e.strength(cap) * policy.capability_weight(cap) for cap in caps) / wsum
        unattended = e.api or e.kind in ("video_editing", "automation", "audio_processing") or e.local
        parts = {
            "quality": (policy.quality, quality),
            "cost": (policy.cost, COST_SCORE[e.cost]),
            "latency": (policy.latency, LATENCY_SCORE[e.latency]),
            "local": (policy.local, 1.0 if e.local else 0.0),
            "automation": (policy.automation, 1.0 if unattended else 0.0),
        }
        total_w = sum(w for w, _ in parts.values()) or 1.0
        score = sum(w * v for w, v in parts.values()) / total_w
        reasons = [f"capability match {quality:.2f}"]
        reasons += [f"{name} {v:.2f} (w {w})" for name, (w, v) in parts.items() if w and name != "quality"]
        if e.status == "candidate":
            reasons.append("UNVERIFIED candidate: confirm availability, limits and licence before use")
        return Candidate(e, score, quality, reasons)

    # -- public API ------------------------------------------------------
    def route(self, capabilities: list[str] | tuple[str, ...], policy: Policy,
              constraints: Constraints = Constraints(), domain: str | None = None,
              allow_split: bool = True) -> RouteDecision:
        caps = tuple(dict.fromkeys(capabilities))
        if not caps:
            raise ValueError("route() needs at least one capability")
        rejected: dict[str, str] = {}
        ranked: list[Candidate] = []
        for e in self.registry:
            if not any(e.strength(cap) > 0 for cap in caps):
                continue
            why = self._reject_reason(e, policy, constraints, domain)
            if why:
                rejected[e.id] = why
                continue
            cand = self._score(e, caps, policy)
            if cand is None:
                rejected[e.id] = "missing: " + ", ".join(c for c in caps if e.strength(c) <= 0)
            else:
                ranked.append(cand)
        ranked.sort(key=lambda c: (-c.score, -c.quality, c.id))

        decision = RouteDecision(caps, policy.name, ranked[0] if ranked else None,
                                 ranked[1:], rejected)
        if decision.primary is None and allow_split and len(caps) > 1:
            decision.split = {cap: self.route([cap], policy, constraints, domain, allow_split=False)
                              for cap in caps}
            decision.warnings.append("no single entry covers every capability; job split per capability")
            if not decision.ok:
                missing = [c for c, d in decision.split.items() if not d.ok]
                decision.warnings.append("no entry at all for: " + ", ".join(missing))
                decision.escalate = True
        elif decision.primary is None:
            decision.escalate = True
            decision.warnings.append("no eligible entry")
        else:
            if decision.primary.entry.status == "candidate":
                decision.warnings.append(f"{decision.primary.id} is an unverified candidate")
            if decision.primary.quality < policy.min_quality:
                decision.escalate = True
                decision.warnings.append(
                    f"best capability match {decision.primary.quality:.2f} is below the "
                    f"policy minimum {policy.min_quality:.2f}")
        return decision

    def escalate(self, decision: RouteDecision, failed_id: str, policy: Policy,
                 constraints: Constraints = Constraints(), domain: str | None = None
                 ) -> RouteDecision:
        """Re-route after ``failed_id`` failed or produced output below the quality bar.

        Order: next fallback -> re-route with the failed entry excluded under the
        same policy -> re-route under ``quality_first``. If nothing is left the
        returned decision has ``escalate=True``: hand it to a human.
        """
        from .policies import get_policy
        exclude = tuple(constraints.exclude) + (failed_id,)
        c2 = Constraints(**{**constraints.__dict__, "exclude": exclude})
        again = self.route(decision.capabilities, policy, c2, domain)
        if again.ok and not again.escalate:
            again.warnings.insert(0, f"escalated past {failed_id}")
            return again
        strict = get_policy("quality_first")
        final = self.route(decision.capabilities, strict, c2, domain)
        final.warnings.insert(0, f"escalated past {failed_id} using quality_first")
        if not final.ok:
            final.escalate = True
            final.warnings.append("no automatic option left: needs a human decision")
        return final
