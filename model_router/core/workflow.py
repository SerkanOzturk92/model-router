"""Workflow templates, planning and execution.

A template is an ordered list of steps. ``plan()`` routes every step to a
model or tool. ``WorkflowRunner`` executes the plan with registered step
handlers, stops at approval checkpoints, enforces agent capability limits and
keeps an honest report: a step that only produced a plan is never reported
as having produced media.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .agents import AgentGuard, AgentRole, Delegation
from .approval import ApprovalGate, ApprovalRequest, PendingApproval, Risk
from .policies import Policy, get_policy
from .router import Constraints, RouteDecision, Router

# How a step is executed. LLMs decide; deterministic engines act.
EXECUTORS = ("llm", "tool", "human")
# What a step's result is. Only "media" counts as edited/rendered output.
ARTIFACTS = ("data", "plan", "text", "media", "image")


@dataclass(frozen=True)
class Step:
    id: str
    title: str
    agent: str
    capabilities: tuple[str, ...]
    executor: str = "llm"
    artifact: str = "data"
    depends_on: tuple[str, ...] = ()
    checkpoint: str | None = None
    risk: Risk = Risk.HIGH
    kinds: tuple[str, ...] = ()        # restrict routing to these registry kinds
    optional: bool = False
    when: str | None = None            # context flag that must be truthy, e.g. "has_music"

    def __post_init__(self) -> None:
        if self.executor not in EXECUTORS:
            raise ValueError(f"{self.id}: executor must be one of {EXECUTORS}")
        if self.artifact not in ARTIFACTS:
            raise ValueError(f"{self.id}: artifact must be one of {ARTIFACTS}")
        if self.artifact == "media" and self.executor == "llm":
            raise ValueError(f"{self.id}: media must be produced by a deterministic tool, not an LLM")


@dataclass(frozen=True)
class WorkflowTemplate:
    name: str
    domain: str
    description: str
    steps: tuple[Step, ...]
    default_policy: str = "balanced"
    outputs: tuple[str, ...] = ()

    def step(self, step_id: str) -> Step:
        for s in self.steps:
            if s.id == step_id:
                return s
        raise KeyError(step_id)


@dataclass
class PlannedStep:
    step: Step
    route: RouteDecision | None
    skipped: str | None = None


@dataclass
class WorkflowPlan:
    template: WorkflowTemplate
    policy: Policy
    steps: list[PlannedStep]

    @property
    def checkpoints(self) -> list[str]:
        return [p.step.checkpoint for p in self.steps if p.step.checkpoint and not p.skipped]

    @property
    def problems(self) -> list[str]:
        return [f"{p.step.id}: {'; '.join(p.route.warnings)}" for p in self.steps
                if p.route and (not p.route.ok or p.route.escalate)]

    def to_dict(self) -> dict:
        return {
            "workflow": self.template.name, "domain": self.template.domain,
            "policy": self.policy.name, "checkpoints": self.checkpoints,
            "problems": self.problems,
            "steps": [{
                "id": p.step.id, "title": p.step.title, "agent": p.step.agent,
                "executor": p.step.executor, "artifact": p.step.artifact,
                "checkpoint": p.step.checkpoint, "skipped": p.skipped,
                "assignments": p.route.assignments() if p.route else {},
                "warnings": p.route.warnings if p.route else [],
            } for p in self.steps],
        }


def plan(template: WorkflowTemplate, router: Router, policy: Policy | str | None = None,
         constraints: Constraints = Constraints(), context: dict | None = None) -> WorkflowPlan:
    pol = get_policy(policy or template.default_policy) if not isinstance(policy, Policy) else policy
    ctx = context or {}
    planned: list[PlannedStep] = []
    for s in template.steps:
        if s.when and not ctx.get(s.when):
            planned.append(PlannedStep(s, None, skipped=f"condition {s.when!r} is false"))
            continue
        if s.executor == "human":
            planned.append(PlannedStep(s, None))
            continue
        c = constraints
        if s.kinds:
            c = Constraints(**{**constraints.__dict__, "kinds": s.kinds})
        planned.append(PlannedStep(s, router.route(s.capabilities, pol, c, template.domain)))
    return WorkflowPlan(template, pol, planned)


# ---------------------------------------------------------------- execution
Handler = Callable[["StepContext"], Any]


@dataclass
class StepContext:
    step: Step
    route: RouteDecision | None
    inputs: dict[str, Any]          # results of the steps it depends on
    context: dict[str, Any]         # job-wide context (paths, settings)


@dataclass
class StepResult:
    step_id: str
    status: str                     # done | skipped | awaiting_approval | failed
    artifact: str | None = None
    value: Any = None
    model: str | None = None
    note: str = ""


@dataclass
class RunReport:
    workflow: str
    results: dict[str, StepResult] = field(default_factory=dict)
    pending: ApprovalRequest | None = None

    @property
    def media_produced(self) -> bool:
        """True only if a deterministic tool step actually wrote media."""
        return any(r.status == "done" and r.artifact == "media" for r in self.results.values())

    def summary(self) -> str:
        done = [r.step_id for r in self.results.values() if r.status == "done"]
        lines = [f"workflow {self.workflow}: {len(done)} step(s) done"]
        if self.pending:
            lines.append(f"paused for approval at {self.pending.checkpoint} ({self.pending.step_id})")
        lines.append("media rendered" if self.media_produced
                     else "no media rendered: outputs are plans/text only")
        return "\n".join(lines)


class WorkflowRunner:
    def __init__(self, agents: dict[str, AgentRole], handlers: dict[str, Handler],
                 gate: ApprovalGate | None = None, delegations: list[Delegation] | None = None):
        self.agents = agents
        self.handlers = handlers
        self.gate = gate or ApprovalGate()
        self.guard = AgentGuard(delegations or [])

    def run(self, wf_plan: WorkflowPlan, context: dict | None = None,
            resume: RunReport | None = None) -> RunReport:
        ctx = context or {}
        report = resume or RunReport(wf_plan.template.name)
        report.pending = None
        for p in wf_plan.steps:
            s = p.step
            if s.id in report.results and report.results[s.id].status in ("done", "skipped"):
                continue
            if p.skipped:
                report.results[s.id] = StepResult(s.id, "skipped", note=p.skipped)
                continue
            self.guard.check(self.agents[s.agent], s.capabilities)
            handler = self.handlers.get(s.id)
            if handler is None:
                if s.optional:
                    report.results[s.id] = StepResult(s.id, "skipped", note="no handler (optional)")
                    continue
                raise LookupError(f"no handler registered for step {s.id}")
            inputs = {d: report.results[d].value for d in s.depends_on
                      if d in report.results and report.results[d].status == "done"}
            value = handler(StepContext(s, p.route, inputs, ctx))
            if s.artifact == "media":
                _verify_media(s.id, value)
            if s.checkpoint:
                req = ApprovalRequest(s.checkpoint, s.id, s.title,
                                      {"value": value}, s.risk)
                try:
                    decision = self.gate.request(req)
                except PendingApproval:
                    report.results[s.id] = StepResult(s.id, "awaiting_approval", s.artifact, value)
                    report.pending = req
                    return report
                if decision.changes:
                    value = decision.changes.get("value", value)
            model = None
            if p.route:
                assigned = sorted(set(p.route.assignments().values()))
                model = ", ".join(assigned) or None
            report.results[s.id] = StepResult(s.id, "done", s.artifact, value, model)
        return report

    def approve_and_resume(self, wf_plan: WorkflowPlan, report: RunReport, by: str,
                           context: dict | None = None, changes: Any = None) -> RunReport:
        """Record a human approval for the pending step and continue the run."""
        if not report.pending:
            raise ValueError("nothing is waiting for approval")
        sid = report.pending.step_id
        r = report.results[sid]
        if changes is not None:
            r.value = changes
        r.status, r.note = "done", f"approved by {by}"
        return self.run(wf_plan, context, resume=report)


def _verify_media(step_id: str, value: Any) -> None:
    from pathlib import Path
    paths = value if isinstance(value, (list, tuple)) else [value]
    for p in paths:
        p = Path(p)
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"step {step_id} claims media output but {p} is missing or empty")
