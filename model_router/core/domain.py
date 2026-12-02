"""Domain definitions.

The routing engine is shared; each domain brings its own capability
vocabulary, task categories, agent roles and workflow templates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .agents import AgentRole
    from .workflow import WorkflowTemplate


@dataclass(frozen=True)
class TaskCategory:
    name: str
    domain: str
    description: str
    tasks: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    keywords: tuple[str, ...]          # lowercase; multi-word phrases allowed
    default_workflow: str | None = None
    default_agent: str | None = None


@dataclass
class Domain:
    name: str
    description: str
    capabilities: dict[str, str]                       # name -> description
    categories: dict[str, TaskCategory] = field(default_factory=dict)
    agents: dict[str, "AgentRole"] = field(default_factory=dict)
    workflows: dict[str, "WorkflowTemplate"] = field(default_factory=dict)
    policies: tuple[str, ...] = ()

    def validate(self, shared_capabilities: dict[str, str]) -> list[str]:
        """Return problems: unknown capabilities, agents or workflows."""
        known = set(self.capabilities) | set(shared_capabilities)
        problems: list[str] = []
        for cat in self.categories.values():
            for cap in cat.required_capabilities:
                if cap not in known:
                    problems.append(f"category {cat.name}: unknown capability {cap}")
            if cat.default_workflow and cat.default_workflow not in self.workflows:
                problems.append(f"category {cat.name}: unknown workflow {cat.default_workflow}")
            if cat.default_agent and cat.default_agent not in self.agents:
                problems.append(f"category {cat.name}: unknown agent {cat.default_agent}")
        for agent in self.agents.values():
            for cap in agent.capabilities:
                if cap not in known:
                    problems.append(f"agent {agent.name}: unknown capability {cap}")
        for wf in self.workflows.values():
            ids = set()
            for step in wf.steps:
                ids.add(step.id)
                for cap in step.capabilities:
                    if cap not in known:
                        problems.append(f"workflow {wf.name}/{step.id}: unknown capability {cap}")
                if step.agent not in self.agents:
                    problems.append(f"workflow {wf.name}/{step.id}: unknown agent {step.agent}")
                for dep in step.depends_on:
                    if dep not in ids:
                        problems.append(f"workflow {wf.name}/{step.id}: depends on later/unknown step {dep}")
        return problems


SHARED_CAPABILITIES: dict[str, str] = {
    "reasoning": "General multi-step reasoning and planning",
    "long_context": "Working over long inputs (large codebases, long transcripts)",
    "structured_output": "Reliable JSON / schema-shaped output",
    "research": "Gathering and synthesising information from sources",
    "image_understanding": "Reading still images, screenshots and video frames",
    "tool_use": "Calling tools and following tool results",
}
