"""Specialised agent roles.

An agent role is a contract: what it is responsible for, which capabilities
it may exercise, the shape of its input and output, how its model is chosen
and what happens when that fails. A role may only run a step whose
capabilities it covers, unless the caller passes an explicit ``Delegation``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentRole:
    name: str
    domain: str
    description: str
    responsibilities: tuple[str, ...]
    capabilities: tuple[str, ...]
    input_schema: dict
    output_schema: dict
    policy: str = "balanced"                    # model selection criteria
    preferred_kinds: tuple[str, ...] = ()       # registry kinds it should run on
    fallback: tuple[str, ...] = ("next_ranked_model", "escalate_quality_first", "ask_human")

    def missing(self, capabilities: tuple[str, ...] | list[str]) -> list[str]:
        return [c for c in capabilities if c not in self.capabilities]

    def to_dict(self) -> dict:
        return {
            "name": self.name, "domain": self.domain, "description": self.description,
            "responsibilities": list(self.responsibilities),
            "capabilities": list(self.capabilities),
            "input_schema": self.input_schema, "output_schema": self.output_schema,
            "policy": self.policy, "preferred_kinds": list(self.preferred_kinds),
            "fallback": list(self.fallback),
        }


@dataclass(frozen=True)
class Delegation:
    """Explicit permission for ``agent`` to use capabilities outside its role."""
    agent: str
    capabilities: tuple[str, ...]
    granted_by: str
    reason: str


class CapabilityViolation(PermissionError):
    pass


@dataclass
class AgentGuard:
    delegations: list[Delegation] = field(default_factory=list)

    def check(self, agent: AgentRole, capabilities: tuple[str, ...] | list[str]) -> None:
        missing = agent.missing(capabilities)
        granted = {c for d in self.delegations if d.agent == agent.name for c in d.capabilities}
        still = [c for c in missing if c not in granted]
        if still:
            raise CapabilityViolation(
                f"agent {agent.name} is not defined for {still}; add an explicit Delegation")


def obj(required: dict[str, str], optional: dict[str, str] | None = None) -> dict:
    """Small helper to write JSON-schema objects compactly: {"field": "type"}."""
    props = {k: _t(v) for k, v in {**required, **(optional or {})}.items()}
    return {"type": "object", "required": list(required), "properties": props}


def _t(spec: str) -> dict:
    if spec.endswith("[]"):
        return {"type": "array", "items": _t(spec[:-2])}
    if spec in ("string", "number", "integer", "boolean", "object"):
        return {"type": spec}
    return {"$ref": f"#/definitions/{spec}"}
