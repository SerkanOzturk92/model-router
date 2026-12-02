"""Wires both domains onto the single shared engine."""

from __future__ import annotations

import importlib.util
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .core.classifier import Classifier
from .core.domain import SHARED_CAPABILITIES, Domain
from .core.policies import ALL_POLICIES
from .core.registry import Registry
from .core.router import Router
from .domains import content, software

DOMAINS: dict[str, Domain] = {software.DOMAIN.name: software.DOMAIN,
                              content.DOMAIN.name: content.DOMAIN}


@dataclass
class Engine:
    registry: Registry
    domains: dict[str, Domain] = field(default_factory=lambda: dict(DOMAINS))

    def __post_init__(self) -> None:
        self.router = Router(self.registry)
        self.classifier = Classifier(self.domains)

    @classmethod
    def default(cls, extra_registry: list[str | Path] = ()) -> "Engine":
        return cls(Registry.default(extra_registry))

    def all_capabilities(self) -> dict[str, str]:
        caps = dict(SHARED_CAPABILITIES)
        for d in self.domains.values():
            caps.update(d.capabilities)
        return caps

    def workflow(self, name: str):
        for d in self.domains.values():
            if name in d.workflows:
                return d.workflows[name]
        raise KeyError(f"unknown workflow {name!r}")

    def agent(self, name: str):
        for d in self.domains.values():
            if name in d.agents:
                return d.agents[name]
        raise KeyError(f"unknown agent {name!r}")

    def agents(self) -> dict:
        return {n: a for d in self.domains.values() for n, a in d.agents.items()}

    def validate(self) -> list[str]:
        problems = []
        for d in self.domains.values():
            problems += [f"[{d.name}] {p}" for p in d.validate(SHARED_CAPABILITIES)]
            for pol in d.policies:
                if pol not in ALL_POLICIES:
                    problems.append(f"[{d.name}] unknown policy {pol}")
        known = self.all_capabilities()
        for e in self.registry:
            for cap in e.capabilities:
                if cap not in known:
                    problems.append(f"[registry] {e.id}: unknown capability {cap}")
        # every capability a workflow needs must be served by at least one entry
        for d in self.domains.values():
            for wf in d.workflows.values():
                for s in wf.steps:
                    for cap in s.capabilities:
                        if not self.registry.with_capability(cap, d.name):
                            problems.append(f"[{d.name}] {wf.name}/{s.id}: nothing serves {cap}")
        return problems


def doctor(registry: Registry) -> list[dict]:
    """Check which local tools are actually installed. Cloud entries are left to the user."""
    rows = []
    for e in registry:
        if not e.check:
            rows.append({"id": e.id, "status": e.status, "found": None,
                         "detail": "cloud/API or manual: verify account, pricing and limits yourself"})
            continue
        kind, _, target = e.check.partition(":")
        if kind == "cmd":
            found = shutil.which(target) is not None
        else:
            try:
                found = importlib.util.find_spec(target) is not None
            except ModuleNotFoundError:
                found = False
        rows.append({"id": e.id, "status": e.status, "found": found,
                     "detail": f"{kind} {target}"})
    return rows
