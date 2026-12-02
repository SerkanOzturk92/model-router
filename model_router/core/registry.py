"""Model and tool registry.

Every model, service or local tool the router may pick is a ``ModelEntry``.
Entries are loaded from TOML files (``[[model]]`` tables) so the registry is
configuration, not code. The bundled files only list *integration candidates*:
an entry is ``available`` only once you have verified it on your machine or
account (``model-router doctor`` checks local tools).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import Iterable

KINDS = (
    "reasoning_llm",        # general-purpose language / reasoning model
    "video_understanding",  # model that accepts video input
    "speech_to_text",
    "audio_processing",
    "image_generation",
    "video_editing",        # deterministic editing / rendering engine
    "automation",           # orchestration, rendering APIs, schedulers
)
STATUSES = ("available", "candidate", "disabled")
COST_CLASSES = ("free", "low", "medium", "high", "unknown")
LATENCY_CLASSES = ("low", "medium", "high", "unknown")


@dataclass(frozen=True)
class ModelEntry:
    id: str
    provider: str
    model: str
    kind: str
    capabilities: dict[str, float]
    domains: tuple[str, ...] = ("software", "content")
    input_formats: tuple[str, ...] = ()
    output_formats: tuple[str, ...] = ()
    max_input_duration_s: float | None = None
    max_file_size_mb: float | None = None
    resolutions: tuple[str, ...] = ()
    languages: tuple[str, ...] = ("*",)
    temporal_understanding: bool = False
    audio_understanding: bool = False
    video_understanding: bool = False
    image_understanding: bool = False
    editing: tuple[str, ...] = ()
    api: bool = False
    local: bool = False
    cost: str = "unknown"
    latency: str = "unknown"
    status: str = "candidate"
    license: str | None = None
    check: str | None = None  # how `doctor` verifies it: "cmd:ffmpeg" or "py:faster_whisper"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.id}: unknown kind {self.kind!r}")
        if self.status not in STATUSES:
            raise ValueError(f"{self.id}: unknown status {self.status!r}")
        if self.cost not in COST_CLASSES:
            raise ValueError(f"{self.id}: unknown cost class {self.cost!r}")
        if self.latency not in LATENCY_CLASSES:
            raise ValueError(f"{self.id}: unknown latency class {self.latency!r}")
        for cap, strength in self.capabilities.items():
            if not 0.0 <= strength <= 1.0:
                raise ValueError(f"{self.id}: capability {cap} strength must be 0..1")

    def strength(self, capability: str) -> float:
        return self.capabilities.get(capability, 0.0)

    def supports_language(self, lang: str | None) -> bool:
        return lang is None or "*" in self.languages or lang in self.languages

    @classmethod
    def from_dict(cls, data: dict) -> "ModelEntry":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{data.get('id', '?')}: unknown fields {sorted(unknown)}")
        kwargs = dict(data)
        for f in fields(cls):
            if f.name in kwargs and isinstance(kwargs[f.name], list):
                kwargs[f.name] = tuple(kwargs[f.name])
        kwargs["capabilities"] = {k: float(v) for k, v in data.get("capabilities", {}).items()}
        return cls(**kwargs)


@dataclass
class Registry:
    entries: dict[str, ModelEntry] = field(default_factory=dict)

    def add(self, entry: ModelEntry) -> None:
        self.entries[entry.id] = entry  # later files override earlier ones

    def get(self, entry_id: str) -> ModelEntry:
        return self.entries[entry_id]

    def __iter__(self):
        return iter(self.entries.values())

    def __len__(self) -> int:
        return len(self.entries)

    def with_capability(self, capability: str, domain: str | None = None) -> list[ModelEntry]:
        return [
            e for e in self
            if e.strength(capability) > 0 and e.status != "disabled"
            and (domain is None or domain in e.domains)
        ]

    def set_status(self, entry_id: str, status: str) -> None:
        from dataclasses import replace
        self.entries[entry_id] = replace(self.entries[entry_id], status=status)

    @classmethod
    def from_toml(cls, paths: Iterable[str | Path]) -> "Registry":
        reg = cls()
        for p in paths:
            with open(p, "rb") as fh:
                reg._load(tomllib.load(fh))
        return reg

    @classmethod
    def default(cls, extra: Iterable[str | Path] = ()) -> "Registry":
        """Bundled candidate registry, optionally overridden by user files."""
        reg = cls()
        data_dir = resources.files("model_router") / "data"
        for name in ("registry_llm.toml", "registry_media.toml"):
            reg._load(tomllib.loads((data_dir / name).read_text(encoding="utf-8")))
        for p in extra:
            with open(p, "rb") as fh:
                reg._load(tomllib.load(fh))
        return reg

    def _load(self, doc: dict) -> None:
        for item in doc.get("model", []):
            self.add(ModelEntry.from_dict(item))
        for override in doc.get("override", []):  # partial updates, e.g. status = "available"
            from dataclasses import replace
            base = self.entries[override["id"]]
            changes = {k: tuple(v) if isinstance(v, list) else v
                       for k, v in override.items() if k != "id"}
            if "capabilities" in changes:
                changes["capabilities"] = {**base.capabilities, **changes["capabilities"]}
            self.entries[base.id] = replace(base, **changes)
