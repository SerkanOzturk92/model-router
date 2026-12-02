"""Deterministic task classifier.

Keyword/phrase matching across every registered domain. It is intentionally
simple and explainable: each result lists the phrases that matched. For
ambiguous requests (low margin between the top two) ``ambiguous`` is set so
the caller can ask the user or let an LLM refine the choice.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .domain import Domain, TaskCategory


def normalize(text: str) -> str:
    text = text.casefold().replace("ı", "i")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^\w\s:/.-]", " ", text)


@dataclass
class Classification:
    category: TaskCategory
    score: float
    confidence: float
    matched: list[str]

    @property
    def domain(self) -> str:
        return self.category.domain

    def to_dict(self) -> dict:
        return {"domain": self.domain, "category": self.category.name,
                "confidence": round(self.confidence, 3), "matched": self.matched,
                "required_capabilities": list(self.category.required_capabilities),
                "default_workflow": self.category.default_workflow,
                "default_agent": self.category.default_agent}


@dataclass
class ClassificationResult:
    ranked: list[Classification]
    ambiguous: bool

    @property
    def best(self) -> Classification | None:
        return self.ranked[0] if self.ranked else None


class Classifier:
    def __init__(self, domains: dict[str, Domain]):
        self.domains = domains
        self._patterns: list[tuple[TaskCategory, list[tuple[str, re.Pattern]]]] = []
        for d in domains.values():
            for cat in d.categories.values():
                pats = []
                for kw in cat.keywords:
                    n = normalize(kw).strip()
                    # word-start boundary so "cut" does not hit "execute"; suffixes allowed
                    pats.append((kw, re.compile(r"(?<!\w)" + re.escape(n))))
                self._patterns.append((cat, pats))

    def classify(self, request: str, domain: str | None = None, top: int = 3,
                 ambiguity_margin: float = 0.15) -> ClassificationResult:
        text = normalize(request)
        results: list[Classification] = []
        for cat, pats in self._patterns:
            if domain and cat.domain != domain:
                continue
            matched = [kw for kw, p in pats if p.search(text)]
            if not matched:
                continue
            # longer phrases are stronger evidence than single words
            score = sum(1.0 + 0.5 * (len(kw.split()) - 1) for kw in matched)
            results.append(Classification(cat, score, 0.0, matched))
        results.sort(key=lambda r: (-r.score, r.category.name))
        total = sum(r.score for r in results) or 1.0
        for r in results:
            r.confidence = r.score / total
        ambiguous = (not results) or (
            len(results) > 1 and results[0].confidence - results[1].confidence < ambiguity_margin)
        return ClassificationResult(results[:top], ambiguous)
