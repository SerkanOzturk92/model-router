"""Command line interface: ``model-router <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .app import Engine, doctor
from .core.policies import ALL_POLICIES, get_policy
from .core.quality import LONG_FORM_RUBRIC, SHORTS_RUBRIC, Rubric, score
from .core.router import Constraints
from .core.workflow import plan


def _print(obj) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _constraints(a) -> Constraints:
    return Constraints(duration_s=a.duration, file_size_mb=a.size_mb, language=a.language,
                       require_local=a.local, max_cost=a.max_cost, exclude=tuple(a.exclude or ()))


def _add_constraints(p) -> None:
    p.add_argument("--policy", choices=sorted(ALL_POLICIES))
    p.add_argument("--duration", type=float, help="media length in seconds")
    p.add_argument("--size-mb", type=float)
    p.add_argument("--language", help="e.g. tr, en")
    p.add_argument("--local", action="store_true", help="local tools only")
    p.add_argument("--max-cost", choices=["free", "low", "medium", "high"])
    p.add_argument("--exclude", nargs="*", help="registry ids to skip (escalation)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="model-router", description=__doc__)
    ap.add_argument("--registry", action="append", default=[],
                    help="extra TOML registry/override file (repeatable)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("classify", help="classify a request into domain/category")
    p.add_argument("request")
    p.add_argument("--domain", choices=["software", "content"])

    p = sub.add_parser("route", help="route capabilities to a model/tool")
    p.add_argument("capabilities", nargs="+")
    p.add_argument("--domain", choices=["software", "content"])
    _add_constraints(p)

    p = sub.add_parser("plan", help="plan a workflow: route every step")
    p.add_argument("workflow")
    p.add_argument("--set", nargs="*", default=[], metavar="FLAG",
                   help="context flags, e.g. has_music has_commentary subtitles")
    _add_constraints(p)

    sub.add_parser("workflows", help="list workflow templates")
    sub.add_parser("agents", help="list agent roles")
    sub.add_parser("policies", help="list routing policies")
    p = sub.add_parser("registry", help="list registry entries")
    p.add_argument("--capability")
    sub.add_parser("doctor", help="check which local tools are installed")
    sub.add_parser("validate", help="consistency check of domains, workflows and registry")

    p = sub.add_parser("score", help="explainable quality score from signals/reviews JSON")
    p.add_argument("rubric", help="shorts | long_form | path to rubric TOML")
    p.add_argument("input", help='JSON file: {"signals": {...}, "reviews": {"name": [score, "evidence"]}}')

    p = sub.add_parser("silence-edl", help="detect silences with ffmpeg and write an EDL (no render)")
    p.add_argument("source")
    p.add_argument("-o", "--output", required=True, help="EDL json path")
    p.add_argument("--min-silence", type=float, default=4.0)
    p.add_argument("--keep-pad", type=float, default=1.5)
    p.add_argument("--noise-db", type=float, default=-35.0)
    p.add_argument("--transcript", help="transcript JSON (words) to snap cuts to sentence pauses")

    p = sub.add_parser("render-edl", help="render an EDL with ffmpeg to a NEW file")
    p.add_argument("edl")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--overwrite-render", action="store_true",
                   help="replace an existing render (never the source)")

    p = sub.add_parser("export", help="write Claude Code / Antigravity skill and agent files")
    p.add_argument("target", choices=["claude-code", "antigravity", "all"])
    p.add_argument("--out", default=".")
    p.add_argument("--force", action="store_true")

    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    eng = Engine.default(a.registry)

    if a.cmd == "classify":
        res = eng.classifier.classify(a.request, a.domain)
        _print({"ambiguous": res.ambiguous, "results": [r.to_dict() for r in res.ranked]})
    elif a.cmd == "route":
        pol = get_policy(a.policy or "balanced")
        _print(eng.router.route(a.capabilities, pol, _constraints(a), a.domain).to_dict())
    elif a.cmd == "plan":
        wf = eng.workflow(a.workflow)
        ctx = {k: True for k in a.set}
        _print(plan(wf, eng.router, a.policy, _constraints(a), ctx).to_dict())
    elif a.cmd == "workflows":
        _print({n: {"domain": w.domain, "description": w.description,
                    "policy": w.default_policy, "steps": [s.id for s in w.steps]}
                for d in eng.domains.values() for n, w in d.workflows.items()})
    elif a.cmd == "agents":
        _print({n: ag.to_dict() for n, ag in eng.agents().items()})
    elif a.cmd == "policies":
        _print({n: p.description for n, p in ALL_POLICIES.items()})
    elif a.cmd == "registry":
        rows = eng.registry.with_capability(a.capability) if a.capability else list(eng.registry)
        _print([{"id": e.id, "kind": e.kind, "provider": e.provider, "status": e.status,
                 "cost": e.cost, "local": e.local,
                 **({"strength": e.strength(a.capability)} if a.capability else {})}
                for e in rows])
    elif a.cmd == "doctor":
        _print(doctor(eng.registry))
    elif a.cmd == "validate":
        problems = eng.validate()
        _print({"ok": not problems, "problems": problems})
        return 1 if problems else 0
    elif a.cmd == "score":
        rubric = {"shorts": SHORTS_RUBRIC, "long_form": LONG_FORM_RUBRIC}.get(a.rubric) \
            or Rubric.from_toml(a.rubric)
        data = json.loads(Path(a.input).read_text(encoding="utf-8"))
        reviews = {k: tuple(v) for k, v in data.get("reviews", {}).items()}
        _print(score(rubric, data.get("signals"), reviews).to_dict())
    elif a.cmd == "silence-edl":
        from .media import ffmpeg
        from .media.edl import from_silences, snap_edl
        from .media.transcribe import Transcript
        info = ffmpeg.probe(a.source)
        sil = ffmpeg.detect_silence(a.source, a.noise_db, min(1.0, a.min_silence))
        edl = from_silences(str(Path(a.source).resolve()), info.duration, sil,
                            a.min_silence, a.keep_pad)
        if a.transcript:
            edl = snap_edl(edl, Transcript.load(a.transcript).words)
        out = Path(a.output)
        if out.resolve() == Path(a.source).resolve():
            raise SystemExit("refusing to write over the source file")
        out.write_text(edl.to_json(), encoding="utf-8")
        _print({"edl": str(out), "segments": len(edl.keep), "source_duration": info.duration,
                "output_duration": round(edl.output_duration, 3), "notes": edl.notes,
                "rendered": False})
    elif a.cmd == "render-edl":
        from .media import ffmpeg
        from .media.edl import EDL
        edl = EDL.load(a.edl)
        out = ffmpeg.render_edl(edl, a.output, overwrite=a.overwrite_render)
        info = ffmpeg.probe(out)
        _print({"rendered": True, "output": str(out), "duration": info.duration,
                "expected_duration": round(edl.output_duration, 3)})
    elif a.cmd == "export":
        from .integrations import export
        _print([str(p) for p in export(a.target, a.out, eng.agents(), a.force)])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
