import pytest

from model_router.core.agents import CapabilityViolation, Delegation
from model_router.core.approval import (ActionGuard, ApprovalDecision, ApprovalGate,
                                        Authorization, NotAuthorized, ProtectedAction, Rejected, Risk,
                                        safe_output_path)
from model_router.core.workflow import Step, WorkflowRunner, WorkflowTemplate, plan


def test_media_cannot_be_produced_by_an_llm_step():
    with pytest.raises(ValueError):
        Step("render", "Render", "video_editor", ("video_rendering",), "llm", "media")


@pytest.mark.parametrize("name", ["long_to_shorts", "video_to_script", "gameplay_to_episode",
                                  "raw_to_edited", "bugfix", "feature"])
def test_every_workflow_plans_without_dead_ends(engine, name):
    wf = engine.workflow(name)
    p = plan(wf, engine.router, context={"has_commentary": True, "has_music": True,
                                         "subtitles": True, "analyze_visuals": True})
    for ps in p.steps:
        if ps.route:
            assert ps.route.ok, (ps.step.id, ps.route.warnings)


def test_media_steps_route_to_deterministic_tools(engine):
    for name in ("long_to_shorts", "raw_to_edited"):
        p = plan(engine.workflow(name), engine.router, context={"has_music": True})
        for ps in p.steps:
            if ps.step.artifact == "media" and ps.route:
                for eid in ps.route.assignments().values():
                    assert engine.registry.get(eid).kind != "reasoning_llm", (ps.step.id, eid)


def test_required_checkpoints_are_present(engine):
    cps = {c for d in engine.domains.values() for w in d.workflows.values()
           for c in plan(w, engine.router, context={"has_commentary": True}).checkpoints}
    assert {"shorts_segments", "script", "edit_decisions", "thumbnail", "final_export",
            "publish_metadata"} <= cps


# ------------------------------------------------------------------ runner
def tiny_workflow():
    return WorkflowTemplate("tiny", "content", "test", (
        Step("draft", "Draft script", "scriptwriter", ("creative_writing",), "llm", "text"),
        Step("approve", "Script", "scriptwriter", ("structured_output",), "llm", "text",
             ("draft",), checkpoint="script"),
        Step("qc", "QC", "quality_reviewer", ("quality_analysis",), "tool", "data",
             ("approve",)),
    ))


def handlers():
    return {"draft": lambda c: "draft text",
            "approve": lambda c: c.inputs["draft"] + " (final)",
            "qc": lambda c: {"ok": True, "saw": c.inputs["approve"]}}


def test_runner_pauses_at_checkpoint_and_resumes(engine):
    p = plan(tiny_workflow(), engine.router)
    runner = WorkflowRunner(engine.agents(), handlers())
    rep = runner.run(p)
    assert rep.pending and rep.pending.checkpoint == "script"
    assert "qc" not in rep.results
    rep = runner.approve_and_resume(p, rep, by="creator", changes="edited by human")
    assert rep.pending is None
    assert rep.results["qc"].value["saw"] == "edited by human"
    assert not rep.media_produced and "no media rendered" in rep.summary()


def test_runner_rejection_stops(engine):
    p = plan(tiny_workflow(), engine.router)
    gate = ApprovalGate(lambda req: ApprovalDecision(False, "creator", "too long"))
    with pytest.raises(Rejected):
        WorkflowRunner(engine.agents(), handlers(), gate).run(p)


def test_agent_cannot_exceed_its_role_without_delegation(engine):
    wf = WorkflowTemplate("bad", "content", "x", (
        Step("seo_by_editor", "SEO", "video_editor", ("seo",), "llm", "text"),))
    p = plan(wf, engine.router)
    with pytest.raises(CapabilityViolation):
        WorkflowRunner(engine.agents(), {"seo_by_editor": lambda c: "t"}).run(p)
    ok = WorkflowRunner(engine.agents(), {"seo_by_editor": lambda c: "t"},
                        delegations=[Delegation("video_editor", ("seo",), "creator", "one-off")])
    assert ok.run(p).results["seo_by_editor"].status == "done"


def test_media_claim_without_file_fails(engine, tmp_path):
    wf = WorkflowTemplate("m", "content", "x", (
        Step("render", "Render", "video_editor", ("video_rendering",), "tool", "media",
             risk=Risk.LOW),))
    p = plan(wf, engine.router)
    with pytest.raises(RuntimeError, match="missing or empty"):
        WorkflowRunner(engine.agents(), {"render": lambda c: tmp_path / "nope.mp4"}).run(p)


# ------------------------------------------------------------------ safety
def test_source_is_never_an_output(tmp_path):
    src = tmp_path / "raw.mp4"
    src.write_bytes(b"x")
    with pytest.raises(NotAuthorized):
        safe_output_path(src, src, overwrite=True)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"y")
    with pytest.raises(FileExistsError):
        safe_output_path(src, out)
    assert safe_output_path(src, out, overwrite=True) == out.resolve()


def test_protected_actions_need_explicit_authorization():
    g = ActionGuard()
    for action in ProtectedAction:
        with pytest.raises(NotAuthorized):
            g.require(action, "video.mp4")
    g.authorizations.append(Authorization(ProtectedAction.PUBLISH, "video.mp4", "creator"))
    g.require(ProtectedAction.PUBLISH, "video.mp4")
    with pytest.raises(NotAuthorized):
        g.require(ProtectedAction.DELETE_SOURCE, "video.mp4")
