import pytest

from model_router.core.policies import get_policy
from model_router.core.registry import ModelEntry, Registry
from model_router.core.router import Constraints, Router

from conftest import entry, registry


# ---------------------------------------------------------------- registry
def test_bundled_registry_is_consistent(engine):
    assert engine.validate() == []
    assert len(engine.registry) >= 20


def test_bundled_cloud_entries_are_not_marked_available(engine):
    for e in engine.registry:
        if e.api and not e.local:
            assert e.status == "candidate", f"{e.id} must ship unverified"


def test_entry_validation_rejects_bad_values():
    with pytest.raises(ValueError):
        entry("x", kind="magic")
    with pytest.raises(ValueError):
        entry("x", caps={"reasoning": 1.5})
    with pytest.raises(ValueError):
        ModelEntry.from_dict({"id": "x", "provider": "p", "model": "m",
                              "kind": "reasoning_llm", "capabilities": {}, "bogus": 1})


def test_override_file_updates_status_and_merges_capabilities(tmp_path):
    f = tmp_path / "local.toml"
    f.write_text('[[override]]\nid = "ffmpeg"\nstatus = "available"\n'
                 '[override.capabilities]\nscene_detection = 0.7\n', encoding="utf-8")
    reg = Registry.default([f])
    e = reg.get("ffmpeg")
    assert e.status == "available"
    assert e.strength("scene_detection") == 0.7
    assert e.strength("video_rendering") == 1.0      # untouched capability kept


# -------------------------------------------------------------- classifier
@pytest.mark.parametrize("request_text, domain, category", [
    ("Cut this raw OBS recording and remove the dead air", "content", "video_editing"),
    ("bu videodan 3 tane short çıkar, dikey 9:16", "content", "shorts_production"),
    ("write a title, description and tags for my video", "content", "seo_publishing"),
    ("make a thumbnail concept with background removal", "content", "thumbnail_visual"),
    ("transkript çıkar ve gürültüyü temizle", "content", "audio_production"),
    ("convert this video to script with scene-by-scene narration", "content", "video_to_script"),
    ("analyse the boss fight in this gameplay", "content", "gaming_analysis"),
    ("my React component css breaks on mobile, responsive layout", "software", "frontend"),
    ("there is an exception and stack trace when the server starts", "software", "debugging"),
    ("set up github actions pipeline and docker deploy", "software", "devops"),
    ("check for sql injection and xss vulnerability", "software", "security"),
    ("godot gdscript tilemap collision", "software", "game_development"),
])
def test_classifier(engine, request_text, domain, category):
    best = engine.classifier.classify(request_text).best
    assert best is not None
    assert (best.domain, best.category.name) == (domain, category), best.matched


def test_classifier_flags_unknown_requests_as_ambiguous(engine):
    res = engine.classifier.classify("hello there")
    assert res.best is None and res.ambiguous


def test_classifier_does_not_match_inside_words(engine):
    res = engine.classifier.classify("execute the plan", domain="content")
    assert all("cut" not in r.matched for r in res.ranked)


# ------------------------------------------------------------------ router
@pytest.fixture
def stt_registry():
    return registry(
        entry("cheap-local", "speech_to_text", {"speech_to_text": 0.7}, local=True,
              cost="free", latency="medium", status="available"),
        entry("best-cloud", "speech_to_text", {"speech_to_text": 0.95, "speaker_diarization": 0.9},
              api=True, cost="high", latency="low", status="available",
              max_input_duration_s=1800, languages=("en", "tr")),
        entry("diarizer", "speech_to_text", {"speaker_diarization": 0.8}, local=True,
              cost="free", status="available"),
        entry("off", "speech_to_text", {"speech_to_text": 1.0}, status="disabled"),
    )


def test_policy_changes_the_pick(stt_registry):
    r = Router(stt_registry)
    assert r.route(["speech_to_text"], get_policy("quality_first")).primary.id == "best-cloud"
    assert r.route(["speech_to_text"], get_policy("cost_optimized")).primary.id == "cheap-local"


def test_constraints_reject_with_reasons(stt_registry):
    r = Router(stt_registry)
    d = r.route(["speech_to_text"], get_policy("quality_first"), Constraints(duration_s=3600))
    assert d.primary.id == "cheap-local"
    assert "exceeds max" in d.rejected["best-cloud"]
    assert d.rejected["off"] == "disabled"
    d = r.route(["speech_to_text"], get_policy("quality_first"), Constraints(language="de"))
    assert "language" in d.rejected["best-cloud"]


def test_split_when_no_single_entry_covers_everything(stt_registry):
    r = Router(stt_registry)
    d = r.route(["speech_to_text", "speaker_diarization"], get_policy("balanced"),
                Constraints(require_local=True))
    assert d.primary is None and d.ok
    assert d.assignments() == {"speech_to_text": "cheap-local", "speaker_diarization": "diarizer"}
    assert any("split" in w for w in d.warnings)


def test_min_quality_triggers_escalation_flag():
    reg = registry(entry("weak", caps={"storytelling": 0.3}, status="available"))
    d = Router(reg).route(["storytelling"], get_policy("long_form_production"))
    assert d.primary.id == "weak"
    d2 = Router(reg).route(["storytelling"], get_policy("quality_first"))
    assert d2.escalate


def test_escalation_moves_past_failed_model_then_to_human(stt_registry):
    r, pol = Router(stt_registry), get_policy("quality_first")
    d = r.route(["speech_to_text"], pol)
    d2 = r.escalate(d, d.primary.id, pol)
    assert d2.primary.id == "cheap-local"
    d3 = r.escalate(d2, "cheap-local", pol, Constraints(exclude=("best-cloud",)))
    assert not d3.ok and d3.escalate
    assert any("human" in w for w in d3.warnings)


def test_candidates_are_flagged_or_excluded():
    reg = registry(entry("cand", caps={"seo": 0.9}, status="candidate"))
    d = Router(reg).route(["seo"], get_policy("balanced"))
    assert d.primary.id == "cand" and any("unverified" in w for w in d.warnings)
    from dataclasses import replace
    strict = replace(get_policy("balanced"), allow_candidates=False)
    assert Router(reg).route(["seo"], strict).primary is None


def test_shorts_growth_boosts_highlight_capability():
    reg = registry(
        entry("writer", caps={"highlight_detection": 0.6, "creative_writing": 1.0},
              status="available", cost="low"),
        entry("spotter", caps={"highlight_detection": 0.95, "creative_writing": 0.6},
              status="available", cost="low"))
    caps = ["highlight_detection", "creative_writing"]
    assert Router(reg).route(caps, get_policy("balanced")).primary.id == "writer"
    assert Router(reg).route(caps, get_policy("shorts_growth")).primary.id == "spotter"


def test_both_domains_share_one_engine(engine):
    sw = engine.router.route(["code_reasoning"], get_policy("quality_first"), domain="software")
    ct = engine.router.route(["video_rendering"], get_policy("cost_optimized"), domain="content")
    assert sw.primary.entry.kind == "reasoning_llm"
    assert ct.primary.id == "ffmpeg"
