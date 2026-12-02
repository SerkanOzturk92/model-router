"""The ten multimedia scenarios from the spec.

Routing and planning are checked against the bundled registry. Media
behaviour is checked on small synthetic clips generated with FFmpeg (no
real recordings ship with the repo), so durations are scaled down where a
full-length file adds nothing to the test.
"""

import pytest

from model_router.core.approval import ApprovalDecision, ApprovalGate
from model_router.core.policies import get_policy
from model_router.core.registry import Registry
from model_router.core.router import Constraints, Router
from model_router.core.workflow import WorkflowRunner, plan
from model_router.media import ffmpeg, highlights
from model_router.media.edl import from_silences
from model_router.media.subtitles import build_cues, check, remap_to_edl

from conftest import entry, needs_ffmpeg, registry, sha, words_from


def assignments(p):
    return {ps.step.id: ps.route.assignments() for ps in p.steps if ps.route}


# 1. 60-minute gameplay recording
def test_s01_sixty_minute_gameplay_respects_input_limits(engine, tmp_path):
    limited = tmp_path / "limits.toml"
    limited.write_text('[[override]]\nid = "deepgram"\nmax_input_duration_s = 1800\n'
                       '[[override]]\nid = "gemini-video"\nmax_input_duration_s = 1800\n',
                       encoding="utf-8")
    router = Router(Registry.default([limited]))
    p = plan(engine.workflow("gameplay_to_episode"), router,
             constraints=Constraints(duration_s=3600), context={"has_commentary": True})
    a = assignments(p)
    assert "deepgram" not in a["transcribe"].values()
    assert "gemini-video" not in a["analyze_gameplay"].values()
    assert a["analyze_gameplay"]["video_understanding"] == "frames-plus-vision-llm"
    assert "edit_decisions" in p.checkpoints


# 2. 20-minute commentary video
def test_s02_commentary_video_to_script(engine):
    p = plan(engine.workflow("video_to_script"), engine.router,
             constraints=Constraints(duration_s=1200, language="tr"))
    a = assignments(p)
    assert set(a["transcribe"].values()) and p.checkpoints == ["script"]
    for step in ("intro", "narration", "conclusion"):
        assert engine.registry.get(next(iter(a[step].values()))).kind == "reasoning_llm"


# 3. Multiple speakers
def test_s03_multiple_speakers_need_diarization(engine):
    caps = ["speech_to_text", "speaker_diarization"]
    cloud = engine.router.route(caps, get_policy("balanced"))
    assert cloud.primary and cloud.primary.entry.strength("speaker_diarization") > 0
    local = engine.router.route(caps, get_policy("cost_optimized_production"),
                                Constraints(require_local=True))
    assert local.assignments() == {"speech_to_text": "whisper-local",
                                   "speaker_diarization": "pyannote"}


# 4. Background music
def test_s04_background_music_adds_separation_step(engine):
    with_music = plan(engine.workflow("raw_to_edited"), engine.router, context={"has_music": True})
    without = plan(engine.workflow("raw_to_edited"), engine.router)
    sep = {ps.step.id: ps for ps in with_music.steps}["separate_music"]
    assert sep.route.primary.id == "demucs"
    assert {ps.step.id: ps for ps in without.steps}["separate_music"].skipped


# 5. Long silent sections
@needs_ffmpeg
def test_s05_long_silences_are_cut_short_ones_kept(synthetic_clip):
    sil = ffmpeg.detect_silence(synthetic_clip, -35, 1.0)
    edl = from_silences(str(synthetic_clip), 25.0, sil, min_silence=4.0, keep_pad=1.5)
    assert len(edl.keep) == 2                          # 6 s gap cut, 2 s gap kept
    assert edl.keep[0].end == pytest.approx(6.5, abs=0.2)


# 6. No commentary
def test_s06_no_commentary_relies_on_video_understanding(engine):
    p = plan(engine.workflow("gameplay_to_episode"), engine.router,
             context={"has_commentary": False})
    steps = {ps.step.id: ps for ps in p.steps}
    assert steps["transcribe"].skipped and steps["commentary_highlights"].skipped
    vid = steps["analyze_gameplay"].route.assignments()["video_understanding"]
    assert engine.registry.get(vid).video_understanding


# 7. Important visual events
def test_s07_visual_events_drive_highlight_ranking():
    script = [(i * 10.0, i * 10.0 + 8.0, f"Just walking around part {i}.") for i in range(9)]
    words = words_from(script)
    c = highlights.find(words, 90, target=15, min_len=8, max_len=30,
                        events=[(62.0, "boss defeated", 1.0)], top=1)
    assert c[0].start <= 62.0 <= c[0].end
    assert any("boss defeated" in r for r in c[0].reasons)


# 8. Multiple Shorts from one video
def test_s08_multiple_shorts_are_distinct_and_sentence_safe(engine):
    script = [(i * 6.0, i * 6.0 + 5.0, f"Sentence number {i} wow!") for i in range(40)]
    words = words_from(script)
    c = highlights.find(words, 240, target=30, min_len=15, max_len=60, top=4)
    assert len(c) == 4
    for a, b in zip(c, c[1:]):
        assert a.end <= b.start
    for x in c:
        assert 15 <= x.duration <= 60
        assert x.text.endswith("wow!")                  # ends on a full sentence
    p = plan(engine.workflow("long_to_shorts"), engine.router)
    assert "shorts_segments" in p.checkpoints and "final_export" in p.checkpoints


# 9. Subtitles
def test_s09_subtitles_stay_in_sync_after_cuts():
    words = words_from([(0, 4, "First line here."), (10, 14, "Second line after a cut."),
                        (20, 23, "Third line.")])
    from model_router.media.edl import EDL, Segment
    edl = EDL("s", 23, [Segment(0, 5), Segment(9.5, 15), Segment(19.5, 23)])
    cues = build_cues(remap_to_edl(words, edl))
    rep = check(cues, media_duration=edl.output_duration)
    assert rep["issues"] == [] and len(cues) == 3
    assert cues[1].start == pytest.approx(5 + 0.5, abs=0.01)


# 10. Complete narration script
def test_s10_narration_script_has_all_parts_and_approval(engine):
    wf = engine.workflow("video_to_script")
    ids = [s.id for s in wf.steps]
    for part in ("intro", "narration", "conclusion", "assemble", "suggest_shorts"):
        assert part in ids
    assert wf.step("assemble").checkpoint == "script"
    assert set(wf.outputs) >= {"script", "timestamps", "narration", "shorts"}


# End to end: raw recording -> edited video, through the runner and approval gate
@needs_ffmpeg
def test_end_to_end_raw_to_edited(engine, synthetic_clip, tmp_path):
    src_hash = sha(synthetic_clip)
    out_dir = tmp_path / "out"
    seen = []

    def approver(req):
        seen.append(req.checkpoint)
        return ApprovalDecision(True, "test-creator")

    def apply_edits(c):
        return ffmpeg.render_edl(c.inputs["edl"], out_dir / "cut.mp4")

    handlers = {
        "probe": lambda c: ffmpeg.probe(c.context["source"]),
        "transcribe": lambda c: words_from([(0.2, 4.8, "Intro sentence."),
                                            (11.2, 15.8, "Middle sentence."),
                                            (18.2, 24.8, "Final sentence.")]),
        "detect_silence": lambda c: ffmpeg.detect_silence(c.context["source"], -35, 1.0),
        "moments": lambda c: [],
        "edl": lambda c: from_silences(str(c.context["source"]), c.inputs["probe"].duration,
                                       c.inputs["detect_silence"], 4.0, 1.5),
        "apply_edits": apply_edits,
        "normalize_audio": lambda c: ffmpeg.normalize_loudness(c.inputs["apply_edits"],
                                                               out_dir / "norm.mp4"),
        "export": lambda c: c.inputs["normalize_audio"],
        "final_qc": lambda c: ffmpeg.probe(c.inputs["export"]),
    }
    p = plan(engine.workflow("raw_to_edited"), engine.router)
    runner = WorkflowRunner(engine.agents(), handlers, ApprovalGate(approver))
    rep = runner.run(p, {"source": synthetic_clip})
    assert rep.pending is None and rep.media_produced
    assert seen == ["edit_decisions", "final_export"]
    qc = rep.results["final_qc"].value
    assert qc.duration == pytest.approx(rep.results["edl"].value.output_duration, abs=0.3)
    assert sha(synthetic_clip) == src_hash                  # original untouched
