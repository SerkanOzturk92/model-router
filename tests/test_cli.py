import json

import pytest

from model_router.cli import main

from conftest import needs_ffmpeg


def run(capsys, *args):
    code = main(list(args))
    return code, json.loads(capsys.readouterr().out)


def test_classify_and_route(capsys):
    _, out = run(capsys, "classify", "editle ve sessizlikleri kes")
    assert out["results"][0]["category"] == "video_editing"
    _, out = run(capsys, "route", "video_rendering", "--policy", "cost_optimized", "--local")
    assert out["primary"]["id"] == "ffmpeg"


def test_route_exclude_escalates(capsys):
    _, out = run(capsys, "route", "video_rendering", "--local", "--exclude", "ffmpeg")
    assert out["primary"]["id"] != "ffmpeg"


def test_plan_and_validate(capsys):
    _, out = run(capsys, "plan", "raw_to_edited", "--set", "has_music")
    assert "final_export" in out["checkpoints"]
    code, out = run(capsys, "validate")
    assert code == 0 and out["ok"]


def test_score(capsys, tmp_path):
    f = tmp_path / "in.json"
    f.write_text(json.dumps({"signals": {"silence_ratio": 0.02},
                             "reviews": {"narrative_structure": [7, "clear arc"]}}))
    _, out = run(capsys, "score", "long_form", str(f))
    assert out["total"] is not None and "not a prediction" in out["disclaimer"]


def test_export_writes_both_platforms_and_never_clobbers(capsys, tmp_path):
    _, files = run(capsys, "export", "all", "--out", str(tmp_path))
    assert (tmp_path / ".claude/skills/model-router/SKILL.md").exists()
    assert (tmp_path / ".claude/agents/video-editor.md").exists()
    assert (tmp_path / ".agents/skills/model-router/SKILL.md").exists()
    assert (tmp_path / "AGENTS.md").exists()
    head = (tmp_path / ".claude/agents/video-editor.md").read_text(encoding="utf-8")
    assert head.startswith("---\nname: video-editor\ndescription:")
    with pytest.raises(FileExistsError):
        main(["export", "all", "--out", str(tmp_path)])


@needs_ffmpeg
def test_silence_edl_then_render(capsys, synthetic_clip, tmp_path):
    edl = tmp_path / "edl.json"
    _, out = run(capsys, "silence-edl", str(synthetic_clip), "-o", str(edl))
    assert out["rendered"] is False and out["segments"] == 2
    _, out = run(capsys, "render-edl", str(edl), "-o", str(tmp_path / "cut.mp4"))
    assert out["rendered"] is True
    assert out["duration"] == pytest.approx(out["expected_duration"], abs=0.3)
