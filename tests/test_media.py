"""Media helpers: pure logic always, real FFmpeg runs when it is installed."""

import pytest

from model_router.core.approval import NotAuthorized
from model_router.core.quality import LONG_FORM_RUBRIC, SHORTS_RUBRIC, score
from model_router.media import ffmpeg, highlights
from model_router.media.edl import EDL, Segment, boundary_report, from_silences, snap_edl
from model_router.media.subtitles import build_cues, check, parse_srt, remap_to_edl, to_srt

from conftest import needs_ffmpeg, sha, words_from

SCRIPT = [(0.0, 3.0, "Welcome back to the series."),
          (4.2, 9.0, "Today we finally fight the big boss of the swamp."),
          (9.4, 12.0, "Wait what is that"),          # short pause: same thought continues
          (13.5, 16.0, "Wow that was close!")]


# --------------------------------------------------------------------- EDL
def test_from_silences_keeps_short_pauses_and_pads_long_ones():
    edl = from_silences("s.mp4", 60.0, [(10, 12), (20, 30), (50, 60)], 4.0, 1.5)
    assert [(s.start, s.end) for s in edl.keep] == [(0, 21.5), (28.5, 51.5), (58.5, 60)]
    assert edl.validate() == []


def test_from_silences_rejects_padding_that_eats_the_cut():
    with pytest.raises(ValueError):
        from_silences("s.mp4", 10, [], min_silence=2, keep_pad=1.5)


def test_validate_catches_overlap_and_bounds():
    edl = EDL("s", 10, [Segment(0, 5), Segment(4, 6), Segment(7, 11)])
    problems = edl.validate()
    assert any("overlaps" in p for p in problems) and any("outside" in p for p in problems)


def test_snap_moves_cut_out_of_a_sentence_to_a_pause():
    words = words_from(SCRIPT)
    edl = EDL("s", 16.0, [Segment(0.0, 6.0), Segment(10.5, 16.0)])   # both cuts mid-sentence
    snapped = snap_edl(edl, words)
    ends = [s.end for s in snapped.keep]
    starts = [s.start for s in snapped.keep]
    # 6.0 is inside sentence 2 -> moves to a pause (between 3.0 and 4.2, or 9.0+)
    for t in ends + starts[1:]:
        assert not any(w.start < t < w.end for w in words), t
    assert all(r["first_words"] for r in boundary_report(snapped, words))


def test_short_pause_inside_a_thought_is_not_a_cut_point():
    words = words_from(SCRIPT)
    from model_router.media.edl import pauses
    gaps = pauses(words, 0.8)
    assert not any(8.9 < a < 9.5 for a, _ in gaps)    # 0.4 s pause is not a sentence break


# ---------------------------------------------------------------- subtitles
def test_cues_are_readable_and_roundtrip():
    cues = build_cues(words_from(SCRIPT))
    rep = check(cues, media_duration=16.0)
    assert rep["issues"] == []
    back = parse_srt(to_srt(cues))
    assert [round(c.start, 3) for c in back] == [round(c.start, 3) for c in cues]


def test_subtitles_follow_the_edit():
    words = words_from(SCRIPT)
    edl = EDL("s", 16.0, [Segment(0.0, 3.5), Segment(13.0, 16.0)])
    moved = remap_to_edl(words, edl)
    assert moved[0].start == 0.0
    wow = next(w for w in moved if w.text == "Wow")
    assert wow.start == pytest.approx(3.5 + 0.5, abs=0.01)      # 13.5 -> 3.5 + (13.5-13)
    assert not any(w.text == "boss" for w in moved)              # cut words dropped
    assert check(build_cues(moved), media_duration=edl.output_duration)["issues"] == []


def test_fast_subtitles_are_flagged():
    from model_router.media.edl import Word
    fast = [Word(0, 0.5, "this-is-a-very-long-word-spoken-impossibly-fast")]
    assert any("chars/s" in i for i in check(build_cues(fast))["issues"])


# --------------------------------------------------------------- highlights
def test_highlights_use_sentence_boundaries_and_events():
    words = words_from(SCRIPT * 1)
    c = highlights.find(words, 16.0, target=8, min_len=4, max_len=20,
                        events=[(14.0, "near death", 1.0)], top=2)
    assert c, "expected candidates"
    starts = {w.start for w in words}
    ends = {w.end for w in words}
    for cand in c:
        assert cand.start in starts and cand.end in ends
    best = max(c, key=lambda x: x.score)
    assert any("near death" in r for r in best.reasons)
    for a, b in zip(c, c[1:]):
        assert a.end <= b.start                                 # non-overlapping


# ------------------------------------------------------------------ quality
def test_quality_is_explained_and_never_guessed():
    rep = score(SHORTS_RUBRIC, {"first_speech_or_event_s": 0.5, "width": 1080, "height": 1920,
                                "subtitle_max_cps": 22, "subtitle_max_line_chars": 30,
                                "integrated_lufs": -14.2, "true_peak_db": -1.5},
                {"moment_quality": (8, "boss dies on the last hit")})
    by = {i.name: i for i in rep.items}
    assert by["opening_hook"].score == 10 and by["visual_composition"].score == 10
    assert by["subtitle_readability"].score < 6
    assert by["ending"].source == "missing" and by["ending"].score is None
    assert "not a prediction" in rep.disclaimer
    assert any("subtitle_readability" in s for s in rep.suggestions)


def test_reviews_need_evidence():
    with pytest.raises(ValueError):
        score(LONG_FORM_RUBRIC, reviews={"narrative_structure": (9, " ")})


def test_crop_math():
    assert ffmpeg.crop_9x16(1920, 1080) == (606, 1080, 657, 0)
    w, h, x, _ = ffmpeg.crop_9x16(1920, 1080, center_x=1.0)
    assert x + w == 1920
    assert ffmpeg.crop_9x16(400, 1080)[:2] == (400, 710)


def test_parse_silencedetect_handles_trailing_silence():
    log = "silence_start: 5.0\nsilence_end: 11.0 | d\nsilence_start: 20.5\n"
    assert ffmpeg.parse_silencedetect(log, 25.0) == [(5.0, 11.0), (20.5, 25.0)]


# ------------------------------------------------------- real FFmpeg runs
@needs_ffmpeg
def test_probe(synthetic_clip):
    info = ffmpeg.probe(synthetic_clip)
    assert info.width == 320 and info.height == 180 and info.has_audio
    assert info.duration == pytest.approx(25, abs=0.2)


@needs_ffmpeg
def test_silence_cut_render_matches_plan_and_keeps_source(synthetic_clip, tmp_path):
    before = sha(synthetic_clip)
    sil = ffmpeg.detect_silence(synthetic_clip, -35, 1.0)
    long_one = [s for s in sil if s[1] - s[0] > 4]
    assert len(long_one) == 1 and long_one[0][0] == pytest.approx(5, abs=0.2)
    edl = from_silences(str(synthetic_clip), ffmpeg.probe(synthetic_clip).duration, sil, 4.0, 1.5)
    assert edl.output_duration == pytest.approx(22, abs=0.3)
    out = ffmpeg.render_edl(edl, tmp_path / "cut.mp4")
    info = ffmpeg.probe(out)
    assert info.duration == pytest.approx(edl.output_duration, abs=0.25)
    assert info.has_audio and info.width == 320
    assert sha(synthetic_clip) == before


@needs_ffmpeg
def test_render_refuses_to_touch_the_source(synthetic_clip):
    edl = EDL(str(synthetic_clip), 25, [Segment(0, 5)])
    with pytest.raises(NotAuthorized):
        ffmpeg.render_edl(edl, synthetic_clip, overwrite=True)


@needs_ffmpeg
def test_vertical_short_with_burned_subtitles(synthetic_clip, tmp_path):
    srt = tmp_path / "s.srt"
    srt.write_text(to_srt(build_cues(words_from([(0.2, 3.0, "Hello short world.")]))),
                   encoding="utf-8")
    out = ffmpeg.render_vertical(synthetic_clip, tmp_path / "short.mp4", 0, 4, 0.5, srt)
    info = ffmpeg.probe(out)
    assert (info.width, info.height) == (1080, 1920)
    assert info.duration == pytest.approx(4, abs=0.25)


@needs_ffmpeg
def test_loudness_normalisation_hits_target(synthetic_clip, tmp_path):
    out = ffmpeg.normalize_loudness(synthetic_clip, tmp_path / "norm.mp4", -14)
    assert ffmpeg.loudness(out)["integrated_lufs"] == pytest.approx(-14, abs=1.5)


@needs_ffmpeg
def test_scene_detection(two_scene_clip):
    cuts = ffmpeg.detect_scenes(two_scene_clip, 0.3)
    assert any(abs(t - 3.0) < 0.2 for t in cuts)


@needs_ffmpeg
def test_extract_audio(synthetic_clip, tmp_path):
    out = ffmpeg.extract_audio(synthetic_clip, tmp_path / "a.wav")
    info = ffmpeg.probe(out)
    assert info.has_audio and info.width is None
