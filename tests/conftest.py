import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from model_router.app import Engine
from model_router.core.registry import ModelEntry, Registry
from model_router.media.edl import Word

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not on PATH")


@pytest.fixture(scope="session")
def engine() -> Engine:
    return Engine.default()


def entry(id, kind="reasoning_llm", caps=None, **kw) -> ModelEntry:
    return ModelEntry(id=id, provider="test", model=id, kind=kind,
                      capabilities=caps or {}, **kw)


def registry(*entries: ModelEntry) -> Registry:
    r = Registry()
    for e in entries:
        r.add(e)
    return r


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def words_from(script: list[tuple[float, float, str]]) -> list[Word]:
    """Spread each (start, end, sentence) evenly across its words."""
    out = []
    for start, end, sentence in script:
        toks = sentence.split()
        step = (end - start) / len(toks)
        for i, t in enumerate(toks):
            out.append(Word(round(start + i * step, 3), round(start + (i + 1) * step - 0.05, 3), t))
    return out


# speech windows (seconds) used by the synthetic clip; silence elsewhere
SPEECH = [(0, 5), (11, 16), (18, 25)]


@pytest.fixture(scope="session")
def synthetic_clip(tmp_path_factory) -> Path:
    """25 s, 320x180, tone during SPEECH windows: silences 5-11 (6 s) and 16-18 (2 s)."""
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    d = tmp_path_factory.mktemp("media")
    out = d / "source.mp4"
    gate = "+".join(f"between(t,{a},{b})" for a, b in SPEECH)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=25",
        "-f", "lavfi", "-i", f"aevalsrc=exprs='0.5*sin(2*PI*440*t)*({gate})':s=48000:d=25",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(out)], check=True)
    return out


@pytest.fixture(scope="session")
def two_scene_clip(tmp_path_factory) -> Path:
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    d = tmp_path_factory.mktemp("scenes")
    out = d / "scenes.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=320x180:r=15:d=3",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=3",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out
