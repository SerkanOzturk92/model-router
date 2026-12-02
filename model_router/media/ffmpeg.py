"""Thin, deterministic FFmpeg layer.

Functions that *build* argument lists are pure and unit-tested; ``run`` and
the probe/detect helpers call the binaries. Every render goes through
``safe_output_path`` so a source recording can never be overwritten.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..core.approval import safe_output_path
from .edl import EDL


class FFmpegError(RuntimeError):
    pass


def available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def run(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise FFmpegError(f"{args[0]} failed ({proc.returncode}):\n{tail}")
    return proc


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int | None
    height: int | None
    fps: float | None
    has_audio: bool
    audio_streams: int
    size_mb: float

    @property
    def aspect(self) -> float | None:
        return self.width / self.height if self.width and self.height else None


def probe(path: str | Path) -> MediaInfo:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
               "-show_streams", str(path)]).stdout
    d = json.loads(out)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    a = [s for s in d["streams"] if s["codec_type"] == "audio"]
    fps = None
    if v and v.get("avg_frame_rate", "0/0") != "0/0":
        n, m = v["avg_frame_rate"].split("/")
        fps = float(n) / float(m) if float(m) else None
    return MediaInfo(str(path), float(d["format"].get("duration", 0.0)),
                     v and int(v["width"]), v and int(v["height"]), fps, bool(a), len(a),
                     int(d["format"].get("size", 0)) / 1e6)


_SIL = re.compile(r"silence_(start|end): (-?[\d.]+)")


def detect_silence(path: str | Path, noise_db: float = -35.0, min_dur: float = 1.0,
                   stream: str = "0:a:0") -> list[tuple[float, float]]:
    proc = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", stream,
                "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"])
    return parse_silencedetect(proc.stderr, probe(path).duration)


def parse_silencedetect(log: str, duration: float) -> list[tuple[float, float]]:
    out, start = [], None
    for kind, val in _SIL.findall(log):
        if kind == "start":
            start = max(0.0, float(val))
        elif start is not None:
            out.append((start, float(val)))
            start = None
    if start is not None:          # silence runs to the end of the file
        out.append((start, duration))
    return out


_SCENE = re.compile(r"pts_time:([\d.]+)")


def detect_scenes(path: str | Path, threshold: float = 0.4) -> list[float]:
    """Scene-change timestamps using ffmpeg's scene score (fallback for PySceneDetect)."""
    proc = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-an", "-vf",
                f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"])
    return [float(t) for t in _SCENE.findall(proc.stderr)]


def loudness(path: str | Path) -> dict:
    """Integrated loudness (LUFS) and true peak using ebur128."""
    proc = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
                "ebur128=peak=true", "-f", "null", "-"])
    tail = proc.stderr[proc.stderr.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", tail)
    p = re.search(r"Peak:\s+(-?[\d.]+) dBFS", tail)
    return {"integrated_lufs": float(i.group(1)) if i else None,
            "true_peak_db": float(p.group(1)) if p else None}


# ------------------------------------------------------------ arg builders
def edl_filter(edl: EDL, has_video: bool = True, has_audio: bool = True,
               fade: float = 0.0) -> str:
    """filter_complex that trims every kept segment and concatenates them."""
    if not edl.keep:
        raise ValueError("EDL keeps nothing")
    parts, labels = [], []
    for i, s in enumerate(edl.keep):
        if has_video:
            parts.append(f"[0:v]trim=start={s.start:.3f}:end={s.end:.3f},setpts=PTS-STARTPTS[v{i}]")
        if has_audio:
            af = f"[0:a]atrim=start={s.start:.3f}:end={s.end:.3f},asetpts=PTS-STARTPTS"
            if fade > 0 and s.duration > 2 * fade:
                af += f",afade=t=in:d={fade},afade=t=out:st={s.duration - fade:.3f}:d={fade}"
            parts.append(af + f"[a{i}]")
        labels.append((f"[v{i}]" if has_video else "") + (f"[a{i}]" if has_audio else ""))
    n = len(edl.keep)
    outs = ("[vout]" if has_video else "") + ("[aout]" if has_audio else "")
    parts.append("".join(labels) + f"concat=n={n}:v={int(has_video)}:a={int(has_audio)}{outs}")
    return ";".join(parts)


def render_edl_args(edl: EDL, output: str | Path, has_video: bool = True,
                    has_audio: bool = True, vcodec: str = "libx264", crf: int = 18,
                    extra: list[str] | None = None) -> list[str]:
    args = ["ffmpeg", "-hide_banner", "-y", "-i", edl.source,
            "-filter_complex", edl_filter(edl, has_video, has_audio)]
    if has_video:
        args += ["-map", "[vout]", "-c:v", vcodec, "-crf", str(crf), "-pix_fmt", "yuv420p"]
    if has_audio:
        args += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    return args + (extra or []) + [str(output)]


def crop_9x16(width: int, height: int, center_x: float | None = None) -> tuple[int, int, int, int]:
    """(w, h, x, y) of the largest 9:16 crop, centred on ``center_x`` (0..1)."""
    cw = int(height * 9 / 16) // 2 * 2
    ch = height
    if cw > width:                       # source narrower than 9:16: crop height instead
        cw = width // 2 * 2
        ch = int(width * 16 / 9) // 2 * 2
    cx = (center_x if center_x is not None else 0.5) * width
    x = int(min(max(cx - cw / 2, 0), width - cw))
    y = (height - ch) // 2
    return cw, ch, x, y


def vertical_filter(width: int, height: int, center_x: float | None = None,
                    out_w: int = 1080, out_h: int = 1920) -> str:
    cw, ch, x, y = crop_9x16(width, height, center_x)
    return f"crop={cw}:{ch}:{x}:{y},scale={out_w}:{out_h}:flags=lanczos,setsar=1"


def subtitles_filter(srt_path: str | Path, font_size: int = 16) -> str:
    # ffmpeg filter arguments need ':' and '\' escaped (Windows drive letters!)
    p = str(Path(srt_path).resolve()).replace("\\", "/").replace(":", r"\:")
    return f"subtitles='{p}':force_style='FontSize={font_size},Outline=2,MarginV=60'"


def loudnorm_filter(target_lufs: float = -14.0, true_peak: float = -1.0, lra: float = 11.0) -> str:
    return f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}"


# ----------------------------------------------------------------- actions
def extract_audio(source: str | Path, output: str | Path, overwrite: bool = False) -> Path:
    out = safe_output_path(source, output, overwrite)
    run(["ffmpeg", "-hide_banner", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
         str(out)])
    return out


def render_edl(edl: EDL, output: str | Path, overwrite: bool = False, **kw) -> Path:
    problems = edl.validate()
    if problems:
        raise ValueError("invalid EDL: " + "; ".join(problems))
    out = safe_output_path(edl.source, output, overwrite)
    info = probe(edl.source)
    run(render_edl_args(edl, out, info.width is not None, info.has_audio, **kw))
    return out


def render_vertical(source: str | Path, output: str | Path, start: float, end: float,
                    center_x: float | None = None, srt: str | Path | None = None,
                    overwrite: bool = False) -> Path:
    out = safe_output_path(source, output, overwrite)
    info = probe(source)
    vf = vertical_filter(info.width, info.height, center_x)
    if srt:
        vf += "," + subtitles_filter(srt)
    run(["ffmpeg", "-hide_banner", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
         "-i", str(source), "-vf", vf, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", str(out)])
    return out


def normalize_loudness(source: str | Path, output: str | Path, target_lufs: float = -14.0,
                       overwrite: bool = False) -> Path:
    out = safe_output_path(source, output, overwrite)
    info = probe(source)
    args = ["ffmpeg", "-hide_banner", "-y", "-i", str(source), "-af", loudnorm_filter(target_lufs),
            "-ar", "48000"]
    args += ["-c:v", "copy"] if info.width else []
    run(args + [str(out)])
    return out
