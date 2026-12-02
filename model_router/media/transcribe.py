"""Speech-to-text adapters.

Only the local faster-whisper adapter is implemented; cloud providers plug in
by implementing ``Transcriber``. Results always carry word timings because
cuts and subtitles depend on them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .edl import Word


@dataclass
class Transcript:
    language: str | None
    words: list[Word]
    text: str

    def to_json(self) -> str:
        return json.dumps({"language": self.language, "text": self.text,
                           "words": [asdict(w) for w in self.words]}, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Transcript":
        d = json.loads(s)
        return cls(d.get("language"), [Word(**w) for w in d["words"]], d.get("text", ""))

    @classmethod
    def load(cls, path: str | Path) -> "Transcript":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class Transcriber(Protocol):
    def transcribe(self, audio: str | Path, language: str | None = None) -> Transcript: ...


class FasterWhisper:
    def __init__(self, model: str = "large-v3", device: str = "auto",
                 compute_type: str = "default"):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install 'model-router[whisper]' to use FasterWhisper") from e
        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe(self, audio, language=None) -> Transcript:  # pragma: no cover - needs model
        segments, info = self._model.transcribe(str(audio), language=language,
                                                word_timestamps=True, vad_filter=True)
        words: list[Word] = []
        for seg in segments:
            for w in seg.words or []:
                words.append(Word(round(w.start, 3), round(w.end, 3), w.word.strip()))
        return Transcript(info.language, words, " ".join(w.text for w in words))
