from __future__ import annotations

import platform
import sys
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class WordTiming:
    word: str
    start: float
    end: float
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "probability": round(self.probability, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WordTiming:
        return cls(
            word=str(data["word"]),
            start=float(data["start"]),
            end=float(data["end"]),
            probability=float(data.get("probability", 1.0)),
        )


@dataclass(slots=True)
class SubtitleCue:
    index: int
    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class ChunkConfig:
    max_words: int = 6
    max_chars: int = 38
    max_chars_per_line: int = 38
    max_lines: int = 1
    max_duration: float = 2.8
    min_duration: float = 0.45
    pause_threshold: float = 0.35
    comma_split_min_words: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, ChunkConfig] = {
    # Gaya Reels / TikTok / Shorts: 1 baris sangat pendek & dinamis
    "short": ChunkConfig(
        max_words=3,
        max_chars=22,
        max_chars_per_line=22,
        max_lines=1,
        max_duration=1.8,
        min_duration=0.35,
        pause_threshold=0.28,
        comma_split_min_words=1,
    ),
    # Default terbaik untuk Video Editor (Premiere, Resolve, CapCut, FCP):
    # 1 baris ringkas, tidak pernah 5-10 detik, sangat mudah dipotong/digeser.
    "editor": ChunkConfig(
        max_words=6,
        max_chars=38,
        max_chars_per_line=38,
        max_lines=1,
        max_duration=2.8,
        min_duration=0.45,
        pause_threshold=0.35,
        comma_split_min_words=3,
    ),
    # Gaya YouTube / Film: maksimal 2 baris seimbang, tetap dibatasi <= 4 detik
    "standard": ChunkConfig(
        max_words=12,
        max_chars=78,
        max_chars_per_line=40,
        max_lines=2,
        max_duration=4.0,
        min_duration=0.65,
        pause_threshold=0.50,
        comma_split_min_words=5,
    ),
}


MODEL_ALIASES: dict[str, str] = {
    "turbo": "mlx-community/whisper-large-v3-turbo",
    "accurate": "mlx-community/whisper-large-v3-mlx-4bit",
    "english": "mlx-community/distil-whisper-large-v3",
    "small": "mlx-community/whisper-small-mlx",
}

WHISPERCPP_MODEL_ALIASES: dict[str, str] = {
    "turbo": "large-v3-turbo",
    "accurate": "large-v3-q5_0",
    "english": "medium.en",
    "small": "small",
}


def detect_backend() -> str:
    """Return 'mlx' on macOS Apple Silicon, otherwise 'whispercpp'."""
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "mlx"
    return "whispercpp"


def resolve_model_repo(model_name_or_repo: str, backend: str | None = None) -> str:
    active_backend = backend or detect_backend()
    key = model_name_or_repo.strip().lower()
    aliases = MODEL_ALIASES if active_backend == "mlx" else WHISPERCPP_MODEL_ALIASES
    return aliases.get(key, model_name_or_repo.strip())
