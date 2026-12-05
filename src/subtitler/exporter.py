from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import SubtitleCue, WordTiming


def format_timestamp_srt(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    return format_timestamp_srt(seconds).replace(",", ".")


def render_srt(cues: list[SubtitleCue]) -> str:
    blocks: list[str] = []
    for i, cue in enumerate(cues, start=1):
        start_str = format_timestamp_srt(cue.start)
        end_str = format_timestamp_srt(cue.end)
        blocks.append(f"{i}\n{start_str} --> {end_str}\n{cue.text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_vtt(cues: list[SubtitleCue]) -> str:
    blocks: list[str] = ["WEBVTT"]
    for i, cue in enumerate(cues, start=1):
        start_str = format_timestamp_vtt(cue.start)
        end_str = format_timestamp_vtt(cue.end)
        blocks.append(f"{i}\n{start_str} --> {end_str}\n{cue.text}")
    return "\n\n".join(blocks) + "\n"


def render_txt(cues: list[SubtitleCue]) -> str:
    return "\n".join(cue.text.replace("\n", " ") for cue in cues) + (
        "\n" if cues else ""
    )


def export_subtitles(cues: list[SubtitleCue], output_path: Path, fmt: str) -> None:
    fmt_lower = fmt.lower().lstrip(".")
    if fmt_lower == "srt":
        content = render_srt(cues)
    elif fmt_lower == "vtt":
        content = render_vtt(cues)
    elif fmt_lower == "txt":
        content = render_txt(cues)
    else:
        raise ValueError(f"Format tidak didukung: '{fmt}'. Gunakan srt, vtt, atau txt.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def save_word_cache(
    cache_path: Path,
    words: list[WordTiming],
    metadata: dict[str, Any],
) -> None:
    payload = {
        "version": 1,
        "metadata": metadata,
        "words": [w.to_dict() for w in words],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_word_cache(cache_path: Path) -> tuple[list[WordTiming], dict[str, Any]]:
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    words = [WordTiming.from_dict(item) for item in raw.get("words", [])]
    metadata = dict(raw.get("metadata", {}))
    return words, metadata
