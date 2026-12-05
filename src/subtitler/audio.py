from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class AudioExtractionError(RuntimeError):
    """Raised when ffmpeg fails to extract audio from the input media."""


def find_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    fallback = Path("/opt/homebrew/bin/ffmpeg")
    if fallback.exists():
        return str(fallback)
    raise AudioExtractionError(
        "ffmpeg tidak ditemukan. Pastikan ffmpeg terinstall (misal: `brew install ffmpeg`)."
    )


def extract_audio_to_wav(input_media: Path, output_wav: Path) -> None:
    """Convert any video or audio file into 16kHz mono PCM WAV for Whisper."""
    if not input_media.exists():
        raise AudioExtractionError(f"File input tidak ditemukan: {input_media}")

    ffmpeg_bin = find_ffmpeg()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_media),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not output_wav.exists():
        stderr_tail = "\n".join(result.stderr.strip().splitlines()[-10:])
        raise AudioExtractionError(
            f"Gagal mengekstrak audio dari '{input_media.name}'.\nDetail ffmpeg:\n{stderr_tail}"
        )
