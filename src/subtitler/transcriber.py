from __future__ import annotations

import inspect
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audio import extract_audio_to_wav
from .models import WordTiming, resolve_model_repo


@dataclass(slots=True)
class TranscriptionResult:
    words: list[WordTiming]
    language: str
    model_repo: str
    duration_seconds: float


def _extract_words_from_whisper_result(result: dict[str, Any]) -> list[WordTiming]:
    words: list[WordTiming] = []
    segments = result.get("segments") or []

    for seg in segments:
        # Abaikan segmen hening yang kemungkinan besar halusinasi
        no_speech_prob = float(seg.get("no_speech_prob", 0.0) or 0.0)
        avg_logprob = float(seg.get("avg_logprob", 0.0) or 0.0)
        if no_speech_prob > 0.85 and avg_logprob < -1.0:
            continue

        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                text = str(w.get("word", "")).strip()
                if not text:
                    continue
                words.append(
                    WordTiming(
                        word=text,
                        start=float(w.get("start", seg.get("start", 0.0))),
                        end=float(w.get("end", seg.get("end", 0.0))),
                        probability=float(w.get("probability", 1.0)),
                    )
                )
        else:
            # Fallback jika ada segmen tanpa word-level detail
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            tokens = seg_text.split()
            seg_start = float(seg.get("start", 0.0))
            seg_end = max(seg_start + 0.1, float(seg.get("end", seg_start + 0.1)))
            step = (seg_end - seg_start) / len(tokens)
            for idx, tok in enumerate(tokens):
                words.append(
                    WordTiming(
                        word=tok,
                        start=seg_start + idx * step,
                        end=seg_start + (idx + 1) * step,
                        probability=1.0,
                    )
                )

    return words


def transcribe_media(
    media_path: Path,
    model: str = "turbo",
    language: str | None = "en",
    initial_prompt: str | None = None,
    condition_on_previous_text: bool = False,
    verbose: bool = False,
) -> TranscriptionResult:
    """
    Ekstrak audio 16kHz mono dengan ffmpeg lalu jalankan mlx-whisper
    dengan word_timestamps=True di Apple Silicon GPU/Unified Memory.
    """
    import mlx_whisper

    model_repo = resolve_model_repo(model)
    lang_arg = None if (not language or language.lower() == "auto") else language.lower()

    with tempfile.TemporaryDirectory(prefix="subtitler_") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio_16k.wav"
        extract_audio_to_wav(media_path, wav_path)

        style_seed = (
            "Halo, selamat datang. Mari kita bahas dengan jelas."
            if lang_arg == "id"
            else "Hello, welcome back. Let's discuss this clearly."
        )
        combined_prompt = (
            f"{style_seed} {initial_prompt.strip()}" if initial_prompt else style_seed
        )

        sig = inspect.signature(mlx_whisper.transcribe)
        kwargs: dict[str, Any] = {
            "path_or_hf_repo": model_repo,
            "verbose": verbose,
            "word_timestamps": True,
            "condition_on_previous_text": condition_on_previous_text,
            "initial_prompt": combined_prompt,
        }
        if lang_arg is not None:
            kwargs["language"] = lang_arg
        if "hallucination_silence_threshold" in sig.parameters:
            kwargs["hallucination_silence_threshold"] = 1.5

        raw_result = mlx_whisper.transcribe(str(wav_path), **kwargs)

    words = _extract_words_from_whisper_result(raw_result)
    detected_lang = str(raw_result.get("language") or lang_arg or "unknown")
    duration = words[-1].end if words else 0.0

    return TranscriptionResult(
        words=words,
        language=detected_lang,
        model_repo=model_repo,
        duration_seconds=duration,
    )
