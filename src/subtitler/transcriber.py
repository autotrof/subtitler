from __future__ import annotations

import inspect
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audio import extract_audio_to_wav
from .models import WordTiming, detect_backend, resolve_model_repo


@dataclass(slots=True)
class TranscriptionResult:
    words: list[WordTiming]
    language: str
    model_repo: str
    duration_seconds: float
    backend: str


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


def _merge_whispercpp_tokens(segments: list[Any]) -> list[WordTiming]:
    """
    Gabungkan token sub-kata dari pywhispercpp (token_timestamps=True, max_len=1)
    menjadi daftar kata utuh dengan timestamp detik (t0/t1 dalam centiseconds).
    """
    words: list[WordTiming] = []
    for seg in segments:
        raw_text = str(getattr(seg, "text", ""))
        stripped = raw_text.strip()
        if not stripped:
            continue
        # Abaikan token spesial whisper.cpp seperti [_BEG_], [_TT_123], [BLANK_AUDIO]
        if stripped.startswith("[") and stripped.endswith("]"):
            continue

        start_sec = max(0.0, float(getattr(seg, "t0", 0)) / 100.0)
        end_sec = max(start_sec, float(getattr(seg, "t1", 0)) / 100.0)
        prob = float(getattr(seg, "probability", 1.0) or 1.0)

        starts_new_word = (
            not words
            or raw_text.startswith((" ", "\t", "\n"))
            or words[-1].word.endswith(("-", "/"))
        )
        if starts_new_word:
            words.append(
                WordTiming(
                    word=stripped,
                    start=start_sec,
                    end=end_sec,
                    probability=prob,
                )
            )
        else:
            words[-1].word = f"{words[-1].word}{stripped}"
            words[-1].end = max(words[-1].end, end_sec)
            words[-1].probability = min(words[-1].probability, prob)

    return words


def _build_style_prompt(lang_arg: str | None, initial_prompt: str | None) -> str:
    style_seed = (
        "Halo, selamat datang. Mari kita bahas dengan jelas."
        if lang_arg == "id"
        else "Hello, welcome back. Let's discuss this clearly."
    )
    return f"{style_seed} {initial_prompt.strip()}" if initial_prompt else style_seed


def _transcribe_mlx(
    wav_path: Path,
    model_repo: str,
    lang_arg: str | None,
    combined_prompt: str,
    condition_on_previous_text: bool,
    verbose: bool,
) -> tuple[list[WordTiming], str]:
    import mlx_whisper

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
    return words, detected_lang


def _transcribe_whispercpp(
    wav_path: Path,
    model_name: str,
    lang_arg: str | None,
    combined_prompt: str,
    verbose: bool,
) -> tuple[list[WordTiming], str]:
    from pywhispercpp.model import Model

    n_threads = max(1, min(8, os.cpu_count() or 4))
    cpp_model = Model(
        model_name,
        n_threads=n_threads,
        print_realtime=verbose,
        print_progress=verbose,
        redirect_whispercpp_logs_to=None if verbose else os.devnull,
    )

    kwargs: dict[str, Any] = {
        "token_timestamps": True,
        "max_len": 1,
        "initial_prompt": combined_prompt,
    }
    if lang_arg is not None:
        kwargs["language"] = lang_arg

    segments = cpp_model.transcribe(str(wav_path), **kwargs)
    words = _merge_whispercpp_tokens(segments)
    detected_lang = lang_arg or "auto"
    return words, detected_lang


def transcribe_media(
    media_path: Path,
    model: str = "turbo",
    language: str | None = "en",
    initial_prompt: str | None = None,
    condition_on_previous_text: bool = False,
    verbose: bool = False,
) -> TranscriptionResult:
    """
    Ekstrak audio 16kHz mono dengan ffmpeg lalu transkripsi dengan word-level timestamps:
    - macOS Apple Silicon: mlx-whisper (GPU/Metal)
    - Linux / Windows / Intel Mac: pywhispercpp (whisper.cpp)
    """
    backend = detect_backend()
    model_repo = resolve_model_repo(model, backend=backend)
    lang_arg = None if (not language or language.lower() == "auto") else language.lower()
    combined_prompt = _build_style_prompt(lang_arg, initial_prompt)

    with tempfile.TemporaryDirectory(prefix="subtitler_") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio_16k.wav"
        extract_audio_to_wav(media_path, wav_path)

        if backend == "mlx":
            words, detected_lang = _transcribe_mlx(
                wav_path=wav_path,
                model_repo=model_repo,
                lang_arg=lang_arg,
                combined_prompt=combined_prompt,
                condition_on_previous_text=condition_on_previous_text,
                verbose=verbose,
            )
        else:
            words, detected_lang = _transcribe_whispercpp(
                wav_path=wav_path,
                model_name=model_repo,
                lang_arg=lang_arg,
                combined_prompt=combined_prompt,
                verbose=verbose,
            )

    duration = words[-1].end if words else 0.0
    return TranscriptionResult(
        words=words,
        language=detected_lang,
        model_repo=model_repo,
        duration_seconds=duration,
        backend=backend,
    )
