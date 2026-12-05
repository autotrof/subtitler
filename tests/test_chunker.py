from __future__ import annotations

from types import SimpleNamespace

from subtitler.chunker import chunk_words, sanitize_words
from subtitler.exporter import render_srt, render_vtt
from subtitler.models import PRESETS, ChunkConfig, WordTiming, resolve_model_repo
from subtitler.transcriber import _merge_whispercpp_tokens


def test_stretched_first_word_clamped() -> None:
    # Simulasi bug klasik Whisper: musik intro 4 detik membuat kata pertama tertarik dari 0.0s ke 4.4s
    raw = [
        WordTiming("Hello", 0.0, 4.4),
        WordTiming("everyone,", 4.45, 4.95),
        WordTiming("welcome!", 5.0, 5.5),
    ]
    cleaned = sanitize_words(raw)
    assert cleaned[0].start > 3.8
    assert cleaned[0].end == 4.4


def test_editor_preset_never_exceeds_max_duration_or_words() -> None:
    # 20 kata sambung-menyambung selama 10 detik tanpa titik
    words = [
        WordTiming(f"word{i}", i * 0.45, (i + 1) * 0.42)
        for i in range(20)
    ]
    cfg = PRESETS["editor"]
    cues = chunk_words(words, cfg)

    assert len(cues) >= 4
    for cue in cues:
        assert len(cue.words) <= cfg.max_words
        assert cue.duration <= cfg.max_duration + 0.15
        assert "\n" not in cue.text

    # Pastikan tidak ada overlap antar subtitle di timeline NLE
    for prev_cue, next_cue in zip(cues, cues[1:]):
        assert prev_cue.end <= next_cue.start


def test_pause_and_punctuation_splits() -> None:
    words = [
        WordTiming("First", 0.0, 0.3),
        WordTiming("sentence.", 0.32, 0.75),
        WordTiming("After", 0.80, 1.05),
        WordTiming("pause", 1.08, 1.40),
        # Jeda 0.6 detik (>= 0.35s)
        WordTiming("new", 2.00, 2.20),
        WordTiming("block", 2.22, 2.55),
    ]
    cues = chunk_words(words, PRESETS["editor"])
    assert [c.text for c in cues] == [
        "First sentence.",
        "After pause",
        "new block",
    ]


def test_weak_end_word_avoidance_english_and_indonesian() -> None:
    # 'to' dan 'the' tidak boleh menggantung di ujung baris pertama
    en_words = [
        WordTiming("We", 0.0, 0.2),
        WordTiming("are", 0.22, 0.4),
        WordTiming("going", 0.42, 0.7),
        WordTiming("to", 0.72, 0.85),
        WordTiming("the", 0.86, 1.0),
        WordTiming("market", 1.02, 1.4),
        WordTiming("today.", 1.42, 1.8),
    ]
    cfg = ChunkConfig(max_words=5, max_chars=40, max_duration=3.0)
    en_cues = chunk_words(en_words, cfg)
    assert en_cues[0].text == "We are going"
    assert en_cues[1].text == "to the market today."

    # Bahasa Indonesia: 'yang' tidak menggantung di akhir subtitle pertama
    id_words = [
        WordTiming("Ini", 0.0, 0.2),
        WordTiming("adalah", 0.22, 0.5),
        WordTiming("aplikasi", 0.52, 0.9),
        WordTiming("subtitle", 0.92, 1.3),
        WordTiming("yang", 1.32, 1.5),
        WordTiming("sangat", 1.52, 1.8),
        WordTiming("akurat.", 1.82, 2.2),
    ]
    id_cues = chunk_words(id_words, cfg)
    assert id_cues[0].text == "Ini adalah aplikasi subtitle"
    assert id_cues[1].text == "yang sangat akurat."


def test_srt_and_vtt_formatting() -> None:
    words = [
        WordTiming("Short", 1.0, 1.3),
        WordTiming("subtitle.", 1.32, 1.8),
    ]
    cues = chunk_words(words, PRESETS["editor"])
    srt = render_srt(cues)
    vtt = render_vtt(cues)

    assert "00:00:01,000 --> 00:00:01,880" in srt
    assert "Short subtitle." in srt
    assert vtt.startswith("WEBVTT\n\n1\n00:00:01.000 --> 00:00:01.880")


def test_comma_tag_question_not_stranded() -> None:
    words = [
        WordTiming("further", 44.12, 44.40),
        WordTiming("away", 44.42, 44.65),
        WordTiming("from", 44.67, 44.85),
        WordTiming("each", 44.87, 45.05),
        WordTiming("other,", 45.07, 45.32),
        WordTiming("right?", 45.36, 45.44),
        WordTiming("It's", 45.48, 45.75),
        WordTiming("expanding.", 45.78, 46.30),
    ]
    cues = chunk_words(words, PRESETS["editor"])
    assert cues[0].text == "further away from each other, right?"
    assert cues[1].text == "It's expanding."


def test_whispercpp_subword_token_merging_and_model_aliases() -> None:
    segs = [
        SimpleNamespace(text=" The", t0=0, t1=20, probability=0.95),
        SimpleNamespace(text=" expan", t0=22, t1=45, probability=0.90),
        SimpleNamespace(text="sion", t0=45, t1=70, probability=0.88),
        SimpleNamespace(text=",", t0=70, t1=75, probability=0.92),
        SimpleNamespace(text="[_BEG_]", t0=0, t1=0, probability=1.0),
        SimpleNamespace(text=" works", t0=80, t1=120, probability=0.97),
        SimpleNamespace(text=".", t0=120, t1=125, probability=0.99),
    ]
    merged = _merge_whispercpp_tokens(segs)
    assert [(w.word, w.start, w.end) for w in merged] == [
        ("The", 0.0, 0.2),
        ("expansion,", 0.22, 0.75),
        ("works.", 0.8, 1.25),
    ]
    assert resolve_model_repo("turbo", backend="mlx") == "mlx-community/whisper-large-v3-turbo"
    assert resolve_model_repo("turbo", backend="whispercpp") == "large-v3-turbo"
