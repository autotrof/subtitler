from __future__ import annotations

import re
from dataclasses import replace

from .models import ChunkConfig, SubtitleCue, WordTiming

STRONG_PUNCT = (".", "?", "!")
SOFT_PUNCT = (",", ";", ":", "—", "–")

# Kata gantung (preposisi, artikel, konjungsi) dalam Bahasa Inggris & Indonesia
# yang sebaiknya tidak diletakkan sendirian di ujung akhir baris subtitle.
WEAK_END_WORDS: frozenset[str] = frozenset(
    {
        # English
        "a",
        "an",
        "the",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "into",
        "onto",
        "and",
        "or",
        "but",
        "so",
        "if",
        "as",
        "because",
        "while",
        "that",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "must",
        "my",
        "your",
        "our",
        "their",
        "his",
        "her",
        "its",
        "this",
        "these",
        "those",
        "i",
        "we",
        "you",
        "they",
        "he",
        "she",
        "not",
        "no",
        "very",
        # Bahasa Indonesia
        "di",
        "ke",
        "dari",
        "yang",
        "dan",
        "atau",
        "tapi",
        "tetapi",
        "namun",
        "karena",
        "sebab",
        "untuk",
        "buat",
        "bagi",
        "dengan",
        "tanpa",
        "pada",
        "dalam",
        "sebuah",
        "seekor",
        "seorang",
        "para",
        "sang",
        "si",
        "akan",
        "sudah",
        "telah",
        "sedang",
        "belum",
        "tidak",
        "tak",
        "bukan",
        "enggak",
        "gak",
        "ga",
        "jangan",
        "bisa",
        "dapat",
        "harus",
        "kalau",
        "jika",
        "bila",
        "saat",
        "ketika",
    }
)


def _clean_token(raw_word: str) -> str:
    return re.sub(r"\s+", " ", raw_word).strip()


def _bare_lower(word: str) -> str:
    return word.strip().strip("\"'([{}]) .,?!;:—–").lower()


def _has_trailing_punct(word: str, puncts: tuple[str, ...]) -> bool:
    stripped = word.rstrip("\"' )]}")
    return stripped.endswith(puncts)


def sanitize_words(raw_words: list[WordTiming]) -> list[WordTiming]:
    """
    Rapikan daftar kata dari Whisper:
    - Bersihkan spasi berlebih dan kata kosong.
    - Pastikan waktu start/end monotonik dan tidak mundur.
    - Pangkas 'stretched start' (masalah klasik Whisper di mana kata pertama
      setelah hening ditarik mundur beberapa detik ke belakang).
    """
    cleaned: list[WordTiming] = []
    for item in raw_words:
        text = _clean_token(item.word)
        if not text:
            continue
        start = max(0.0, float(item.start))
        end = max(start, float(item.end))

        # Jika satu kata berdurasi tidak wajar (>1.25s), biasanya start-nya
        # tertarik ke bagian hening sebelumnya. Pangkas ke durasi bicara wajar.
        alpha_len = max(1, len(_bare_lower(text)))
        max_reasonable_span = max(1.25, min(2.0, 0.14 * alpha_len))
        if (end - start) > max_reasonable_span:
            natural_span = min(0.75, max(0.32, 0.075 * alpha_len))
            start = max(start, end - natural_span)

        if cleaned and start < cleaned[-1].end:
            start = cleaned[-1].end
            end = max(start, end)

        cleaned.append(
            WordTiming(
                word=text,
                start=start,
                end=end,
                probability=item.probability,
            )
        )
    return cleaned


def _joined_text(words: list[WordTiming]) -> str:
    return " ".join(w.word for w in words)


def _wrap_lines(words: list[WordTiming], max_lines: int, max_chars_per_line: int) -> str:
    flat = _joined_text(words)
    if max_lines <= 1 or len(flat) <= max_chars_per_line or len(words) <= 1:
        return flat

    # Cari titik potong 2 baris paling seimbang
    best_idx = 1
    best_score = float("inf")
    for split_idx in range(1, len(words)):
        line1 = _joined_text(words[:split_idx])
        line2 = _joined_text(words[split_idx:])
        penalty = abs(len(line1) - len(line2))
        if len(line1) > max_chars_per_line:
            penalty += (len(line1) - max_chars_per_line) * 4
        if len(line2) > max_chars_per_line:
            penalty += (len(line2) - max_chars_per_line) * 4
        # Hindari memutus tepat setelah kata gantung jika ada opsi lain
        last_w1 = words[split_idx - 1].word
        if not _has_trailing_punct(last_w1, STRONG_PUNCT + SOFT_PUNCT) and (
            _bare_lower(last_w1) in WEAK_END_WORDS
        ):
            penalty += 6
        if penalty < best_score:
            best_score = penalty
            best_idx = split_idx

    return f"{_joined_text(words[:best_idx])}\n{_joined_text(words[best_idx:])}"


def _is_natural_boundary_after(
    words: list[WordTiming], idx: int, pause_threshold: float
) -> bool:
    if idx >= len(words) - 1:
        return True
    cur = words[idx]
    nxt = words[idx + 1]
    if _has_trailing_punct(cur.word, STRONG_PUNCT):
        return True
    if (nxt.start - cur.end) >= pause_threshold:
        return True
    return False


def chunk_words(raw_words: list[WordTiming], config: ChunkConfig) -> list[SubtitleCue]:
    """
    Pecah daftar kata ber-timestamp menjadi blok subtitle pendek yang fleksibel:
    - Tidak pernah melebihi max_words / max_chars / max_duration (kecuali 1 kata panjang).
    - Otomatis memotong saat ada jeda napas (>= pause_threshold) atau tanda baca kalimat.
    - Mencegah kata gantung ('to', 'the', 'yang', 'di') di ujung baris & mencegah 1 kata yatim.
    """
    words = sanitize_words(raw_words)
    if not words:
        return []

    groups: list[list[WordTiming]] = []
    i = 0
    n = len(words)

    while i < n:
        current: list[WordTiming] = [words[i]]
        i += 1

        while i < n:
            prev_word = current[-1]
            cand = words[i]

            # 1. Potong jika kata sebelumnya mengakhiri kalimat (. ? !)
            if _has_trailing_punct(prev_word.word, STRONG_PUNCT):
                break

            # 2. Potong jika ada jeda suara signifikan
            gap = cand.start - prev_word.end
            if gap >= config.pause_threshold:
                break

            # 3. Potong pada tanda baca klausa (, ; : —) jika sudah cukup kata,
            #    KECUALI jika 1 kata berikutnya langsung mengakhiri kalimat/jeda (misal ", right?")
            if (
                _has_trailing_punct(prev_word.word, SOFT_PUNCT)
                and len(current) >= config.comma_split_min_words
            ):
                is_short_tag_ending = _is_natural_boundary_after(
                    words, i, config.pause_threshold
                ) and (len(_joined_text(current + [cand])) <= config.max_chars + 4)
                if not is_short_tag_ending:
                    break

            # 4. Cek batas keras (jumlah kata, karakter, dan durasi)
            trial = current + [cand]
            trial_chars = len(_joined_text(trial))
            trial_duration = cand.end - current[0].start

            exceeds_limit = (
                len(trial) > config.max_words
                or trial_chars > config.max_chars
                or trial_duration > config.max_duration
            )

            if exceeds_limit:
                # Rebalance: cegah 1 kata yatim jika kata kandidat ini langsung diikuti
                # akhir kalimat atau jeda bicara.
                if len(current) >= 3 and _is_natural_boundary_after(
                    words, i, config.pause_threshold
                ):
                    move_back = max(1, len(current) // 2 - 1)
                    next_group_preview = current[-move_back:] + [cand]
                    preview_chars = len(_joined_text(next_group_preview))
                    preview_dur = (
                        next_group_preview[-1].end - next_group_preview[0].start
                    )
                    if (
                        preview_chars <= config.max_chars
                        and preview_dur <= config.max_duration
                    ):
                        current = current[:-move_back]
                        i -= move_back
                        break

                # Hindari mengakhiri subtitle dengan kata gantung ('to', 'the', 'yang', 'di')
                if len(current) >= 3:
                    last_tok = current[-1].word
                    if not _has_trailing_punct(
                        last_tok, STRONG_PUNCT + SOFT_PUNCT
                    ) and (_bare_lower(last_tok) in WEAK_END_WORDS):
                        current.pop()
                        i -= 1
                        # Jika kata kedua dari belakang juga kata gantung (misal 'to the')
                        if len(current) >= 3:
                            second_last = current[-1].word
                            if not _has_trailing_punct(
                                second_last, STRONG_PUNCT + SOFT_PUNCT
                            ) and (_bare_lower(second_last) in WEAK_END_WORDS):
                                current.pop()
                                i -= 1
                break

            current.append(cand)
            i += 1

        groups.append(current)

    # Gabungkan blok 1-kata yang terlalu kilat (< 0.35s di layar) ke tetangganya
    # bila masih muat dan tidak melompati jeda bicara panjang.
    merged_groups: list[list[WordTiming]] = []
    for idx, grp in enumerate(groups):
        if len(grp) == 1 and config.max_words > 1:
            next_start = (
                groups[idx + 1][0].start if idx + 1 < len(groups) else grp[0].end + 1.0
            )
            available_window = next_start - grp[0].start
            if available_window < 0.35 and merged_groups:
                prev_grp = merged_groups[-1]
                gap_prev = grp[0].start - prev_grp[-1].end
                cand_merge = prev_grp + grp
                if (
                    not _has_trailing_punct(prev_grp[-1].word, STRONG_PUNCT)
                    and gap_prev < config.pause_threshold
                    and len(_joined_text(cand_merge)) <= config.max_chars + 6
                    and (cand_merge[-1].end - cand_merge[0].start)
                    <= config.max_duration + 0.35
                ):
                    merged_groups[-1] = cand_merge
                    continue
        merged_groups.append(grp)
    groups = merged_groups

    # Bangun objek SubtitleCue dengan timing yang nyaman di timeline Video Editor
    cues: list[SubtitleCue] = []
    frame_gap = 0.04  # ~1 frame pada 24/25fps agar track NLE tidak tumpang tindih
    tail_pad = 0.08

    for idx, grp in enumerate(groups):
        start = grp[0].start
        raw_end = grp[-1].end + tail_pad
        desired_end = max(raw_end, start + config.min_duration)

        if idx + 1 < len(groups):
            next_start = groups[idx + 1][0].start
            max_allowed_end = next_start - frame_gap
            if max_allowed_end > start + 0.06:
                end = min(desired_end, max_allowed_end)
            else:
                # Jika bicara sangat rapat tanpa jeda, beri celah mikro 20ms bila memungkinkan
                end = min(desired_end, max(start + 0.05, next_start - 0.02))
                end = min(end, next_start)
        else:
            end = desired_end

        end = max(end, start + 0.05)
        text = _wrap_lines(grp, config.max_lines, config.max_chars_per_line)
        cues.append(
            SubtitleCue(
                index=idx + 1,
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                words=[replace(w) for w in grp],
            )
        )

    return cues
