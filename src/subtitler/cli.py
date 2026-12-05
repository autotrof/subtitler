from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .audio import AudioExtractionError
from .chunker import chunk_words
from .exporter import export_subtitles, load_word_cache, save_word_cache
from .models import (
    MODEL_ALIASES,
    PRESETS,
    WHISPERCPP_MODEL_ALIASES,
    ChunkConfig,
    SubtitleCue,
    detect_backend,
    resolve_model_repo,
)
from .transcriber import transcribe_media

console = Console()

app = typer.Typer(
    name="subtitler",
    help=(
        "Generator subtitle akurat & pendek untuk macOS Apple Silicon (MLX Whisper).\n\n"
        "Contoh:\n"
        "  subtitler video.mp4\n"
        "  subtitler video.mp4 --preset short\n"
        "  subtitler video.mp4 --lang id --max-words 5 --max-duration 2.5\n"
    ),
    add_completion=False,
    no_args_is_help=True,
)


def _print_presets_table() -> None:
    table = Table(title="Daftar Preset Subtitle")
    table.add_column("Preset", style="cyan bold")
    table.add_column("Baris", justify="right")
    table.add_column("Maks Kata", justify="right")
    table.add_column("Maks Karakter", justify="right")
    table.add_column("Maks Durasi", justify="right")
    table.add_column("Potong Jeda", justify="right")
    table.add_column("Kegunaan")

    descriptions = {
        "short": "Reels / TikTok / Shorts (sangat pendek & dinamis)",
        "editor": "Default Video Editor (Premiere/CapCut/Resolve, mudah diedit)",
        "standard": "YouTube / Dokumenter (maks 2 baris seimbang)",
    }
    for name, cfg in PRESETS.items():
        table.add_row(
            f"{name}{' *' if name == 'editor' else ''}",
            str(cfg.max_lines),
            str(cfg.max_words),
            str(cfg.max_chars),
            f"{cfg.max_duration:.1f}s",
            f"{cfg.pause_threshold:.2f}s",
            descriptions.get(name, ""),
        )
    console.print(table)


def _print_models_table() -> None:
    active_backend = detect_backend()
    table = Table(
        title=f"Daftar Model (Backend aktif di perangkat ini: {active_backend})"
    )
    table.add_column("Alias", style="green bold")
    table.add_column("macOS Apple Silicon (MLX)")
    table.add_column("Linux / Windows (whisper.cpp)")
    table.add_column("Catatan")

    notes = {
        "turbo": "Default terbaik. Cepat & akurat (Inggris + Indonesia).",
        "accurate": "Akurasi ekstra untuk audio bising / logat berat.",
        "english": "Khusus Bahasa Inggris murni.",
        "small": "Ringan (~500 MB RAM), cocok untuk draft cepat.",
    }
    for alias, mlx_repo in MODEL_ALIASES.items():
        cpp_model = WHISPERCPP_MODEL_ALIASES.get(alias, alias)
        table.add_row(
            f"{alias}{' *' if alias == 'turbo' else ''}",
            mlx_repo,
            cpp_model,
            notes.get(alias, ""),
        )
    console.print(table)


def _build_chunk_config(
    preset: str,
    max_words: int | None,
    max_chars: int | None,
    max_duration: float | None,
    pause: float | None,
    lines: int | None,
) -> ChunkConfig:
    preset_key = preset.lower().strip()
    if preset_key not in PRESETS:
        valid = ", ".join(PRESETS.keys())
        raise typer.BadParameter(f"Preset '{preset}' tidak dikenal. Pilihan: {valid}")

    cfg = replace(PRESETS[preset_key])
    if lines is not None:
        cfg.max_lines = lines
    if max_words is not None:
        cfg.max_words = max_words
    if max_chars is not None:
        cfg.max_chars = max_chars
        if cfg.max_lines == 1:
            cfg.max_chars_per_line = max_chars
        else:
            cfg.max_chars_per_line = max(16, (max_chars + 1) // cfg.max_lines)
    elif lines is not None and lines > 1 and preset_key != "standard":
        cfg.max_chars = cfg.max_chars_per_line * lines
    if max_duration is not None:
        cfg.max_duration = max_duration
    if pause is not None:
        cfg.pause_threshold = pause
    return cfg


def _cache_matches_source(
    cache_meta: dict,
    media_path: Path,
    model_repo: str,
    lang: str,
    prompt: str | None,
) -> bool:
    try:
        stat = media_path.stat()
    except OSError:
        return False

    if cache_meta.get("source_size") != stat.st_size:
        return False
    if abs(float(cache_meta.get("source_mtime", 0.0)) - stat.st_mtime) > 1.0:
        return False
    if cache_meta.get("model_repo") != model_repo:
        return False
    requested_lang = lang.lower().strip()
    cached_req_lang = str(cache_meta.get("requested_language", "")).lower().strip()
    if requested_lang != "auto" and cached_req_lang not in (requested_lang, ""):
        if str(cache_meta.get("detected_language", "")).lower() != requested_lang:
            return False
    if (prompt or "") != str(cache_meta.get("initial_prompt") or ""):
        return False
    return True


def _print_summary(
    cues: list[SubtitleCue],
    output_path: Path,
    language: str,
    elapsed: float,
    used_cache: bool,
    backend: str = "mlx",
) -> None:
    if not cues:
        console.print(
            "[yellow]⚠ Tidak ada suara percakapan yang terdeteksi pada file ini.[/yellow]"
        )
        return

    durations = [c.duration for c in cues]
    word_counts = [len(c.words) for c in cues]
    avg_dur = sum(durations) / len(durations)
    max_dur = max(durations)
    avg_words = sum(word_counts) / len(word_counts)

    mode_str = (
        "Cache Instan ⚡"
        if used_cache
        else f"Transcribe [{backend}] ({elapsed:.1f}s)"
    )
    summary = (
        f"[bold green]✓ Selesai![/bold green] Output: [bold]{output_path}[/bold]\n"
        f"• Mode      : {mode_str} | Bahasa: [cyan]{language}[/cyan]\n"
        f"• Total blok: [bold]{len(cues)}[/bold] subtitle\n"
        f"• Durasi    : rata-rata [bold]{avg_dur:.2f}s[/bold] | maks [bold]{max_dur:.2f}s[/bold]\n"
        f"• Panjang   : rata-rata [bold]{avg_words:.1f}[/bold] kata/subtitle"
    )
    console.print(Panel(summary, expand=False, border_style="green"))


def _process_single_file(
    input_path: Path,
    output_opt: Path | None,
    fmt: str,
    cfg: ChunkConfig,
    model: str,
    lang: str,
    prompt: str | None,
    force: bool,
    save_cache: bool,
    verbose: bool,
    preview: int,
) -> None:
    if not input_path.exists():
        console.print(f"[red]✗ File tidak ditemukan:[/red] {input_path}")
        raise typer.Exit(code=1)

    t0 = time.perf_counter()
    backend = detect_backend()
    model_repo = resolve_model_repo(model, backend=backend)
    is_json_input = input_path.name.endswith(".json")

    if is_json_input:
        words, meta = load_word_cache(input_path)
        detected_lang = str(meta.get("detected_language", lang))
        used_cache = True
        stem_name = input_path.name.removesuffix(".words.json").removesuffix(".json")
        default_out = input_path.with_name(f"{stem_name}.{fmt}")
    else:
        cache_path = input_path.with_name(f"{input_path.stem}.words.json")
        default_out = input_path.with_suffix(f".{fmt}")
        used_cache = False

        if cache_path.exists() and not force:
            try:
                cached_words, meta = load_word_cache(cache_path)
                if _cache_matches_source(meta, input_path, model_repo, lang, prompt):
                    words = cached_words
                    detected_lang = str(meta.get("detected_language", lang))
                    used_cache = True
                    console.print(
                        f"[cyan]⚡ Memakai cache kata [bold]{cache_path.name}[/bold] "
                        f"(gunakan --force untuk transkripsi ulang)[/cyan]"
                    )
            except Exception:
                used_cache = False

        if not used_cache:
            console.print(
                f"[bold blue]🎙 Memproses:[/bold blue] {input_path.name} "
                f"[dim](backend: {backend}, model: {model_repo}, bahasa: {lang})[/dim]"
            )
            console.print(
                "[dim]Catatan: Saat pertama kali memakai model baru, model akan diunduh otomatis secara lokal.[/dim]"
            )
            try:
                res = transcribe_media(
                    media_path=input_path,
                    model=model,
                    language=lang,
                    initial_prompt=prompt,
                    verbose=verbose,
                )
            except AudioExtractionError as exc:
                console.print(f"[red]✗ Error Audio:[/red] {exc}")
                raise typer.Exit(code=1) from exc

            words = res.words
            detected_lang = res.language

            if save_cache and words:
                stat = input_path.stat()
                save_word_cache(
                    cache_path=cache_path,
                    words=words,
                    metadata={
                        "source_file": input_path.name,
                        "source_size": stat.st_size,
                        "source_mtime": stat.st_mtime,
                        "model_repo": model_repo,
                        "requested_language": lang,
                        "detected_language": detected_lang,
                        "initial_prompt": prompt or "",
                    },
                )

    out_path = output_opt if output_opt is not None else default_out
    cues = chunk_words(words, cfg)
    export_subtitles(cues, out_path, fmt)
    elapsed = time.perf_counter() - t0

    _print_summary(cues, out_path, detected_lang, elapsed, used_cache, backend=backend)

    if preview > 0 and cues:
        preview_table = Table(title=f"Preview {min(preview, len(cues))} Subtitle Pertama")
        preview_table.add_column("#", justify="right", style="dim")
        preview_table.add_column("Waktu", style="cyan")
        preview_table.add_column("Durasi", justify="right")
        preview_table.add_column("Teks")
        for cue in cues[:preview]:
            preview_table.add_row(
                str(cue.index),
                f"{cue.start:6.2f}s -> {cue.end:6.2f}s",
                f"{cue.duration:.2f}s",
                cue.text,
            )
        console.print(preview_table)


@app.command()
def main(
    files: Annotated[
        Optional[list[Path]],
        typer.Argument(
            help="File video/audio (.mp4, .mov, .mp3, .wav, dll.) atau file cache (.words.json).",
        ),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option(
            "-o",
            "--output",
            help="Lokasi file subtitle output (hanya saat memproses 1 file).",
        ),
    ] = None,
    preset: Annotated[
        str,
        typer.Option(
            "-p",
            "--preset",
            help="Preset panjang subtitle: 'short' (1-3 kata), 'editor' (4-6 kata, default), atau 'standard' (2 baris).",
        ),
    ] = "editor",
    lang: Annotated[
        str,
        typer.Option(
            "-l",
            "--lang",
            help="Kode bahasa audio: 'en' (Inggris, default), 'id' (Indonesia), atau 'auto' (deteksi otomatis).",
        ),
    ] = "en",
    model: Annotated[
        str,
        typer.Option(
            "-m",
            "--model",
            help="Model MLX: 'turbo' (default), 'accurate' (large-v3 4-bit), 'english', 'small', atau repo HuggingFace.",
        ),
    ] = "turbo",
    fmt: Annotated[
        str,
        typer.Option(
            "-f",
            "--format",
            help="Format file output: 'srt' (default), 'vtt', atau 'txt'.",
        ),
    ] = "srt",
    max_words: Annotated[
        Optional[int],
        typer.Option(
            "--max-words",
            min=1,
            max=30,
            help="Override batas maksimal kata per subtitle.",
        ),
    ] = None,
    max_chars: Annotated[
        Optional[int],
        typer.Option(
            "--max-chars",
            min=8,
            max=120,
            help="Override batas maksimal karakter per subtitle.",
        ),
    ] = None,
    max_duration: Annotated[
        Optional[float],
        typer.Option(
            "--max-duration",
            min=0.5,
            max=15.0,
            help="Override durasi maksimal per subtitle dalam detik (misal: 2.5).",
        ),
    ] = None,
    pause: Annotated[
        Optional[float],
        typer.Option(
            "--pause",
            min=0.1,
            max=3.0,
            help="Potong jadi subtitle baru jika ada jeda bicara >= nilai detik ini (default preset editor: 0.35).",
        ),
    ] = None,
    lines: Annotated[
        Optional[int],
        typer.Option(
            "--lines",
            min=1,
            max=2,
            help="Maksimal baris per subtitle (1 atau 2).",
        ),
    ] = None,
    prompt: Annotated[
        Optional[str],
        typer.Option(
            "--prompt",
            help="Daftar istilah/nama khusus agar ejaan akurat (contoh: 'Antigravity, Next.js, Budi').",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Paksa transkripsi ulang walaupun file cache .words.json sudah ada.",
        ),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Jangan simpan file cache .words.json.",
        ),
    ] = False,
    preview: Annotated[
        int,
        typer.Option(
            "--preview",
            min=0,
            max=50,
            help="Tampilkan preview N baris subtitle pertama di terminal.",
        ),
    ] = 5,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            help="Tampilkan progres detail dari Whisper.",
        ),
    ] = False,
    list_presets: Annotated[
        bool,
        typer.Option(
            "--list-presets",
            help="Tampilkan daftar preset panjang subtitle lalu keluar.",
        ),
    ] = False,
    list_models: Annotated[
        bool,
        typer.Option(
            "--list-models",
            help="Tampilkan daftar pilihan model MLX lalu keluar.",
        ),
    ] = False,
) -> None:
    if list_presets:
        _print_presets_table()
        if not list_models and not files:
            raise typer.Exit()
    if list_models:
        _print_models_table()
        if not files:
            raise typer.Exit()

    if not files:
        console.print("[yellow]Masukkan minimal satu file video/audio. Cek `subtitler --help`.[/yellow]")
        raise typer.Exit(code=1)

    if output is not None and len(files) > 1:
        console.print("[red]✗ Opsi --output (-o) hanya bisa dipakai untuk 1 file input.[/red]")
        raise typer.Exit(code=1)

    cfg = _build_chunk_config(
        preset=preset,
        max_words=max_words,
        max_chars=max_chars,
        max_duration=max_duration,
        pause=pause,
        lines=lines,
    )

    for file_path in files:
        _process_single_file(
            input_path=file_path,
            output_opt=output,
            fmt=fmt.lower().lstrip("."),
            cfg=cfg,
            model=model,
            lang=lang,
            prompt=prompt,
            force=force,
            save_cache=not no_cache,
            verbose=verbose,
            preview=preview,
        )


if __name__ == "__main__":
    app()
