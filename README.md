# Subtitler (Cross-Platform CLI)

CLI sederhana untuk membuat subtitle (`.srt`, `.vtt`, `.txt`) dari video atau audio dengan **akurasi tinggi** dan **potongan pendek yang mudah diedit** (tidak ada lagi blok subtitle 5–10 detik).

Otomatis memilih engine terbaik di tiap platform:
- **macOS Apple Silicon (M1–M4):** `mlx-whisper` (akselerasi GPU Metal)
- **Linux (x64, ARM64) & Windows (x64, ARM64):** `pywhispercpp` (`whisper.cpp` C++)

> **Prasyarat:** Pastikan `ffmpeg` sudah terpasang di sistem (`brew install ffmpeg` di macOS, `sudo apt install ffmpeg` di Linux, atau `winget install Gyan.FFmpeg` di Windows).

---

## Fitur Utama
- **Word-Level Smart Chunker**: Mengambil timestamp per kata lalu memotong otomatis berdasarkan batas kata, karakter, durasi maksimal, tanda baca, dan jeda bicara (*pause*).
- **Anti Kata Gantung**: Menghindari pemotongan gantung di akhir baris (seperti `to`, `the`, `and`, `yang`, `di`, `untuk`).
- **Cache Instan (`.words.json`)**: Hasil per-kata disimpan otomatis. Jika ingin mengubah gaya/panjang subtitle (misal dari 6 kata menjadi 3 kata), proses ulang selesai dalam **< 0.1 detik** tanpa transkripsi ulang.
- **Siap Bahasa Inggris & Indonesia**: Default Bahasa Inggris (`--lang en`), tinggal tambah `--lang id` untuk Bahasa Indonesia atau `--lang auto` untuk deteksi otomatis.

---

## Cara Pakai Cepat

### 1. Download Binary Siap Pakai (GitHub Releases)
Unduh file sesuai OS & arsitektur dari halaman **Releases** (`macos-arm64`, `linux-x64`, `linux-arm64`, `windows-x64`, `windows-arm64`), ekstrak, lalu jalankan langsung:

```bash
# Default (Bahasa Inggris, preset 'editor': maks 6 kata / ~2.8 detik / 1 baris)
./subtitler video.mp4

# Gaya Reels / TikTok / Shorts (1–3 kata, maks ~1.8 detik)
./subtitler video.mp4 --preset short

# Bahasa Indonesia
./subtitler video.mp4 --lang id

# Atur panjang suka-suka (otomatis instan jika sudah pernah ditranskripsi!)
./subtitler video.mp4 --max-words 4 --max-duration 2.2 --max-chars 32

# Tambah petunjuk ejaan nama brand / istilah teknis
./subtitler video.mp4 --prompt "Cloudflare, Kubernetes, Antigravity"

# Pakai model akurasi ekstra
./subtitler video.mp4 --model accurate
```

### 2. Jalankan dari Source (`uv`)
```bash
uv run subtitler video.mp4
# atau pasang sebagai perintah global:
uv tool install -e .
```

---

## Daftar Preset (`subtitler --list-presets`)

| Preset | Baris | Maks Kata | Maks Karakter | Maks Durasi | Kegunaan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `short` | 1 | 3 | 22 | 1.8s | Reels, TikTok, Shorts dinamis |
| `editor` *(default)* | 1 | 6 | 38 | 2.8s | Paling fleksibel diedit di Premiere / Resolve / CapCut |
| `standard` | 2 | 12 | 78 | 4.0s | Gaya YouTube / dokumenter 2 baris seimbang |

## Daftar Model (`subtitler --list-models`)

| Alias | macOS Apple Silicon (MLX) | Linux / Windows (`whisper.cpp`) | Kegunaan |
| :--- | :--- | :--- | :--- |
| `turbo` *(default)* | `mlx-community/whisper-large-v3-turbo` | `large-v3-turbo` | Cepat & sangat akurat (Inggris + Indonesia) |
| `accurate` | `mlx-community/whisper-large-v3-mlx-4bit` | `large-v3-q5_0` | Akurasi ekstra untuk audio agak bising |
| `english` | `mlx-community/distil-whisper-large-v3` | `medium.en` | Khusus Bahasa Inggris murni |
| `small` | `mlx-community/whisper-small-mlx` | `small` | Ringan (~500 MB RAM), draft cepat |
