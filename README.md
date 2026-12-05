# Subtitler (macOS Apple Silicon CLI)

CLI sederhana untuk membuat subtitle (`.srt`, `.vtt`, `.txt`) dari video atau audio dengan **akurasi tinggi** dan **potongan pendek yang mudah diedit** (tidak ada lagi blok subtitle 5–10 detik).

Dioptimalkan khusus untuk **Apple Silicon (M1/M2/M3/M4)** menggunakan `mlx-whisper`.

## Fitur Utama
- **Word-Level Smart Chunker**: Mengambil timestamp per kata lalu memotong otomatis berdasarkan batas kata, karakter, durasi maksimal, tanda baca, dan jeda bicara (*pause*).
- **Anti Kata Gantung**: Menghindari pemotongan ganggung di akhir baris (seperti `to`, `the`, `and`, `yang`, `di`, `untuk`).
- **Cache Instan (`.words.json`)**: Hasil per-kata disimpan otomatis. Jika ingin mengubah gaya/panjang subtitle (misal dari 6 kata menjadi 3 kata), proses ulang selesai dalam **< 0.1 detik** tanpa transkripsi ulang.
- **Siap Bahasa Inggris & Indonesia**: Default Bahasa Inggris (`--lang en`), tinggal tambah `--lang id` untuk Bahasa Indonesia atau `--lang auto` untuk deteksi otomatis.

---

## Cara Pakai Cepat

Jalankan dari folder project menggunakan `uv run` (atau pasang global dengan `uv tool install -e .` agar perintah `subtitler` bisa dipanggil dari folder mana pun):

```bash
# 1. Default (Bahasa Inggris, preset 'editor': maks 6 kata / ~2.8 detik / 1 baris)
uv run subtitler video.mp4

# 2. Gaya Reels / TikTok / Shorts (1–3 kata, maks ~1.8 detik)
uv run subtitler video.mp4 --preset short

# 3. Bahasa Indonesia
uv run subtitler video.mp4 --lang id

# 4. Atur panjang suka-suka (otomatis instan jika sudah pernah ditranskripsi!)
uv run subtitler video.mp4 --max-words 4 --max-duration 2.2 --max-chars 32

# 5. Tambah petunjuk ejaan nama brand / istilah teknis
uv run subtitler video.mp4 --prompt "Cloudflare, Kubernetes, Antigravity"

# 6. Pakai model full Large-v3 4-bit untuk audio bising / logat berat
uv run subtitler video.mp4 --model accurate
```

### Pasang sebagai Perintah Global di Terminal (Opsional)
Agar bisa langsung mengetik `subtitler video.mp4` dari folder mana saja di Mac:
```bash
uv tool install -e /Users/user/Desktop/subtitler
```

---

## Daftar Preset (`subtitler --list-presets`)

| Preset | Baris | Maks Kata | Maks Karakter | Maks Durasi | Kegunaan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `short` | 1 | 3 | 22 | 1.8s | Reels, TikTok, Shorts dinamis |
| `editor` *(default)* | 1 | 6 | 38 | 2.8s | Paling fleksibel diedit di Premiere / Resolve / CapCut |
| `standard` | 2 | 12 | 78 | 4.0s | Gaya YouTube / dokumenter 2 baris seimbang |

## Daftar Model (`subtitler --list-models`)

| Alias | Repo HuggingFace | Kebutuhan RAM | Kegunaan |
| :--- | :--- | :---: | :--- |
| `turbo` *(default)* | `mlx-community/whisper-large-v3-turbo` | ~1.5 GB | Cepat & sangat akurat (Inggris & Indonesia) |
| `accurate` | `mlx-community/whisper-large-v3-mlx-4bit` | ~1.1 GB | Akurasi ekstra untuk audio agak bising |
| `english` | `mlx-community/distil-whisper-large-v3` | ~1.5 GB | Khusus Bahasa Inggris murni, sangat cepat |
| `small` | `mlx-community/whisper-small-mlx` | ~0.5 GB | Draft cepat |
