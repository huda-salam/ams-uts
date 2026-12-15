# UTS Analisis Media Sosial (AMS)

Proyek ini berisi pipeline pengumpulan dan pelabelan sentimen komentar YouTube berbahasa Indonesia terkait penggunaan AI di kampus dan tempat kerja (kategori **edukasi/pemanfaatan** dan **dampak/ancaman**), menggunakan:

1. **Crawling & Anonimisasi** ([scripts/01_youtube_crawl.py](scripts/01_youtube_crawl.py)) — Mengambil komentar dari 6 video YouTube, menyaring karakter non-ASCII/emoji/ikon, merapikan newline dan spasi, melakukan deduplikasi, serta menyamarkan data sensitif (`@mention`, nomor HP, email).
2. **Penyiapan Sampel Validasi HITL** ([scripts/02a_siapkan_validasi_sample.py](scripts/02a_siapkan_validasi_sample.py)) — Mengambil 40 komentar acak secara *stratified* (20 `edukasi_pemanfaatan`, 20 `dampak_ancaman`) lalu membaginya ke 4 file di `data/validasi_sample/` (@ 10 komentar) untuk validasi *human-in-the-loop* (skor bulat `1–5`, `3` = netral).
3. **Pelabelan Sentimen LLM** ([scripts/02b_labelling_using_llm.py](scripts/02b_labelling_using_llm.py)) — Melabeli sentimen (`negatif`, `netral`, `positif`) beserta skor bilangan bulat (`1–5`, dengan `3` = netral) menggunakan model LLM (default `nvidia/nemotron-3.5-lightning-30b-a3b`) melalui API NVIDIA NIM, lengkap dengan checkpoint dan pencatatan log.
4. **Evaluasi Agreement Rate & Bias (HITL vs LLM)** ([scripts/02c_evaluasi_agreement.py](scripts/02c_evaluasi_agreement.py)) — Menghitung *exact agreement*, *tolerance ±1 agreement*, *polarity agreement*, MAE, kecenderungan bias skor LLM vs manusia, serta daftar perbedaan kasus ke `log/02c_evaluasi_agreement.log`.

## Struktur Proyek

```text
.
├── .env.example                        # Template konfigurasi environment
├── Makefile                            # Shortcut cek model tersedia (`make avail`)
├── data/                               # Output dataset CSV (mentah anonim & berlabel)
├── log/                                # Log respons LLM & statistik proses
└── scripts/
    ├── 00_cek_available_models.py      # Cek daftar model Nemotron/Llama di NVIDIA NIM
    ├── 01_youtube_crawl.py             # Crawling, filtering, dan anonimisasi komentar
    ├── 02a_siapkan_validasi_sample.py  # Penyiapan 4 file sampel validasi HITL
    ├── 02b_labelling_using_llm.py        # Pelabelan sentimen menggunakan LLM
    └── 02c_evaluasi_agreement.py       # Evaluasi agreement rate & bias HITL vs LLM
```

## Penyiapan Lingkungan Percobaan (`venv`)

### 1. Ubuntu / Linux

Pastikan `python3` dan modul `venv` sudah terpasang:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
```

Buat dan aktifkan virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Windows

Buat virtual environment:

```cmd
python -m venv venv
```

Aktifkan virtual environment sesuai terminal yang digunakan:

- **Command Prompt (CMD):**
  ```cmd
  venv\Scripts\activate.bat
  ```
- **PowerShell:**
  ```powershell
  venv\Scripts\Activate.ps1
  ```
  > Jika muncul error terkait *execution policy* di PowerShell, jalankan perintah berikut sekali saja:
  > ```powershell
  > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  > ```

### 3. Instalasi Dependensi

Setelah virtual environment aktif (ditandai dengan awalan `(venv)` pada prompt terminal), instal paket yang dibutuhkan:

```bash
pip install --upgrade pip
pip install pandas python-dotenv openai youtube-comment-downloader
```

Untuk menonaktifkan virtual environment setelah selesai:

```bash
deactivate
```

## Konfigurasi Environment (`.env`)

Salin file `.env.example` menjadi `.env`:

- **Ubuntu / Linux:** `cp .env.example .env`
- **Windows (CMD):** `copy .env.example .env`
- **Windows (PowerShell):** `Copy-Item .env.example .env`

Sesuaikan isi `.env`:

```env
NVIDIA_API_KEY=nvapi-xxxxx
LIMIT_PER_VIDEO=20
LLM_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
```

## Cara Menjalankan

Pastikan virtual environment sudah aktif, lalu jalankan skrip secara berurutan:

1. **Cek model yang tersedia (opsional):**
   ```bash
   python scripts/00_cek_available_models.py
   ```
2. **Crawling & pembersihan komentar YouTube:**
   ```bash
   python scripts/01_youtube_crawl.py
   ```
   Output: `data/01_dataset_ai_raw_anon.csv` dan `log/01_statistik_crawl.log`.
3. **Penyiapan sampel validasi HITL (4 file @ 10 komentar):**
   ```bash
   python scripts/02a_siapkan_validasi_sample.py
   ```
   Output: `data/validasi_sample/02a_validasi_sample_1.csv` s.d. `02a_validasi_sample_4.csv`.
4. **Pelabelan sentimen dengan LLM:**
   ```bash
   python scripts/02b_labelling_using_llm.py
   ```
   Output: `data/02b_dataset_ai_labeled.csv`, `log/02b_llm_response_log.jsonl`, dan `log/02b_distribusi_sentimen.log`.
5. **Evaluasi agreement rate & analisis bias (setelah `human_score` pada sampel diisi):**
   ```bash
   python scripts/02c_evaluasi_agreement.py
   ```
   Output: `log/02c_evaluasi_agreement.log`.
