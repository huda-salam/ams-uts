# UTS Analisis Media Sosial (AMS)

Proyek ini berisi pipeline end-to-end analisis sentimen komentar YouTube berbahasa Indonesia terkait pemanfaatan AI generatif di kampus dan tempat kerja (kategori **edukasi/pemanfaatan** dan **dampak/ancaman**), meliputi:

1. **Crawling & Anonimisasi** ([scripts/01_youtube_crawl.py](scripts/01_youtube_crawl.py)) — Mengambil komentar dari 6 video YouTube, menyaring karakter non-ASCII/emoji/ikon, merapikan newline dan spasi, melakukan deduplikasi, serta menyamarkan data sensitif (`@mention`, nomor HP, email).
2. **Validasi Sampel HITL & Pelabelan LLM**
   - [scripts/02a_siapkan_validasi_sample.py](scripts/02a_siapkan_validasi_sample.py) — Mengambil 40 komentar acak secara *stratified* (20 `edukasi_pemanfaatan`, 20 `dampak_ancaman`) lalu membaginya ke 4 file di `data/validasi_sample/` (@ 10 komentar) untuk validasi *human-in-the-loop* (skor bulat `1–5`, `3` = netral).
   - [scripts/02b_labelling_using_llm.py](scripts/02b_labelling_using_llm.py) — Melabeli sentimen (`negatif`, `netral`, `positif`) beserta skor bilangan bulat (`1–5`, dengan `3` = netral) menggunakan model LLM (default `nvidia/nemotron-3.5-lightning-30b-a3b`) melalui API NVIDIA NIM, lengkap dengan checkpoint dan pencatatan log.
   - [scripts/02b2_labelling_using_llm_batch.py](scripts/02b2_labelling_using_llm_batch.py) — Alternatif pelabelan LLM mode *batch* (`LLM_BATCH_SIZE`, default `10` komentar/request) untuk menghemat token *system prompt* dan mempercepat proses, dengan output & checkpoint yang sama.
   - [scripts/02c_evaluasi_agreement.py](scripts/02c_evaluasi_agreement.py) — Menghitung *exact agreement*, *tolerance ±1 agreement*, *polarity agreement*, MAE, kecenderungan bias skor LLM vs manusia, serta daftar perbedaan kasus ke `log/02c_evaluasi_agreement.log`.
3. **Preprocessing Data Teks NLP** ([scripts/03_preprocessing.py](scripts/03_preprocessing.py)) — Pipeline pembersihan teks bertahap: *case folding*, pembersihan noise media sosial/URL/tagar/non-alfabet/karakter berulang, tokenisasi, normalisasi kata tidak baku dengan kamus alay lokal (`01_data/raw/kamus_alay.csv`) & kamus domain, *stopword removal* dengan pengecualian kata negasi, serta *stemming* Bahasa Indonesia (`Sastrawi`).
4. **Split Data, TF-IDF, & Pelatihan Model** ([scripts/04_modeling.py](scripts/04_modeling.py)) — Melakukan *stratified split* 80:20 sebelum TF-IDF untuk mencegah *data leakage*, ekstraksi fitur `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))`, serta melatih 3 model: **Multinomial Naive Bayes**, **SVM (Linear)**, dan **Logistic Regression**.
5. **Evaluasi Model, Error Analysis, & Visualisasi Insight** ([scripts/05_evaluasi.py](scripts/05_evaluasi.py)) — Menghitung metrik performa train/test dan selisih *overfitting*, membuat visualisasi *confusion matrix* 3 model, mengekspor sampel *error analysis* (prediksi benar vs salah), serta membuat grafik distribusi sentimen keseluruhan dan per kategori video.

## Struktur Proyek

```text
.
├── .env.example                        # Template konfigurasi environment
├── Makefile                            # Shortcut cek model tersedia (`make avail`)
├── requirements.txt                    # Daftar seluruh dependensi Python
├── run.py                              # Task runner lintas OS (Windows & Ubuntu/Linux)
├── 01_data/
│   └── raw/kamus_alay.csv              # Kamus slang/alay lokal (offline)
├── data/                               # Seluruh keluaran proses (<nomor>_<proses>_output)
│   ├── 01_crawl_output.csv             # Hasil crawling & anonimisasi
│   ├── 02a_validasi_sample_output/     # 4 file sampel validasi HITL (sample_1..4.csv)
│   ├── 02b_labelling_output.csv        # Hasil pelabelan sentimen LLM
│   ├── 03_preprocessing_output/        # dataset_ai_clean.csv & 10_contoh_preprocessing.csv
│   ├── 04_modeling_output/             # Artefak model baseline (.joblib)
│   ├── 04b_modeling_tuned_output/      # Artefak model tuned (.joblib)
│   ├── 05_evaluasi_output/             # Tabel & grafik evaluasi baseline
│   └── 05b_evaluasi_tuned_output/      # Tabel & grafik evaluasi tuned
├── log/                                # Log respons LLM & statistik tiap proses
└── scripts/
    ├── __init__.py
    ├── config.py                       # Konstanta path & auto-cast konfigurasi dari .env
    ├── 00_cek_available_models.py      # Cek daftar model Nemotron/Llama di NVIDIA NIM
    ├── 01_youtube_crawl.py             # Crawling, filtering, dan anonimisasi komentar
    ├── 02a_siapkan_validasi_sample.py  # Penyiapan 4 file sampel validasi HITL
    ├── 02b_labelling_using_llm.py      # Pelabelan sentimen menggunakan LLM (per baris)
    ├── 02b2_labelling_using_llm_batch.py # Pelabelan sentimen menggunakan LLM (mode batch)
    ├── 02c_evaluasi_agreement.py       # Evaluasi agreement rate & bias HITL vs LLM
    ├── 03_preprocessing.py             # Preprocessing teks NLP
    ├── 04_modeling.py                  # Split data, TF-IDF, & pelatihan 3 model
    └── 05_evaluasi.py                  # Evaluasi performa, error analysis, & visualisasi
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

### 3. Instalasi Library Berdasarkan Tahapan Skrip

Setelah virtual environment aktif (ditandai dengan awalan `(venv)` pada prompt terminal), perbarui `pip` terlebih dahulu:

```bash
pip install --upgrade pip
```

Anda dapat menginstal library **sesuai tahapan skrip yang ingin dijalankan**:

- **Inti Runner & Konfigurasi (`run.py`, `scripts/config.py`):**
  ```bash
  pip install python-dotenv pandas
  ```
- **Tahap `00`, `02b`, & `02b2` — Cek Model & Pelabelan LLM (`00_cek_available_models.py`, `02b_labelling_using_llm.py`, `02b2_labelling_using_llm_batch.py`):**
  ```bash
  pip install openai python-dotenv pandas
  ```
- **Tahap `01` — Crawling YouTube (`01_youtube_crawl.py`):**
  ```bash
  pip install youtube-comment-downloader pandas python-dotenv
  ```
- **Tahap `02a` & `02c` — Validasi HITL (`02a_siapkan_validasi_sample.py`, `02c_evaluasi_agreement.py`):**
  ```bash
  pip install pandas
  ```
- **Tahap `03` — Preprocessing Teks NLP (`03_preprocessing.py`):**
  ```bash
  pip install Sastrawi nltk pandas
  python -c "import nltk; nltk.download('stopwords')"
  ```
- **Tahap `04` — Split Data, TF-IDF, & Modeling (`04_modeling.py`):**
  ```bash
  pip install scikit-learn joblib pandas
  ```
- **Tahap `05` — Evaluasi, Error Analysis, & Visualisasi (`05_evaluasi.py`):**
  ```bash
  pip install matplotlib seaborn scikit-learn joblib pandas
  ```

Atau instal **seluruh dependensi sekaligus** melalui `requirements.txt`:

```bash
pip install -r requirements.txt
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
LLM_BATCH_SIZE=10
HITL_SAMPLE_PER_FILE=10
```

## Cara Menjalankan

Gunakan `run.py` dari root proyek (otomatis memuat `.env`, menyetel `PYTHONPATH`, dan mendeteksi `venv` di Windows maupun Ubuntu/Linux). Perintah dapat dipanggil menggunakan **nama task** atau **alias nomor skrip**:

- Lihat daftar perintah yang tersedia:
  ```bash
  python run.py
  ```
- Jalankan per tahap:
  1. **Cek model tersedia (opsional):**
     ```bash
     python run.py models      # atau: python run.py 00
     ```
  2. **Crawling & anonimisasi komentar YouTube:**
     ```bash
     python run.py crawl       # atau: python run.py 01
     ```
     Output: `data/01_crawl_output.csv`, `log/01_statistik_crawl.log`.
  3. **Penyiapan sampel validasi HITL (4 file @ 10 komentar):**
     ```bash
     python run.py sample      # atau: python run.py 02a
     ```
     Output: `data/02a_validasi_sample_output/sample_1.csv` s.d. `sample_4.csv`.
  4. **Pelabelan sentimen dengan LLM:**
     ```bash
     python run.py label       # atau: python run.py 02b (per baris)
     python run.py label-batch # atau: python run.py 02b2 (mode batch sesuai LLM_BATCH_SIZE)
     ```
     Output: `data/02b_labelling_output.csv`, `log/02b_llm_response_log.jsonl`, `log/02b_distribusi_sentimen.log`.
  5. **Evaluasi agreement rate & bias (setelah `human_score` diisi):**
     ```bash
     python run.py eval        # atau: python run.py 02c
     ```
     Output: `log/02c_evaluasi_agreement.log`.
  6. **Preprocessing teks NLP:**
     ```bash
     python run.py preprocess  # atau: python run.py 03
     ```
     Output: `data/03_preprocessing_output/dataset_ai_clean.csv`, `data/03_preprocessing_output/10_contoh_preprocessing.csv`.
  7. **Split data 80:20, TF-IDF, & pelatihan 3 model:**
     ```bash
     python run.py train       # atau: python run.py 04
     ```
     Output: `data/04_modeling_output/*.joblib` (atau `data/04b_modeling_tuned_output/*.joblib` untuk `04b`).
  8. **Evaluasi model, error analysis, & visualisasi:**
     ```bash
     python run.py evaluate    # atau: python run.py 05
     ```
     Output: `data/05_evaluasi_output/` (atau `data/05b_evaluasi_tuned_output/` untuk `05b`).
- Jalankan seluruh pipeline utama berurutan (`crawl` → `sample` → `label` → `preprocess` → `train` → `evaluate`):
  ```bash
  python run.py all
  ```
