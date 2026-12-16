# Cara menjalankan:
#   python run.py preprocess
#   python run.py 03

from datetime import datetime
import json
from pathlib import Path
import re

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from scripts.config import (
    CLEAN_DATA_FILE,
    DATA_DIR,
    KAMUS_ALAY_FILE,
    LABELED_DATA_FILE,
    LOG_DIR,
    SENTIMENT_ORDER,
    TABLES_DIR,
)
from scripts.utils import format_distribution, log_step, resolve_existing_path, write_stats_log

STATS_LOG_FILE = LOG_DIR / "03_statistik_preprocessing.log"
EXAMPLES_FILE = TABLES_DIR / "10_contoh_preprocessing.csv"

VALID_SENTIMENTS = set(SENTIMENT_ORDER)
NEGATION_WORDS = {"tidak", "bukan", "jangan", "kurang", "belum", "tanpa", "anti", "tak", "tiada"}

# Kamus singkatan & bahasa gaul tambahan untuk domain AI/kampus
DOMAIN_SLANG_DICT = {
    "yg": "yang",
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "utk": "untuk",
    "dgn": "dengan",
    "sdh": "sudah",
    "udh": "sudah",
    "dr": "dari",
    "krn": "karena",
    "tp": "tapi",
    "klo": "kalau",
    "kl": "kalau",
    "bs": "bisa",
    "jd": "jadi",
    "emg": "memang",
    "emank": "memang",
    "sm": "sama",
    "org": "orang",
    "bkn": "bukan",
    "blm": "belum",
    "jgn": "jangan",
    "krg": "kurang",
    "skrg": "sekarang",
    "bikin": "buat",
    "mhs": "mahasiswa",
    "dlm": "dalam",
    "pd": "pada",
    "tsb": "tersebut",
    "spt": "seperti",
    "aja": "saja",
    "aj": "saja",
    "ny": "nya",
}


def load_slang_dict(kamus_path: Path) -> dict[str, str]:
    """Muat kamus alay lokal lalu gabungkan dengan kamus singkatan domain."""
    slang_map: dict[str, str] = {}
    if kamus_path.exists():
        df_kamus = pd.read_csv(kamus_path)
        if {"slang", "formal"}.issubset(df_kamus.columns):
            for _, row in df_kamus.dropna(subset=["slang", "formal"]).iterrows():
                slang = str(row["slang"]).strip().lower()
                formal = str(row["formal"]).strip().lower()
                if slang and formal:
                    slang_map[slang] = formal
    slang_map.update(DOMAIN_SLANG_DICT)
    return slang_map


def build_stopwords() -> set[str]:
    """Gabungkan stopword Sastrawi & NLTK Indonesia, sambil mengecualikan kata negasi."""
    base_stops = set(StopWordRemoverFactory().get_stop_words())
    try:
        from nltk.corpus import stopwords as nltk_stopwords

        base_stops.update(nltk_stopwords.words("indonesian"))
    except Exception:
        pass
    return base_stops - NEGATION_WORDS


def preprocess_text(
    text: str,
    slang_dict: dict[str, str],
    stop_words: set[str],
    stemmer,
    stem_cache: dict[str, str],
) -> tuple[list[str], str, str]:
    """Jalankan pipeline preprocessing 6 tahap pada satu komentar."""
    raw_text = "" if pd.isna(text) else str(text)
    notes: list[str] = []

    # 1. Case Folding
    lowered = raw_text.lower()
    if lowered != raw_text:
        notes.append("case folding")

    # 2. Pembersihan Noise Media Sosial & Emoji
    if re.search(r"https?://\S+|www\.\S+", lowered):
        notes.append("hapus URL")
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", lowered)

    if re.search(r"\[(user|phone|email)\]|@\w+", cleaned):
        notes.append("hapus mention/placeholder")
    cleaned = re.sub(r"\[(user|phone|email)\]", " ", cleaned)
    cleaned = re.sub(r"@\w+", " ", cleaned)

    if re.search(r"#\w+", cleaned):
        notes.append("hapus simbol tagar (#)")
    cleaned = re.sub(r"#(\w+)", r"\1", cleaned)

    if re.search(r"[^a-z\s]", cleaned):
        notes.append("hapus non-alfabet/tanda baca/angka/emoji")
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)

    if re.search(r"\b(?:wk)+w?k*\b|\b(?:ha)+h+\b|\b(?:he)+h+\b|(.)\1{2,}", cleaned):
        notes.append("normalisasi karakter berulang/tawa")
    cleaned = re.sub(r"\b(?:wk)+w?k*\b|\b(?:ha)+h+\b|\b(?:he)+h+\b", " ", cleaned)
    cleaned = re.sub(r"(.)\1{2,}", r"\1", cleaned)

    # 3. Tokenization
    tokens = cleaned.split()

    # 4. Normalisasi Kata Tidak Baku & Bahasa Gaul
    norm_tokens: list[str] = []
    slang_changed = False
    for tok in tokens:
        mapped = slang_dict.get(tok, tok)
        if mapped != tok:
            slang_changed = True
        norm_tokens.extend(mapped.split())
    if slang_changed:
        notes.append("normalisasi kata gaul/singkatan")

    # 5. Stopword Removal (dengan pengecualian kata negasi)
    filtered_tokens: list[str] = []
    stop_removed = False
    negation_kept = False
    for tok in norm_tokens:
        if tok in NEGATION_WORDS:
            negation_kept = True
            filtered_tokens.append(tok)
        elif tok in stop_words:
            stop_removed = True
        else:
            filtered_tokens.append(tok)
    if stop_removed:
        notes.append("hapus stopword")
    if negation_kept:
        notes.append("pertahankan kata negasi")

    # 6. Stemming (Sastrawi)
    stemmed_tokens: list[str] = []
    stemmed_changed = False
    for tok in filtered_tokens:
        if tok not in stem_cache:
            stem_cache[tok] = stemmer.stem(tok)
        stem = stem_cache[tok]
        if stem != tok:
            stemmed_changed = True
        if stem:
            stemmed_tokens.append(stem)
    if stemmed_changed:
        notes.append("stemming imbuhan")

    text_clean = " ".join(stemmed_tokens).strip()
    catatan = "; ".join(notes) if notes else "tidak ada perubahan signifikan"
    return stemmed_tokens, text_clean, catatan


def select_diverse_samples(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Pilih maksimal n sampel yang beragam fitur perubahannya dan sentimennya."""
    if len(df) <= n:
        return df.copy()

    scored = df.copy()
    scored["_diversity"] = (
        scored["_catatan"].str.count(";")
        + scored["_catatan"].str.contains("negasi", na=False).astype(int) * 2
        + scored["_catatan"].str.contains("gaul", na=False).astype(int) * 2
        + scored["_catatan"].str.contains("non-alfabet|tagar|berulang", regex=True, na=False).astype(int)
    )

    selected_indices: list[int] = []
    per_sent = max(1, n // 3)
    for sent in ("positif", "negatif", "netral"):
        sub = scored[scored["llm_sentiment"] == sent].sort_values("_diversity", ascending=False)
        selected_indices.extend(sub.head(per_sent).index.tolist())

    if len(selected_indices) < n:
        remaining = scored.drop(index=selected_indices).sort_values("_diversity", ascending=False)
        selected_indices.extend(remaining.head(n - len(selected_indices)).index.tolist())

    return df.loc[selected_indices[:n]].copy()


def main() -> None:
    start_time = datetime.now()

    # 1. Muat dataset berlabel & filter hanya sentimen valid
    log_step("1/6", "Memuat dataset berlabel & memfilter sentimen valid...")
    input_path = resolve_existing_path(
        LABELED_DATA_FILE,
        DATA_DIR / "dataset_ai_labeled.csv",
        label="File dataset berlabel",
    )
    df = pd.read_csv(input_path)
    total_awal = len(df)

    df["llm_sentiment"] = df["llm_sentiment"].astype(str).str.strip().str.lower()
    df = df[df["llm_sentiment"].isin(VALID_SENTIMENTS)].copy()
    total_valid_sentimen = len(df)

    # 2. Siapkan kamus slang, stopword (tanpa negasi), dan stemmer Sastrawi
    log_step("2/6", "Menyiapkan kamus slang, stopword (non-negasi), & stemmer Sastrawi...")
    slang_dict = load_slang_dict(KAMUS_ALAY_FILE)
    stop_words = build_stopwords()
    stemmer = StemmerFactory().create_stemmer()
    stem_cache: dict[str, str] = {}

    # 3. Jalankan pipeline preprocessing 6 tahap pada setiap komentar
    log_step("3/6", f"Memproses {total_valid_sentimen} komentar (6 tahap NLP)...")
    results = []
    for idx_pos, text in enumerate(df["text_anon"], start=1):
        results.append(preprocess_text(text, slang_dict, stop_words, stemmer, stem_cache))
        if idx_pos % 100 == 0 or idx_pos == total_valid_sentimen:
            print(f"  -> Progres preprocessing: {idx_pos}/{total_valid_sentimen} baris", flush=True)
    df["tokens_clean"] = [json.dumps(r[0], ensure_ascii=False) for r in results]
    df["text_clean"] = [r[1] for r in results]
    df["_catatan"] = [r[2] for r in results]

    # 4. Hitung statistik panjang kata & simpan dataset bersih (tanpa teks kosong)
    log_step("4/6", "Menyimpan dataset bersih hasil preprocessing...")
    avg_words_before = df["text_anon"].fillna("").astype(str).apply(lambda s: len(s.split())).mean()
    df_clean = df[df["text_clean"].str.len() > 0].copy()
    total_akhir = len(df_clean)
    avg_words_after = df_clean["text_clean"].apply(lambda s: len(s.split())).mean()

    CLEAN_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_clean.drop(columns=["_catatan"]).to_csv(CLEAN_DATA_FILE, index=False)

    # 5. Pilih 15 sampel beragam & ekspor tabel perbandingan sebelum vs sesudah
    log_step("5/6", "Memilih 15 sampel beragam & mengekspor tabel perbandingan...")
    samples = select_diverse_samples(df_clean, n=15)
    df_examples = pd.DataFrame({
        "user_id_anon": samples["user_id_anon"],
        "llm_sentiment": samples["llm_sentiment"],
        "text_sebelum": samples["text_anon"],
        "text_setelah": samples["text_clean"],
        "catatan_perubahan": samples["_catatan"],
    })
    EXAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_examples.to_csv(EXAMPLES_FILE, index=False)

    # 6. Catat waktu proses, statistik, & distribusi sentimen ke file log
    log_step("6/6", "Menyimpan log statistik preprocessing...")
    end_time = datetime.now()
    elapsed_hms, elapsed_sec = write_stats_log(
        log_path=STATS_LOG_FILE,
        start_time=start_time,
        end_time=end_time,
        metadata={
            "File Input": input_path,
            "Kamus Alay Lokal": f"{KAMUS_ALAY_FILE} ({len(slang_dict)} entri)",
            "Output Dataset Bersih": CLEAN_DATA_FILE,
            "Output 15 Contoh": EXAMPLES_FILE,
            "Baris Awal Dataset Berlabel": total_awal,
            "Baris Valid Sentimen": total_valid_sentimen,
            "Baris Akhir (text_clean != '')": total_akhir,
            "Rata-rata Kata Sebelum": f"{avg_words_before:.2f} kata/komentar",
            "Rata-rata Kata Sesudah": f"{avg_words_after:.2f} kata/komentar",
        },
        sections={
            "Distribusi Sentimen Data Bersih": format_distribution(df_clean["llm_sentiment"]),
        },
    )

    print("=== RINGKASAN PREPROCESSING TEKS (SOAL 3) ===")
    print(f"Durasi                        : {elapsed_hms} ({elapsed_sec:.2f} detik)")
    print(f"File input                    : {input_path}")
    print(f"Kamus alay lokal              : {KAMUS_ALAY_FILE} ({len(slang_dict)} entri)")
    print(f"Baris awal dataset berlabel   : {total_awal}")
    print(f"Baris valid sentimen          : {total_valid_sentimen}")
    print(f"Baris akhir (text_clean != ''): {total_akhir}")
    print(f"Rata-rata kata sebelum        : {avg_words_before:.2f} kata/komentar")
    print(f"Rata-rata kata sesudah        : {avg_words_after:.2f} kata/komentar")
    print(f"Dataset bersih tersimpan di   : {CLEAN_DATA_FILE}")
    print(f"15 contoh tersimpan di        : {EXAMPLES_FILE}")
    print(f"Log statistik tersimpan di    : {STATS_LOG_FILE}\n")

    print("=== 10 CONTOH PERBANDINGAN PREPROCESSING ===")
    for _, row in df_examples.head(10).iterrows():
        print(f"[{row['user_id_anon']} | {row['llm_sentiment']}]")
        print(f"  Sebelum : {row['text_sebelum']}")
        print(f"  Setelah : {row['text_setelah']}")
        print(f"  Catatan : {row['catatan_perubahan']}")


if __name__ == "__main__":
    main()
