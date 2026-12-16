# Cara menjalankan:
#   python run.py train
#   python run.py 04

from datetime import datetime

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from scripts.config import CLEAN_DATA_FILE, LOG_DIR, MODELS_DIR, RANDOM_STATE
from scripts.utils import format_distribution, log_step, write_stats_log

STATS_LOG_FILE = LOG_DIR / "04_statistik_modeling.log"
TEST_SIZE = 0.2
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)


def main() -> None:
    start_time = datetime.now()
    if not CLEAN_DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset bersih tidak ditemukan: {CLEAN_DATA_FILE}")

    # 1. Muat data bersih & buang baris kosong pada teks/sentimen
    log_step("1/6", "Memuat dataset bersih & membersihkan nilai kosong...")
    df = pd.read_csv(CLEAN_DATA_FILE)
    df = df.dropna(subset=["text_clean", "llm_sentiment"]).copy()
    df["text_clean"] = df["text_clean"].astype(str).str.strip()
    df["llm_sentiment"] = df["llm_sentiment"].astype(str).str.strip().str.lower()
    df = df[(df["text_clean"] != "") & (df["llm_sentiment"] != "")].copy()

    print("=== DISTRIBUSI KELAS DATA BERSIH ===")
    print(f"Total baris valid: {len(df)}")
    for line in format_distribution(df["llm_sentiment"]):
        print(line)

    # 2. Split data latih & uji (80:20, stratified) sebelum TF-IDF untuk mencegah data leakage
    log_step("2/6", "Melakukan stratified train-test split (80:20) & LabelEncoder...")
    X = df["text_clean"]
    y = df["llm_sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    mapping_str = ", ".join(f"{idx}={cls}" for idx, cls in enumerate(label_encoder.classes_))
    print(f"\nPemetaan LabelEncoder: {mapping_str}")
    print(f"Jumlah data latih: {len(X_train)} | Jumlah data uji: {len(X_test)}")

    # 3. Ekstraksi fitur TF-IDF (fit hanya pada X_train, transform pada X_test)
    log_step("3/6", "Mengekstraksi fitur TF-IDF (max_features=5000, ngram=(1,2))...")
    tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=TFIDF_NGRAM_RANGE)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    print(
        f"\nDimensi matriks TF-IDF -> "
        f"X_train: {X_train_tfidf.shape} | X_test: {X_test_tfidf.shape}"
    )

    # 4. Pelatihan 3 model klasifikasi wajib (NB, SVM Linear, Logistic Regression)
    log_step("4/6", "Melatih 3 model klasifikasi (NB, SVM, Logistic Regression)...")
    print("  -> Melatih Multinomial Naive Bayes...", flush=True)
    model_nb = MultinomialNB().fit(X_train_tfidf, y_train_enc)
    print("  -> Melatih SVM (Linear)...", flush=True)
    model_svm = SVC(kernel="linear", probability=True, random_state=RANDOM_STATE).fit(
        X_train_tfidf, y_train_enc
    )
    print("  -> Melatih Logistic Regression...", flush=True)
    model_lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(
        X_train_tfidf, y_train_enc
    )

    # 5. Simpan seluruh artefak model & split data ke 03_outputs/models/
    log_step("5/6", "Menyimpan artefak model & split_data ke .joblib...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "tfidf_vectorizer.joblib": tfidf,
        "label_encoder.joblib": label_encoder,
        "model_nb.joblib": model_nb,
        "model_svm.joblib": model_svm,
        "model_lr.joblib": model_lr,
        "split_data.joblib": {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train_enc,
            "y_test": y_test_enc,
            "test_indices": X_test.index,
        },
    }

    saved_paths = []
    print(f"\n=== ARTEFAK TERSIMPAN DI {MODELS_DIR} ===")
    for filename, obj in artifacts.items():
        out_path = MODELS_DIR / filename
        joblib.dump(obj, out_path)
        saved_paths.append(out_path)
        print(f"- {out_path}")

    # 6. Catat waktu proses, konfigurasi split, dimensi TF-IDF, & daftar artefak ke file log
    log_step("6/6", "Menyimpan log statistik modeling...")
    end_time = datetime.now()
    elapsed_hms, elapsed_sec = write_stats_log(
        log_path=STATS_LOG_FILE,
        start_time=start_time,
        end_time=end_time,
        metadata={
            "Input": CLEAN_DATA_FILE,
            "Output Models Dir": MODELS_DIR,
            "Random State": RANDOM_STATE,
            "Total Baris Valid": len(df),
            "Jumlah Data Latih": len(X_train),
            "Jumlah Data Uji": len(X_test),
            "Pemetaan Label": mapping_str,
            "Dimensi TF-IDF Train": X_train_tfidf.shape,
            "Dimensi TF-IDF Test": X_test_tfidf.shape,
        },
        sections={
            "Distribusi Kelas Data Bersih": format_distribution(df["llm_sentiment"]),
            "Artefak Tersimpan": [f"- {p}" for p in saved_paths],
        },
    )

    print(f"\nSelesai dalam {elapsed_hms} ({elapsed_sec:.2f} detik)!")
    print(f"Log statistik tersimpan di: {STATS_LOG_FILE}")


if __name__ == "__main__":
    main()
