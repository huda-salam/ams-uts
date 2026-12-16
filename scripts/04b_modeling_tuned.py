# Cara menjalankan:
#   python run.py train-tuned
#   python run.py 04b

from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from scripts.config import (
    CLEAN_DATA_FILE,
    LOG_DIR,
    MODELS_DIR,
    MODELS_TUNED_DIR,
    RANDOM_STATE,
)
from scripts.utils import log_step, write_stats_log

STATS_LOG_FILE = LOG_DIR / "04b_statistik_modeling_tuned.log"
TFIDF_MAX_FEATURES = 1200
TFIDF_MIN_DF = 2
TFIDF_NGRAM_RANGE = (1, 2)


def load_or_create_split():
    """Muat split_data & label_encoder baseline agar perbandingan adil 100% pada data uji sama."""
    split_path = MODELS_DIR / "split_data.joblib"
    le_path = MODELS_DIR / "label_encoder.joblib"
    if split_path.exists() and le_path.exists():
        split_data = joblib.load(split_path)
        label_encoder = joblib.load(le_path)
        return (
            split_data["X_train"],
            split_data["X_test"],
            split_data["y_train"],
            split_data["y_test"],
            label_encoder,
        )

    df = pd.read_csv(CLEAN_DATA_FILE).dropna(subset=["text_clean", "llm_sentiment"]).copy()
    df["text_clean"] = df["text_clean"].astype(str).str.strip()
    df["llm_sentiment"] = df["llm_sentiment"].astype(str).str.strip().str.lower()
    df = df[(df["text_clean"] != "") & (df["llm_sentiment"] != "")].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        df["text_clean"],
        df["llm_sentiment"],
        test_size=0.2,
        stratify=df["llm_sentiment"],
        random_state=RANDOM_STATE,
    )
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)
    return X_train, X_test, y_train_enc, y_test_enc, label_encoder


def random_undersample(
    X_train_tfidf,
    y_train_enc: np.ndarray,
    random_state: int,
) -> tuple:
    """Samakan jumlah sampel per kelas pada data latih mengikuti kelas minoritas."""
    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y_train_enc, return_counts=True)
    min_count = int(counts.min())

    selected_pos: list[int] = []
    for cls in classes:
        cls_pos = np.where(y_train_enc == cls)[0]
        chosen = rng.choice(cls_pos, size=min_count, replace=False)
        selected_pos.extend(chosen.tolist())

    rng.shuffle(selected_pos)
    idx_arr = np.array(selected_pos)
    return X_train_tfidf[idx_arr], y_train_enc[idx_arr]


def main() -> None:
    start_time = datetime.now()

    # 1. Muat split data yang sama persis dengan eksperimen baseline
    log_step("1/5", "Memuat split_data & label_encoder baseline...")
    X_train, X_test, y_train_enc, y_test_enc, label_encoder = load_or_create_split()

    # 2. Ekstraksi fitur TF-IDF yang disederhanakan untuk menekan overfitting
    log_step("2/5", "Mengekstraksi fitur TF-IDF tuned (max_features=1200, min_df=2)...")
    tfidf_tuned = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
    )
    X_train_tfidf = tfidf_tuned.fit_transform(X_train)
    X_test_tfidf = tfidf_tuned.transform(X_test)

    print(
        f"Dimensi matriks TF-IDF tuned -> "
        f"X_train: {X_train_tfidf.shape} | X_test: {X_test_tfidf.shape}"
    )

    # 3A. Skenario A — Class Weighting & Regularisasi pada data latih asli
    log_step("3/5", "Melatih model Skenario A (Class-Weighted) & Skenario B (Undersampled)...")
    print("  -> [Skenario A] Melatih NB, SVM, & Logistic Regression (class_weight)...", flush=True)
    model_nb_cw = MultinomialNB(alpha=0.5).fit(X_train_tfidf, y_train_enc)
    model_svm_cw = SVC(
        kernel="linear",
        C=0.5,
        class_weight="balanced",
        probability=True,
        random_state=RANDOM_STATE,
    ).fit(X_train_tfidf, y_train_enc)
    model_lr_cw = LogisticRegression(
        C=0.5,
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    ).fit(X_train_tfidf, y_train_enc)

    # 3B. Skenario B — Random Undersampling hanya pada X_train
    print("  -> [Skenario B] Random undersampling data latih & melatih NB, SVM, & LR...", flush=True)
    X_train_us_tfidf, y_train_us_enc = random_undersample(
        X_train_tfidf, y_train_enc, RANDOM_STATE
    )
    model_nb_us = MultinomialNB().fit(X_train_us_tfidf, y_train_us_enc)
    model_svm_us = SVC(
        kernel="linear",
        C=0.5,
        probability=True,
        random_state=RANDOM_STATE,
    ).fit(X_train_us_tfidf, y_train_us_enc)
    model_lr_us = LogisticRegression(
        C=0.5,
        max_iter=1000,
        random_state=RANDOM_STATE,
    ).fit(X_train_us_tfidf, y_train_us_enc)

    # 4. Simpan seluruh artefak tuned ke 03_outputs/models_tuned/
    log_step("4/5", "Menyimpan 8 artefak model tuned ke .joblib...")
    MODELS_TUNED_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "tfidf_tuned.joblib": tfidf_tuned,
        "label_encoder.joblib": label_encoder,
        "model_nb_cw.joblib": model_nb_cw,
        "model_svm_cw.joblib": model_svm_cw,
        "model_lr_cw.joblib": model_lr_cw,
        "model_nb_us.joblib": model_nb_us,
        "model_svm_us.joblib": model_svm_us,
        "model_lr_us.joblib": model_lr_us,
    }

    saved_paths = []
    print(f"\n=== ARTEFAK TUNED TERSIMPAN DI {MODELS_TUNED_DIR} ===")
    for filename, obj in artifacts.items():
        out_path = MODELS_TUNED_DIR / filename
        joblib.dump(obj, out_path)
        saved_paths.append(out_path)
        print(f"- {out_path}")

    # Format distribusi kelas sebelum & sesudah undersampling untuk log
    orig_dist = [
        f"- {label_encoder.inverse_transform([c])[0]}: {cnt}"
        for c, cnt in zip(*np.unique(y_train_enc, return_counts=True))
    ]
    us_dist = [
        f"- {label_encoder.inverse_transform([c])[0]}: {cnt}"
        for c, cnt in zip(*np.unique(y_train_us_enc, return_counts=True))
    ]

    # 5. Catat waktu proses, konfigurasi TF-IDF, distribusi, & artefak ke log
    log_step("5/5", "Menyimpan log statistik modeling tuned...")
    end_time = datetime.now()
    elapsed_hms, elapsed_sec = write_stats_log(
        log_path=STATS_LOG_FILE,
        start_time=start_time,
        end_time=end_time,
        metadata={
            "Output Models Tuned Dir": MODELS_TUNED_DIR,
            "Random State": RANDOM_STATE,
            "TF-IDF Params": f"max_features={TFIDF_MAX_FEATURES}, min_df={TFIDF_MIN_DF}, ngram_range={TFIDF_NGRAM_RANGE}, sublinear_tf=True",
            "Dimensi TF-IDF Train": X_train_tfidf.shape,
            "Dimensi TF-IDF Test": X_test_tfidf.shape,
            "Jumlah Latih Undersampling": len(y_train_us_enc),
        },
        sections={
            "Distribusi Data Latih Asli (Skenario A)": orig_dist,
            "Distribusi Data Latih Undersampling (Skenario B)": us_dist,
            "Artefak Tuned Tersimpan": [f"- {p}" for p in saved_paths],
        },
    )

    print(f"\nSelesai dalam {elapsed_hms} ({elapsed_sec:.2f} detik)!")
    print(f"Log statistik tersimpan di: {STATS_LOG_FILE}")


if __name__ == "__main__":
    main()
