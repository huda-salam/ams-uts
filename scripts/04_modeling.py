# Cara menjalankan:
#   python run.py train
#   python run.py 04

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from scripts.config import *  # noqa: F403


def main():
    if not CLEAN_DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset bersih tidak ditemukan: {CLEAN_DATA_FILE}")

    # 1. Muat data & buang baris kosong
    df = pd.read_csv(CLEAN_DATA_FILE)
    df = df.dropna(subset=["text_clean", "llm_sentiment"]).copy()
    df["text_clean"] = df["text_clean"].astype(str).str.strip()
    df["llm_sentiment"] = df["llm_sentiment"].astype(str).str.strip().str.lower()
    df = df[(df["text_clean"] != "") & (df["llm_sentiment"] != "")].copy()

    print("=== DISTRIBUSI KELAS DATA BERSIH ===")
    print(f"Total baris valid: {len(df)}")
    for label, count in df["llm_sentiment"].value_counts().items():
        print(f"- {label}: {count}")

    # 2. Split data latih & uji (80:20, stratified) sebelum TF-IDF
    X = df["text_clean"]
    y = df["llm_sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    mapping_str = ", ".join(
        f"{idx}={cls}" for idx, cls in enumerate(label_encoder.classes_)
    )
    print(f"\nPemetaan LabelEncoder: {mapping_str}")
    print(f"Jumlah data latih: {len(X_train)} | Jumlah data uji: {len(X_test)}")

    # 3. Ekstraksi fitur TF-IDF (fit hanya pada X_train)
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    print(
        f"\nDimensi matriks TF-IDF -> "
        f"X_train: {X_train_tfidf.shape} | X_test: {X_test_tfidf.shape}"
    )

    # 4. Pelatihan 3 model klasifikasi wajib
    model_nb = MultinomialNB()
    model_nb.fit(X_train_tfidf, y_train_enc)

    model_svm = SVC(kernel="linear", probability=True, random_state=RANDOM_STATE)
    model_svm.fit(X_train_tfidf, y_train_enc)

    model_lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model_lr.fit(X_train_tfidf, y_train_enc)

    # 5. Simpan seluruh artefak model & split data ke 03_outputs/models/
    models_dir = OUTPUT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    split_data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train_enc,
        "y_test": y_test_enc,
        "test_indices": X_test.index,
    }

    artifacts = {
        "tfidf_vectorizer.joblib": tfidf,
        "label_encoder.joblib": label_encoder,
        "model_nb.joblib": model_nb,
        "model_svm.joblib": model_svm,
        "model_lr.joblib": model_lr,
        "split_data.joblib": split_data,
    }

    print(f"\n=== ARTEFAK TERSIMPAN DI {models_dir} ===")
    for filename, obj in artifacts.items():
        out_path = models_dir / filename
        joblib.dump(obj, out_path)
        print(f"- {out_path}")


if __name__ == "__main__":
    main()
