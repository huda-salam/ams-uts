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

from scripts.config import *  # noqa: F403


def main():
    start_time = datetime.now()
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

    saved_paths = []
    print(f"\n=== ARTEFAK TERSIMPAN DI {models_dir} ===")
    for filename, obj in artifacts.items():
        out_path = models_dir / filename
        joblib.dump(obj, out_path)
        saved_paths.append(out_path)
        print(f"- {out_path}")

    end_time = datetime.now()
    elapsed = end_time - start_time
    elapsed_hms = str(elapsed).split(".")[0]

    class_counts = df["llm_sentiment"].value_counts()
    class_pct = (df["llm_sentiment"].value_counts(normalize=True) * 100).round(2)

    log_path = LOG_DIR / "04_statistik_modeling.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Waktu Mulai         : {start_time.isoformat(timespec='seconds')}\n")
        f.write(f"Waktu Selesai       : {end_time.isoformat(timespec='seconds')}\n")
        f.write(f"Durasi              : {elapsed_hms} ({elapsed.total_seconds():.2f} detik)\n")
        f.write(f"Input               : {CLEAN_DATA_FILE}\n")
        f.write(f"Output Models Dir   : {models_dir}\n")
        f.write(f"Random State        : {RANDOM_STATE}\n")
        f.write(f"Total Baris Valid   : {len(df)}\n")
        f.write(f"Jumlah Data Latih   : {len(X_train)}\n")
        f.write(f"Jumlah Data Uji     : {len(X_test)}\n")
        f.write(f"Pemetaan Label      : {mapping_str}\n")
        f.write(f"Dimensi TF-IDF Train: {X_train_tfidf.shape}\n")
        f.write(f"Dimensi TF-IDF Test : {X_test_tfidf.shape}\n\n")
        f.write("Distribusi Kelas Data Bersih:\n")
        for label, count in class_counts.items():
            f.write(f"- {label}: {count} ({class_pct[label]}%)\n")
        f.write("\nArtefak Tersimpan:\n")
        for p in saved_paths:
            f.write(f"- {p}\n")

    print(f"\nSelesai dalam {elapsed_hms} ({elapsed.total_seconds():.2f} detik)!")
    print(f"Log statistik tersimpan di: {log_path}")


if __name__ == "__main__":
    main()
