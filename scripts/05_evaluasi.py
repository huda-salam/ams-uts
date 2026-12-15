# Cara menjalankan:
#   python run.py evaluate
#   python run.py 05

from datetime import datetime
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from scripts.config import *  # noqa: F403


def main():
    start_time = datetime.now()
    models_dir = OUTPUT_DIR / "models"
    tables_dir = OUTPUT_DIR / "tables"
    figures_dir = OUTPUT_DIR / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Muat artefak dari tahap 04 & dataset bersih
    tfidf = joblib.load(models_dir / "tfidf_vectorizer.joblib")
    label_encoder = joblib.load(models_dir / "label_encoder.joblib")
    split_data = joblib.load(models_dir / "split_data.joblib")

    models = {
        "Multinomial Naive Bayes": joblib.load(models_dir / "model_nb.joblib"),
        "SVM": joblib.load(models_dir / "model_svm.joblib"),
        "Logistic Regression": joblib.load(models_dir / "model_lr.joblib"),
    }

    df_clean = pd.read_csv(CLEAN_DATA_FILE)

    X_train = split_data["X_train"]
    X_test = split_data["X_test"]
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]
    test_indices = split_data["test_indices"]

    X_train_tfidf = tfidf.transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    class_names = list(label_encoder.classes_)
    label_indices = list(range(len(class_names)))

    # 2. Evaluasi performa & deteksi overfitting
    summary_rows = []
    detail_rows = []
    test_predictions = {}

    for model_name, model in models.items():
        y_train_pred = model.predict(X_train_tfidf)
        y_test_pred = model.predict(X_test_tfidf)
        test_predictions[model_name] = y_test_pred

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        overfit_gap = train_acc - test_acc
        prec_macro = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_test_pred, average="macro", zero_division=0)

        summary_rows.append({
            "Model": model_name,
            "Train_Accuracy": round(train_acc, 4),
            "Test_Accuracy": round(test_acc, 4),
            "Selisih_Overfit": round(overfit_gap, 4),
            "Precision_Macro": round(prec_macro, 4),
            "Recall_Macro": round(rec_macro, 4),
            "F1_Macro": round(f1_macro, 4),
        })

        report_dict = classification_report(
            y_test,
            y_test_pred,
            labels=label_indices,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        for cls_name in class_names:
            cls_metrics = report_dict.get(cls_name, {})
            detail_rows.append({
                "Model": model_name,
                "Kelas": cls_name,
                "Precision": round(cls_metrics.get("precision", 0.0), 4),
                "Recall": round(cls_metrics.get("recall", 0.0), 4),
                "F1_Score": round(cls_metrics.get("f1-score", 0.0), 4),
                "Support": int(cls_metrics.get("support", 0)),
            })

    df_summary = pd.DataFrame(summary_rows)
    df_detail = pd.DataFrame(detail_rows)

    summary_path = tables_dir / "05_model_evaluation_summary.csv"
    detail_path = tables_dir / "05_classification_report_detail.csv"
    df_summary.to_csv(summary_path, index=False)
    df_detail.to_csv(detail_path, index=False)

    # 3. Visualisasi Confusion Matrix (3 model berdampingan)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (model_name, y_pred) in zip(axes, test_predictions.items()):
        cm = confusion_matrix(y_test, y_pred, labels=label_indices)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(model_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")

    fig.suptitle("Confusion Matrix 3 Model Klasifikasi Sentimen", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    cm_path = figures_dir / "05_confusion_matrix_3_models.png"
    fig.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Error Analysis pada model terbaik (berdasarkan F1_Macro tertinggi)
    best_row = df_summary.sort_values("F1_Macro", ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_preds = test_predictions[best_model_name]

    df_test_meta = df_clean.loc[test_indices].copy()
    df_test_meta["actual_sentiment"] = label_encoder.inverse_transform(y_test)
    df_test_meta["predicted_sentiment"] = label_encoder.inverse_transform(best_preds)
    df_test_meta["status_prediksi"] = [
        "Benar" if a == p else "Salah"
        for a, p in zip(df_test_meta["actual_sentiment"], df_test_meta["predicted_sentiment"])
    ]

    df_correct = df_test_meta[df_test_meta["status_prediksi"] == "Benar"].head(15)
    df_wrong = df_test_meta[df_test_meta["status_prediksi"] == "Salah"].head(15)
    df_err_samples = pd.concat([df_correct, df_wrong], ignore_index=True)[
        ["status_prediksi", "user_id_anon", "actual_sentiment", "predicted_sentiment", "text_anon", "text_clean"]
    ]

    err_path = tables_dir / "05_error_analysis_samples.csv"
    df_err_samples.to_csv(err_path, index=False)

    # 5. Visualisasi Distribusi Sentimen & Insight
    sentiment_order = ["negatif", "netral", "positif"]
    palette = {"negatif": "#e74c3c", "netral": "#95a5a6", "positif": "#2ecc71"}

    counts = df_clean["llm_sentiment"].value_counts().reindex(sentiment_order, fill_value=0)
    total = counts.sum()
    pcts = (counts / total * 100) if total > 0 else counts * 0

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[palette[s] for s in counts.index],
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, count, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.02,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Distribusi Sentimen Komentar YouTube terkait AI", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentimen")
    ax.set_ylabel("Jumlah Komentar")
    ax.set_ylim(0, max(counts.values) * 1.18 if total > 0 else 1)
    plt.tight_layout()
    dist_path = figures_dir / "05_distribusi_sentimen.png"
    fig.savefig(dist_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    kat_col = "kategori_video" if "kategori_video" in df_clean.columns else (
        "video_id" if "video_id" in df_clean.columns else None
    )
    kat_path = None
    if kat_col:
        prop_df = (
            pd.crosstab(df_clean[kat_col], df_clean["llm_sentiment"], normalize="index")
            .reindex(columns=sentiment_order, fill_value=0)
            * 100
        )
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        prop_df.plot(
            kind="bar",
            stacked=True,
            color=[palette[s] for s in sentiment_order],
            edgecolor="black",
            linewidth=0.5,
            ax=ax,
        )
        ax.set_title(f"Proporsi Sentimen per {kat_col}", fontsize=13, fontweight="bold")
        ax.set_xlabel(kat_col)
        ax.set_ylabel("Persentase (%)")
        ax.set_ylim(0, 105)
        ax.legend(title="Sentimen", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.xticks(rotation=0)
        plt.tight_layout()
        kat_path = figures_dir / "05_sentimen_per_kategori.png"
        fig.savefig(kat_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Cetak ringkasan di terminal
    print("=== RINGKASAN EVALUASI 3 MODEL ===")
    print(df_summary.to_string(index=False))
    print(f"\nModel terbaik berdasarkan F1_Macro: {best_model_name} (F1_Macro={best_row['F1_Macro']})")

    print(f"\n=== 5 CONTOH KESALAHAN PREDIKSI ({best_model_name}) ===")
    if df_wrong.empty:
        print("Tidak ada kesalahan prediksi pada data uji.")
    else:
        for _, row in df_wrong.head(5).iterrows():
            print(
                f"- [{row['user_id_anon']}] Aktual: {row['actual_sentiment']} | "
                f"Prediksi: {row['predicted_sentiment']}"
            )
            print(f"  Teks Asli  : {row['text_anon']}")
            print(f"  Teks Clean : {row['text_clean']}")

    end_time = datetime.now()
    elapsed = end_time - start_time
    elapsed_hms = str(elapsed).split(".")[0]

    log_path = LOG_DIR / "05_statistik_evaluasi.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Waktu Mulai         : {start_time.isoformat(timespec='seconds')}\n")
        f.write(f"Waktu Selesai       : {end_time.isoformat(timespec='seconds')}\n")
        f.write(f"Durasi              : {elapsed_hms} ({elapsed.total_seconds():.2f} detik)\n")
        f.write(f"Dataset Bersih      : {CLEAN_DATA_FILE} ({len(df_clean)} baris)\n")
        f.write(f"Jumlah Data Uji     : {len(y_test)}\n")
        f.write(f"Model Terbaik       : {best_model_name} (F1_Macro={best_row['F1_Macro']})\n")
        f.write(f"Error Analysis      : {len(df_correct)} benar, {len(df_wrong)} salah\n\n")
        f.write("Ringkasan Evaluasi 3 Model:\n")
        f.write(df_summary.to_string(index=False) + "\n\n")
        f.write("Artefak Evaluasi Tersimpan:\n")
        for p in [summary_path, detail_path, err_path, cm_path, dist_path, *([kat_path] if kat_path else [])]:
            f.write(f"- {p}\n")

    print("\n=== ARTEFAK EVALUASI TERSIMPAN ===")
    print(f"- {summary_path}")
    print(f"- {detail_path}")
    print(f"- {err_path}")
    print(f"- {cm_path}")
    print(f"- {dist_path}")
    if kat_path:
        print(f"- {kat_path}")
    print(f"- {log_path}")
    print(f"\nSelesai dalam {elapsed_hms} ({elapsed.total_seconds():.2f} detik)!")


if __name__ == "__main__":
    main()
