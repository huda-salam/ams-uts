# Cara menjalankan:
#   python run.py evaluate-tuned
#   python run.py 05b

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

from scripts.config import (
    EVAL_TABLES_DIR,
    EVAL_TUNED_FIGURES_DIR,
    EVAL_TUNED_TABLES_DIR,
    LOG_DIR,
    MODELS_DIR,
    MODELS_TUNED_DIR,
)
from scripts.utils import log_step, write_stats_log

STATS_LOG_FILE = LOG_DIR / "05b_statistik_evaluasi_tuned.log"

SCENARIOS = {
    "Class-Weighted": {
        "Multinomial Naive Bayes": "model_nb_cw.joblib",
        "SVM": "model_svm_cw.joblib",
        "Logistic Regression": "model_lr_cw.joblib",
    },
    "Undersampled": {
        "Multinomial Naive Bayes": "model_nb_us.joblib",
        "SVM": "model_svm_us.joblib",
        "Logistic Regression": "model_lr_us.joblib",
    },
}


def main() -> None:
    start_time = datetime.now()
    EVAL_TUNED_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_TUNED_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat vectorizer tuned, label_encoder, & split_data yang sama dengan baseline
    log_step("1/5", "Memuat artefak tuned & split_data baseline...")
    tfidf_tuned = joblib.load(MODELS_TUNED_DIR / "tfidf_tuned.joblib")
    label_encoder = joblib.load(MODELS_TUNED_DIR / "label_encoder.joblib")
    split_data = joblib.load(MODELS_DIR / "split_data.joblib")

    X_train_tfidf = tfidf_tuned.transform(split_data["X_train"])
    X_test_tfidf = tfidf_tuned.transform(split_data["X_test"])
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]

    class_names = list(label_encoder.classes_)
    label_indices = list(range(len(class_names)))

    # 2. Evaluasi seluruh model pada kedua skenario (Class-Weighted & Undersampled)
    log_step("2/5", "Mengevaluasi 6 model tuned (Class-Weighted & Undersampled)...")
    summary_rows = []
    detail_rows = []
    scenario_preds: dict[str, dict[str, object]] = {}

    for scenario_name, model_files in SCENARIOS.items():
        print(f"  -> Mengevaluasi skenario: {scenario_name}...", flush=True)
        scenario_preds[scenario_name] = {}
        for model_name, fname in model_files.items():
            model = joblib.load(MODELS_TUNED_DIR / fname)
            y_train_pred = model.predict(X_train_tfidf)
            y_test_pred = model.predict(X_test_tfidf)
            scenario_preds[scenario_name][model_name] = y_test_pred

            train_acc = accuracy_score(y_train, y_train_pred)
            test_acc = accuracy_score(y_test, y_test_pred)
            summary_rows.append({
                "Skenario": scenario_name,
                "Model": model_name,
                "Train_Accuracy": round(train_acc, 4),
                "Test_Accuracy": round(test_acc, 4),
                "Selisih_Overfit": round(train_acc - test_acc, 4),
                "Precision_Macro": round(precision_score(y_test, y_test_pred, average="macro", zero_division=0), 4),
                "Recall_Macro": round(recall_score(y_test, y_test_pred, average="macro", zero_division=0), 4),
                "F1_Macro": round(f1_score(y_test, y_test_pred, average="macro", zero_division=0), 4),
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
                    "Skenario": scenario_name,
                    "Model": model_name,
                    "Kelas": cls_name,
                    "Precision": round(cls_metrics.get("precision", 0.0), 4),
                    "Recall": round(cls_metrics.get("recall", 0.0), 4),
                    "F1_Score": round(cls_metrics.get("f1-score", 0.0), 4),
                    "Support": int(cls_metrics.get("support", 0)),
                })

    df_tuned_summary = pd.DataFrame(summary_rows)
    df_tuned_detail = pd.DataFrame(detail_rows)

    tuned_summary_path = EVAL_TUNED_TABLES_DIR / "05b_model_evaluation_tuned.csv"
    tuned_detail_path = EVAL_TUNED_TABLES_DIR / "05b_classification_report_tuned.csv"
    df_tuned_summary.to_csv(tuned_summary_path, index=False)
    df_tuned_detail.to_csv(tuned_detail_path, index=False)

    # 3. Gabungkan dengan hasil Baseline (05_model_evaluation_summary.csv) untuk perbandingan langsung
    log_step("3/5", "Menyusun tabel perbandingan Baseline vs. Tuned...")
    baseline_path = EVAL_TABLES_DIR / "05_model_evaluation_summary.csv"
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Hasil evaluasi baseline tidak ditemukan: {baseline_path}. Jalankan 'python run.py 05' terlebih dahulu."
        )
    df_base = pd.read_csv(baseline_path)
    df_base.insert(0, "Skenario", "Baseline")
    df_compare = pd.concat([df_base, df_tuned_summary], ignore_index=True)

    compare_path = EVAL_TUNED_TABLES_DIR / "05b_perbandingan_baseline_vs_tuned.csv"
    df_compare.to_csv(compare_path, index=False)

    # 4. Pilih skenario terbaik berdasarkan rata-rata F1_Macro tertinggi & buat Confusion Matrix 1x3
    log_step("4/5", "Membuat grafik Confusion Matrix skenario tuned terbaik (300 dpi)...")
    best_scenario = (
        df_tuned_summary.groupby("Skenario")["F1_Macro"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (model_name, y_pred) in zip(axes, scenario_preds[best_scenario].items()):
        cm = confusion_matrix(y_test, y_pred, labels=label_indices)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Greens",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(model_name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")

    fig.suptitle(
        f"Confusion Matrix Model Tuned — Skenario Terbaik ({best_scenario})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    cm_path = EVAL_TUNED_FIGURES_DIR / "05b_confusion_matrix_tuned.png"
    fig.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. Catat waktu eksekusi, tabel perbandingan, & artefak ke log
    log_step("5/5", "Menyimpan log statistik evaluasi tuned...")
    saved_artifacts = [tuned_summary_path, tuned_detail_path, compare_path, cm_path]
    end_time = datetime.now()
    elapsed_hms, elapsed_sec = write_stats_log(
        log_path=STATS_LOG_FILE,
        start_time=start_time,
        end_time=end_time,
        metadata={
            "Jumlah Data Uji": len(y_test),
            "Skenario Terbaik (Avg F1_Macro)": best_scenario,
        },
        sections={
            "PERBANDINGAN BASELINE VS TUNED": df_compare.to_string(index=False).splitlines(),
            "Artefak Evaluasi Tuned Tersimpan": [f"- {p}" for p in saved_artifacts],
        },
    )

    print("=== PERBANDINGAN BASELINE VS TUNED ===")
    print(df_compare.to_string(index=False))
    print(f"\nSkenario tuned terbaik (rata-rata F1_Macro): {best_scenario}")
    print("\n=== ARTEFAK EVALUASI TUNED TERSIMPAN ===")
    for p in [*saved_artifacts, STATS_LOG_FILE]:
        print(f"- {p}")
    print(f"\nSelesai dalam {elapsed_hms} ({elapsed_sec:.2f} detik)!")


if __name__ == "__main__":
    main()
