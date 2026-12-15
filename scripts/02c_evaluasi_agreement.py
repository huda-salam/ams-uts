import glob
import os
from datetime import datetime
import pandas as pd

SAMPLE_DIR = os.path.join("data", "validasi_sample")
LLM_FILE_CANDIDATES = [
    os.path.join("data", "02b_dataset_ai_labeled.csv"),
    os.path.join("data", "03_dataset_ai_labeled.csv"),
]
LOG_FILE = os.path.join("log", "02c_evaluasi_agreement.log")


def score_to_sentiment(score: int) -> str:
    if score <= 2:
        return "negatif"
    if score >= 4:
        return "positif"
    return "netral"


def find_sample_files(sample_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(sample_dir, "02a_validasi_sample_*.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(sample_dir, "02_validasi_sample_*.csv")))
    return files


def find_llm_file(candidates: list[str]) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"File hasil LLM tidak ditemukan. Dicek: {', '.join(candidates)}"
    )


def main():
    sample_files = find_sample_files(SAMPLE_DIR)
    if not sample_files:
        raise FileNotFoundError(
            f"Tidak ada file sampel validasi di folder: {SAMPLE_DIR}"
        )

    llm_file = find_llm_file(LLM_FILE_CANDIDATES)
    df_llm = pd.read_csv(llm_file)

    sample_frames = []
    for path in sample_files:
        df_part = pd.read_csv(path)
        df_part["file_sample"] = os.path.basename(path)
        sample_frames.append(df_part)

    df_human = pd.concat(sample_frames, ignore_index=True)
    total_samples = len(df_human)

    df_human["human_score"] = pd.to_numeric(df_human["human_score"], errors="coerce")
    df_filled = df_human.dropna(subset=["human_score"]).copy()

    if df_filled.empty:
        raise ValueError(
            "Belum ada baris yang diisi kolom 'human_score' (1-5) pada file sampel validasi."
        )

    df_filled["human_score"] = df_filled["human_score"].round().astype(int)
    invalid_scores = df_filled[~df_filled["human_score"].between(1, 5)]
    if not invalid_scores.empty:
        raise ValueError(
            f"Ditemukan {len(invalid_scores)} baris dengan human_score di luar rentang 1-5."
        )

    df_merged = df_filled.merge(
        df_llm[["user_id_anon", "llm_score", "llm_sentiment", "llm_alasan"]],
        on="user_id_anon",
        how="inner",
    )
    df_merged["llm_score"] = pd.to_numeric(df_merged["llm_score"], errors="coerce")
    df_merged = df_merged.dropna(subset=["llm_score"]).copy()

    if df_merged.empty:
        raise ValueError(
            "Tidak ada pasangan data valid antara sampel manusia dan hasil LLM berdasarkan user_id_anon."
        )

    df_merged["llm_score"] = df_merged["llm_score"].round().astype(int)
    df_merged["human_sentiment"] = df_merged["human_score"].apply(score_to_sentiment)
    df_merged["llm_sentiment_from_score"] = df_merged["llm_score"].apply(score_to_sentiment)

    df_merged["exact_match"] = df_merged["human_score"] == df_merged["llm_score"]
    df_merged["tol1_match"] = (df_merged["human_score"] - df_merged["llm_score"]).abs() <= 1
    df_merged["sent_match"] = df_merged["human_sentiment"] == df_merged["llm_sentiment_from_score"]
    df_merged["score_diff"] = df_merged["llm_score"] - df_merged["human_score"]
    df_merged["abs_diff"] = df_merged["score_diff"].abs()

    n = len(df_merged)
    exact_rate = df_merged["exact_match"].mean() * 100
    tol1_rate = df_merged["tol1_match"].mean() * 100
    sent_rate = df_merged["sent_match"].mean() * 100
    mae = df_merged["abs_diff"].mean()

    mean_human = df_merged["human_score"].mean()
    mean_llm = df_merged["llm_score"].mean()
    mean_bias = df_merged["score_diff"].mean()
    llm_higher = int((df_merged["score_diff"] > 0).sum())
    llm_lower = int((df_merged["score_diff"] < 0).sum())
    exact_count = int(df_merged["exact_match"].sum())

    lines = [
        f"Waktu Evaluasi        : {datetime.now().isoformat(timespec='seconds')}",
        f"File Hasil LLM        : {llm_file}",
        f"Jumlah File Sampel    : {len(sample_files)} ({', '.join(os.path.basename(p) for p in sample_files)})",
        f"Total Baris Sampel    : {total_samples}",
        f"Baris Valid Dievaluasi: {n}",
        "",
        "=== METRIK AGREEMENT RATE (KEABSAHAN LABEL) ===",
        f"- Exact Score Agreement (1-5 sama persis) : {exact_count}/{n} ({exact_rate:.2f}%)",
        f"- Tolerance ±1 Agreement (|selisih| <= 1) : {int(df_merged['tol1_match'].sum())}/{n} ({tol1_rate:.2f}%)",
        f"- Polarity Agreement (negatif/netral/pos) : {int(df_merged['sent_match'].sum())}/{n} ({sent_rate:.2f}%)",
        f"- Mean Absolute Error (MAE) skor 1-5      : {mae:.4f}",
        "",
        "=== ANALISIS BIAS (LLM vs MANUSIA) ===",
        f"- Rata-rata Skor Manusia                  : {mean_human:.2f}",
        f"- Rata-rata Skor LLM                      : {mean_llm:.2f}",
        f"- Rata-rata Selisih (LLM - Manusia)       : {mean_bias:+.2f}",
        f"- LLM lebih tinggi dari Manusia           : {llm_higher}/{n} ({llm_higher / n * 100:.2f}%)",
        f"- LLM lebih rendah dari Manusia           : {llm_lower}/{n} ({llm_lower / n * 100:.2f}%)",
        "",
        "=== BREAKDOWN PER KATEGORI VIDEO ===",
    ]

    for kat, grp in df_merged.groupby("kategori_video"):
        lines.append(
            f"- {kat} (n={len(grp)}): "
            f"Exact={grp['exact_match'].mean() * 100:.2f}%, "
            f"Tol±1={grp['tol1_match'].mean() * 100:.2f}%, "
            f"Polarity={grp['sent_match'].mean() * 100:.2f}%, "
            f"MAE={grp['abs_diff'].mean():.4f}"
        )

    lines.append("")
    lines.append("=== BREAKDOWN PER FILE SAMPEL ===")
    for fname, grp in df_merged.groupby("file_sample"):
        lines.append(
            f"- {fname} (n={len(grp)}): "
            f"Exact={grp['exact_match'].mean() * 100:.2f}%, "
            f"Tol±1={grp['tol1_match'].mean() * 100:.2f}%, "
            f"Polarity={grp['sent_match'].mean() * 100:.2f}%"
        )

    mismatches = df_merged[~df_merged["exact_match"]]
    lines.append("")
    lines.append(f"=== DAFTAR PERBEDAAN SKOR ({len(mismatches)} kasus) ===")
    if mismatches.empty:
        lines.append("Tidak ada perbedaan skor antara manusia dan LLM.")
    else:
        for _, row in mismatches.iterrows():
            text_preview = str(row["text_anon"])[:100]
            h_alasan = "" if pd.isna(row.get("human_alasan")) else str(row.get("human_alasan"))
            l_alasan = "" if pd.isna(row.get("llm_alasan")) else str(row.get("llm_alasan"))
            lines.append(
                f"- [{row['user_id_anon']} | {row['kategori_video']} | {row['file_sample']}] "
                f"Human={row['human_score']} vs LLM={row['llm_score']} (diff={row['score_diff']:+d})"
            )
            lines.append(f"  Teks         : {text_preview}")
            lines.append(f"  Alasan Human : {h_alasan or '-'}")
            lines.append(f"  Alasan LLM   : {l_alasan or '-'}")

    report = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(report)

    print(report)
    print(f"Log evaluasi tersimpan di: {LOG_FILE}")


if __name__ == "__main__":
    main()
