# Cara menjalankan:
#   python run.py eval
#   python run.py 02c

from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts.config import DATA_DIR, LABELED_DATA_FILE, LOG_DIR, VALIDASI_SAMPLE_DIR
from scripts.utils import resolve_existing_path, score_to_sentiment, write_stats_log

EVAL_LOG_FILE = LOG_DIR / "02c_evaluasi_agreement.log"


def find_sample_files(sample_dir: Path) -> list[Path]:
    """Cari file sampel validasi (utamakan subfolder terisi/, fallback ke sample_dir)."""
    terisi_dir = sample_dir / "terisi"
    if terisi_dir.exists():
        terisi_files = sorted(terisi_dir.glob("*.csv"))
        if terisi_files:
            return terisi_files

    for pattern in ("sample_*.csv", "02a_validasi_sample_*.csv", "02_validasi_sample_*.csv"):
        files = sorted(sample_dir.glob(pattern))
        if files:
            return files
    return []


def main() -> None:
    start_time = datetime.now()

    # 1. Muat seluruh file sampel validasi manusia & file hasil pelabelan LLM
    sample_files = find_sample_files(VALIDASI_SAMPLE_DIR)
    if not sample_files:
        raise FileNotFoundError(f"Tidak ada file sampel validasi di folder: {VALIDASI_SAMPLE_DIR}")

    llm_file = resolve_existing_path(
        LABELED_DATA_FILE,
        DATA_DIR / "03_dataset_ai_labeled.csv",
        DATA_DIR / "dataset_ai_labeled.csv",
        label="File hasil LLM",
    )
    df_llm = pd.read_csv(llm_file)

    sample_frames = []
    for path in sample_files:
        df_part = pd.read_csv(path)
        df_part["file_sample"] = path.name
        sample_frames.append(df_part)

    # 2. Gabungkan sampel manusia dan validasi kolom human_score (wajib 1-5)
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

    # 3. Cocokkan baris sampel dengan hasil LLM menggunakan user_id_anon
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

    # 4. Hitung metrik kecocokan (exact, toleransi ±1, polaritas) dan selisih skor
    df_merged["llm_score"] = df_merged["llm_score"].round().astype(int)
    df_merged["human_sentiment"] = df_merged["human_score"].apply(score_to_sentiment)
    df_merged["llm_sentiment_from_score"] = df_merged["llm_score"].apply(score_to_sentiment)

    df_merged["exact_match"] = df_merged["human_score"] == df_merged["llm_score"]
    df_merged["tol1_match"] = (df_merged["human_score"] - df_merged["llm_score"]).abs() <= 1
    df_merged["sent_match"] = df_merged["human_sentiment"] == df_merged["llm_sentiment_from_score"]
    df_merged["score_diff"] = df_merged["llm_score"] - df_merged["human_score"]
    df_merged["abs_diff"] = df_merged["score_diff"].abs()

    n = len(df_merged)
    exact_count = int(df_merged["exact_match"].sum())
    tol1_count = int(df_merged["tol1_match"].sum())
    sent_count = int(df_merged["sent_match"].sum())
    llm_higher = int((df_merged["score_diff"] > 0).sum())
    llm_lower = int((df_merged["score_diff"] < 0).sum())

    # 5. Susun ringkasan metrik, analisis bias, breakdown, & daftar kasus beda skor
    kat_lines = [
        (
            f"- {kat} (n={len(grp)}): "
            f"Exact={grp['exact_match'].mean() * 100:.2f}%, "
            f"Tol±1={grp['tol1_match'].mean() * 100:.2f}%, "
            f"Polarity={grp['sent_match'].mean() * 100:.2f}%, "
            f"MAE={grp['abs_diff'].mean():.4f}"
        )
        for kat, grp in df_merged.groupby("kategori_video")
    ]
    file_lines = [
        (
            f"- {fname} (n={len(grp)}): "
            f"Exact={grp['exact_match'].mean() * 100:.2f}%, "
            f"Tol±1={grp['tol1_match'].mean() * 100:.2f}%, "
            f"Polarity={grp['sent_match'].mean() * 100:.2f}%"
        )
        for fname, grp in df_merged.groupby("file_sample")
    ]

    mismatches = df_merged[~df_merged["exact_match"]]
    mismatch_lines: list[str] = []
    if mismatches.empty:
        mismatch_lines.append("Tidak ada perbedaan skor antara manusia dan LLM.")
    else:
        for _, row in mismatches.iterrows():
            h_alasan = "" if pd.isna(row.get("human_alasan")) else str(row.get("human_alasan"))
            l_alasan = "" if pd.isna(row.get("llm_alasan")) else str(row.get("llm_alasan"))
            mismatch_lines.extend([
                f"- [{row['user_id_anon']} | {row['kategori_video']} | {row['file_sample']}] "
                f"Human={row['human_score']} vs LLM={row['llm_score']} (diff={row['score_diff']:+d})",
                f"  Teks         : {str(row['text_anon'])[:100]}",
                f"  Alasan Human : {h_alasan or '-'}",
                f"  Alasan LLM   : {l_alasan or '-'}",
            ])

    # 6. Simpan laporan evaluasi lengkap ke file log & tampilkan di terminal
    end_time = datetime.now()
    write_stats_log(
        log_path=EVAL_LOG_FILE,
        start_time=start_time,
        end_time=end_time,
        metadata={
            "File Hasil LLM": llm_file,
            "Jumlah File Sampel": f"{len(sample_files)} ({', '.join(p.name for p in sample_files)})",
            "Total Baris Sampel": total_samples,
            "Baris Valid Dievaluasi": n,
        },
        sections={
            "METRIK AGREEMENT RATE (KEABSAHAN LABEL)": [
                f"- Exact Score Agreement (1-5 sama persis) : {exact_count}/{n} ({exact_count / n * 100:.2f}%)",
                f"- Tolerance ±1 Agreement (|selisih| <= 1) : {tol1_count}/{n} ({tol1_count / n * 100:.2f}%)",
                f"- Polarity Agreement (negatif/netral/pos) : {sent_count}/{n} ({sent_count / n * 100:.2f}%)",
                f"- Mean Absolute Error (MAE) skor 1-5      : {df_merged['abs_diff'].mean():.4f}",
            ],
            "ANALISIS BIAS (LLM vs MANUSIA)": [
                f"- Rata-rata Skor Manusia                  : {df_merged['human_score'].mean():.2f}",
                f"- Rata-rata Skor LLM                      : {df_merged['llm_score'].mean():.2f}",
                f"- Rata-rata Selisih (LLM - Manusia)       : {df_merged['score_diff'].mean():+.2f}",
                f"- LLM lebih tinggi dari Manusia           : {llm_higher}/{n} ({llm_higher / n * 100:.2f}%)",
                f"- LLM lebih rendah dari Manusia           : {llm_lower}/{n} ({llm_lower / n * 100:.2f}%)",
            ],
            "BREAKDOWN PER KATEGORI VIDEO": kat_lines,
            "BREAKDOWN PER FILE SAMPEL": file_lines,
            f"DAFTAR PERBEDAAN SKOR ({len(mismatches)} kasus)": mismatch_lines,
        },
    )

    print(EVAL_LOG_FILE.read_text(encoding="utf-8"))
    print(f"Log evaluasi tersimpan di: {EVAL_LOG_FILE}")


if __name__ == "__main__":
    main()
