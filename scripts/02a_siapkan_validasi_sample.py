# Cara menjalankan:
#   python run.py sample
#   python run.py 02a

import pandas as pd

from scripts.config import KATEGORI_LIST, RANDOM_STATE, RAW_DATA_FILE, VALIDASI_SAMPLE_DIR

JUMLAH_FILE = 4
SAMPEL_PER_KATEGORI_PER_FILE = 5  # 5 edukasi_pemanfaatan + 5 dampak_ancaman = 10 komentar/file


def main() -> None:
    # 1. Validasi keberadaan dataset mentah hasil crawling
    if not RAW_DATA_FILE.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {RAW_DATA_FILE}")

    df = pd.read_csv(RAW_DATA_FILE)
    total_per_kategori = JUMLAH_FILE * SAMPEL_PER_KATEGORI_PER_FILE

    # 2. Ambil sampel acak secara stratified per kategori video
    sampel_per_kategori: dict[str, pd.DataFrame] = {}
    for kat in KATEGORI_LIST:
        df_kat = df[df["kategori_video"] == kat]
        if len(df_kat) < total_per_kategori:
            raise ValueError(
                f"Data kategori '{kat}' hanya {len(df_kat)} baris, "
                f"butuh minimal {total_per_kategori} baris "
                f"({JUMLAH_FILE} file x {SAMPEL_PER_KATEGORI_PER_FILE})."
            )
        sampel_per_kategori[kat] = (
            df_kat.sample(n=total_per_kategori, random_state=RANDOM_STATE)
            .reset_index(drop=True)
        )

    # 3. Bagi sampel secara merata ke 4 file (5 edukasi + 5 dampak per file)
    VALIDASI_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for idx in range(JUMLAH_FILE):
        start = idx * SAMPEL_PER_KATEGORI_PER_FILE
        end = start + SAMPEL_PER_KATEGORI_PER_FILE

        # Gabungkan kedua kategori lalu acak urutan baris di dalam tiap file
        bagian = [sampel_per_kategori[kat].iloc[start:end] for kat in KATEGORI_LIST]
        df_sample = (
            pd.concat(bagian, ignore_index=True)
            .sample(frac=1, random_state=RANDOM_STATE + idx)
            .reset_index(drop=True)
        )

        # Kolom disesuaikan agar blind & comparable dengan hasil LLM via user_id_anon
        df_out = df_sample[["user_id_anon", "video_id", "kategori_video", "kanal", "text_anon"]].copy()
        df_out["human_score"] = ""   # Diisi skor bulat 1-5 (3 = netral)
        df_out["human_alasan"] = ""  # Opsional

        out_path = VALIDASI_SAMPLE_DIR / f"02a_validasi_sample_{idx + 1}.csv"
        df_out.to_csv(out_path, index=False)
        print(f"Tersimpan: {out_path} ({len(df_out)} baris)")


if __name__ == "__main__":
    main()
