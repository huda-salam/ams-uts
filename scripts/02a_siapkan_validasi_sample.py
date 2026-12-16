# Cara menjalankan:
#   python run.py sample
#   python run.py 02a

import pandas as pd

from scripts.config import (
    HITL_SAMPLE_PER_FILE,
    KATEGORI_LIST,
    RANDOM_STATE,
    RAW_DATA_FILE,
    VALIDASI_SAMPLE_DIR,
)

JUMLAH_FILE = 4
MIN_COMMENT_LEN = 20


def main() -> None:
    # 1. Validasi keberadaan dataset mentah hasil crawling & filter panjang >= 20 karakter
    if not RAW_DATA_FILE.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {RAW_DATA_FILE}")

    df = pd.read_csv(RAW_DATA_FILE)
    df = df[df["text_anon"].fillna("").astype(str).str.strip().str.len() >= MIN_COMMENT_LEN].copy()

    # Hitung kuota sampel per kategori secara merata sesuai HITL_SAMPLE_PER_FILE dari .env
    base, rem = divmod(HITL_SAMPLE_PER_FILE, len(KATEGORI_LIST))
    kuota_per_file = {
        kat: base + (1 if idx < rem else 0)
        for idx, kat in enumerate(KATEGORI_LIST)
    }

    # 2. Ambil sampel acak secara stratified per kategori video
    sampel_per_kategori: dict[str, pd.DataFrame] = {}
    for kat in KATEGORI_LIST:
        total_kat = JUMLAH_FILE * kuota_per_file[kat]
        df_kat = df[df["kategori_video"] == kat]
        if len(df_kat) < total_kat:
            raise ValueError(
                f"Data kategori '{kat}' hanya {len(df_kat)} baris, "
                f"butuh minimal {total_kat} baris ({JUMLAH_FILE} file x {kuota_per_file[kat]})."
            )
        sampel_per_kategori[kat] = (
            df_kat.sample(n=total_kat, random_state=RANDOM_STATE)
            .reset_index(drop=True)
        )

    # 3. Bagi sampel secara merata ke 4 file sesuai HITL_SAMPLE_PER_FILE
    VALIDASI_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for idx in range(JUMLAH_FILE):
        bagian = []
        for kat in KATEGORI_LIST:
            step = kuota_per_file[kat]
            start = idx * step
            bagian.append(sampel_per_kategori[kat].iloc[start : start + step])

        # Gabungkan seluruh kategori lalu acak urutan baris di dalam tiap file
        df_sample = (
            pd.concat(bagian, ignore_index=True)
            .sample(frac=1, random_state=RANDOM_STATE + idx)
            .reset_index(drop=True)
        )

        # Kolom disesuaikan agar blind & comparable dengan hasil LLM via user_id_anon
        df_out = df_sample[["user_id_anon", "video_id", "kategori_video", "kanal", "text_anon"]].copy()
        df_out["human_score"] = ""   # Diisi skor bulat 1-5 (3 = netral)
        df_out["human_alasan"] = ""  # Opsional

        out_path = VALIDASI_SAMPLE_DIR / f"sample_{idx + 1}.csv"
        df_out.to_csv(out_path, index=False)
        print(f"Tersimpan: {out_path} ({len(df_out)} baris)")


if __name__ == "__main__":
    main()
