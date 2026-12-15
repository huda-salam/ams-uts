import os
import pandas as pd

INPUT_FILE = os.path.join("data", "01_dataset_ai_raw_anon.csv")
OUTPUT_DIR = os.path.join("data", "validasi_sample")

JUMLAH_FILE = 4
SAMPEL_PER_KATEGORI_PER_FILE = 5  # 5 edukasi_pemanfaatan + 5 dampak_ancaman = 10 komentar/file
RANDOM_STATE = 42
KATEGORI_LIST = ["edukasi_pemanfaatan", "dampak_ancaman"]


def main():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)
    total_per_kategori = JUMLAH_FILE * SAMPEL_PER_KATEGORI_PER_FILE

    sampel_per_kategori = {}
    for kat in KATEGORI_LIST:
        df_kat = df[df["kategori_video"] == kat]
        if len(df_kat) < total_per_kategori:
            raise ValueError(
                f"Data kategori '{kat}' hanya {len(df_kat)} baris, "
                f"butuh minimal {total_per_kategori} baris ({JUMLAH_FILE} file x {SAMPEL_PER_KATEGORI_PER_FILE})."
            )
        sampel_per_kategori[kat] = (
            df_kat.sample(n=total_per_kategori, random_state=RANDOM_STATE)
            .reset_index(drop=True)
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for i in range(JUMLAH_FILE):
        start = i * SAMPEL_PER_KATEGORI_PER_FILE
        end = start + SAMPEL_PER_KATEGORI_PER_FILE

        bagian = [
            sampel_per_kategori[kat].iloc[start:end]
            for kat in KATEGORI_LIST
        ]
        df_sample = (
            pd.concat(bagian, ignore_index=True)
            .sample(frac=1, random_state=RANDOM_STATE + i)
            .reset_index(drop=True)
        )

        # Kolom disesuaikan agar blind & comparable dengan hasil LLM via user_id_anon
        df_out = df_sample[["user_id_anon", "video_id", "kategori_video", "kanal", "text_anon"]].copy()
        df_out["human_score"] = ""   # Diisi skor bulat 1-5 (3 = netral)
        df_out["human_alasan"] = ""  # Opsional

        out_path = os.path.join(OUTPUT_DIR, f"02a_validasi_sample_{i + 1}.csv")
        df_out.to_csv(out_path, index=False)
        print(f"Tersimpan: {out_path} ({len(df_out)} baris)")


if __name__ == "__main__":
    main()
