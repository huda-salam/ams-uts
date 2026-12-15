# Cara menjalankan:
#   python run.py crawl
#   python run.py 01

from datetime import datetime
from itertools import islice
import re

import pandas as pd
from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader

from scripts.config import LIMIT_PER_VIDEO, LOG_DIR, RAW_DATA_FILE
from scripts.utils import format_distribution, write_stats_log

STATS_LOG_FILE = LOG_DIR / "01_statistik_crawl.log"
MIN_COMMENT_LEN = 10

# Daftar 6 video (3 Edukasi/Pemanfaatan AI, 3 Dampak/Ancaman AI)
VIDEOS = [
    {"id": "avUsTRL5XS0", "kategori": "edukasi_pemanfaatan", "kanal": "Raymond Chin"},  # https://www.youtube.com/watch?v=avUsTRL5XS0
    {"id": "wAvlqGbaCw0", "kategori": "edukasi_pemanfaatan", "kanal": "MALAKA"},        # https://www.youtube.com/watch?v=wAvlqGbaCw0
    {"id": "rXNHIddjN_Y", "kategori": "edukasi_pemanfaatan", "kanal": "WPU"},           # https://www.youtube.com/watch?v=rXNHIddjN_Y
    {"id": "Ewp4tgJG1sY", "kategori": "dampak_ancaman", "kanal": "Raymond Chin"},       # https://www.youtube.com/watch?v=Ewp4tgJG1sY
    {"id": "l_-ULA7MRUQ", "kategori": "dampak_ancaman", "kanal": "Kompas.com"},         # https://www.youtube.com/watch?v=l_-ULA7MRUQ
    {"id": "waqKJZVAkn0", "kategori": "dampak_ancaman", "kanal": "Kompas.com"},         # https://www.youtube.com/watch?v=waqKJZVAkn0

    # --- Tambahan 4 video edukasi & pemanfaatan AI ---
    {"id": "IBDlZvq4fjo", "kategori": "edukasi_pemanfaatan", "kanal": "WPU"},              # https://www.youtube.com/watch?v=IBDlZvq4fjo
    {"id": "DHbDOOccQXI", "kategori": "edukasi_pemanfaatan", "kanal": "Freddie Kashawan"}, # https://www.youtube.com/watch?v=DHbDOOccQXI
    {"id": "j0WzkPCjrNw", "kategori": "edukasi_pemanfaatan", "kanal": "Agusleo Halim"},    # https://www.youtube.com/watch?v=j0WzkPCjrNw
    {"id": "46YUX0QHLIA", "kategori": "edukasi_pemanfaatan", "kanal": "Alvin Chandra"},    # https://www.youtube.com/watch?v=46YUX0QHLIA

    # --- Tambahan 4 video dampak & ancaman AI ---
    {"id": "aey4xkrz7zE", "kategori": "dampak_ancaman", "kanal": "Raymond Chin"},          # https://www.youtube.com/watch?v=aey4xkrz7zE
    {"id": "YaM-Y8RT4us", "kategori": "dampak_ancaman", "kanal": "Rumah Editor"},          # https://www.youtube.com/watch?v=YaM-Y8RT4us
    {"id": "l8qHTPQXDrg", "kategori": "dampak_ancaman", "kanal": "Deddy Corbuzier"},       # https://www.youtube.com/watch?v=l8qHTPQXDrg
    {"id": "_FcHPrRY5zg", "kategori": "dampak_ancaman", "kanal": "Kok Bisa?"},             # https://www.youtube.com/watch?v=_FcHPrRY5zg

]


def filter_ascii_whitespace(text: str) -> str:
    """Sisakan hanya karakter ASCII printable, ubah CRLF/newline & spasi ganda menjadi spasi tunggal."""
    cleaned = re.sub(r"[^\x20-\x7E\n\r\t]+", " ", str(text))
    cleaned = re.sub(r"[\r\n]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def mask_sensitive(text: str) -> str:
    """Samarkan mention, nomor HP, dan alamat email untuk anonimisasi data."""
    masked = re.sub(r"@\w+", "[USER]", text)
    masked = re.sub(r"\b\d{10,14}\b", "[PHONE]", masked)
    return re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[EMAIL]", masked)


def main() -> None:
    start_time = datetime.now()
    downloader = YoutubeCommentDownloader()
    rows: list[dict] = []

    # 1. Crawling komentar teratas dari seluruh video target
    for video in VIDEOS:
        url = f"https://www.youtube.com/watch?v={video['id']}"
        print(f"Mengambil komentar dari {video['kanal']} ({video['id']})...")
        try:
            comments = downloader.get_comments_from_url(url, sort_by=SORT_BY_POPULAR)
            for comment in islice(comments, LIMIT_PER_VIDEO):
                rows.append({
                    "video_id": video["id"],
                    "kategori_video": video["kategori"],
                    "kanal": video["kanal"],
                    "author_raw": comment.get("author", ""),
                    "text_raw": comment.get("text", ""),
                    "time_text": comment.get("time", ""),
                    "likes": comment.get("votes", 0),
                })
        except Exception as exc:
            print(f"Gagal mengambil {video['id']}: {exc}")

    df = pd.DataFrame(rows)
    total_raw = len(df)
    print(f"\nTotal komentar mentah: {total_raw}")

    # 2. Filter ASCII/whitespace, buang komentar terlalu pendek, dan deduplikasi teks
    df["text_raw"] = df["text_raw"].apply(filter_ascii_whitespace)
    df = df[df["text_raw"].str.len() >= MIN_COMMENT_LEN]
    df = df.drop_duplicates(subset=["text_raw"]).reset_index(drop=True)

    # 3. Anonimisasi ID pengguna & data sensitif, lalu buang kolom mentah
    df["user_id_anon"] = [f"User_{i + 1:04d}" for i in range(len(df))]
    df["text_anon"] = df["text_raw"].apply(mask_sensitive)
    df_clean_raw = df[
        ["user_id_anon", "video_id", "kategori_video", "kanal", "time_text", "likes", "text_anon"]
    ]

    # 4. Simpan dataset bersih & catat log statistik crawl
    RAW_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_clean_raw.to_csv(RAW_DATA_FILE, index=False)

    end_time = datetime.now()
    elapsed_hms, elapsed_sec = write_stats_log(
        log_path=STATS_LOG_FILE,
        start_time=start_time,
        end_time=end_time,
        metadata={
            "Limit/Video": LIMIT_PER_VIDEO,
            "Jumlah Video": len(VIDEOS),
            "Output": RAW_DATA_FILE,
            "Total Mentah": total_raw,
            "Total Bersih": len(df_clean_raw),
        },
        sections={
            "Distribusi Kategori Video": format_distribution(df_clean_raw["kategori_video"]),
            "Distribusi Kanal": format_distribution(df_clean_raw["kanal"]),
        },
    )

    print(f"\nSelesai dalam {elapsed_hms} ({elapsed_sec:.2f} detik)!")
    print(f"Total komentar unik setelah deduplikasi & anonimisasi: {len(df_clean_raw)}")
    print(f"Statistik crawl tersimpan di: {STATS_LOG_FILE}")


if __name__ == "__main__":
    main()
