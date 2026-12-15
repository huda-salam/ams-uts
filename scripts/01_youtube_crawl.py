import os
import re
import pandas as pd
from itertools import islice
from dotenv import load_dotenv
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR

load_dotenv()

# Daftar 6 video (3 Edukasi/Pemanfaatan AI, 3 Dampak/Ancaman AI)
videos = [
    {"id": "avUsTRL5XS0", "kategori": "edukasi_pemanfaatan", "kanal": "Raymond Chin"},  # https://www.youtube.com/watch?v=avUsTRL5XS0
    {"id": "wAvlqGbaCw0", "kategori": "edukasi_pemanfaatan", "kanal": "MALAKA"},        # https://www.youtube.com/watch?v=wAvlqGbaCw0
    {"id": "rXNHIddjN_Y", "kategori": "edukasi_pemanfaatan", "kanal": "WPU"},           # https://www.youtube.com/watch?v=rXNHIddjN_Y
    {"id": "Ewp4tgJG1sY", "kategori": "dampak_ancaman", "kanal": "Raymond Chin"},       # https://www.youtube.com/watch?v=Ewp4tgJG1sY
    {"id": "l_-ULA7MRUQ", "kategori": "dampak_ancaman", "kanal": "Kompas.com"},         # https://www.youtube.com/watch?v=l_-ULA7MRUQ
    {"id": "waqKJZVAkn0", "kategori": "dampak_ancaman", "kanal": "Kompas.com"},         # https://www.youtube.com/watch?v=waqKJZVAkn0
]

downloader = YoutubeCommentDownloader()
rows = []
LIMIT_PER_VIDEO = int(os.getenv("LIMIT_PER_VIDEO", 20))

for v in videos:
    url = f"https://www.youtube.com/watch?v={v['id']}"
    print(f"Mengambil komentar dari {v['kanal']} ({v['id']})...")
    try:
        comments = downloader.get_comments_from_url(url, sort_by=SORT_BY_POPULAR)
        for c in islice(comments, LIMIT_PER_VIDEO):
            rows.append({
                "video_id": v["id"],
                "kategori_video": v["kategori"],
                "kanal": v["kanal"],
                "author_raw": c.get("author", ""),
                "text_raw": c.get("text", ""),
                "time_text": c.get("time", ""),
                "likes": c.get("votes", 0)
            })
    except Exception as e:
        print(f"Gagal mengambil {v['id']}: {e}")

df = pd.DataFrame(rows)
print(f"\nTotal komentar mentah: {len(df)}")

# 1. Filter hanya karakter ASCII (hapus emoji, ikon, gambar, dll.), rapikan newline & spasi, lalu hapus komentar kosong & duplikat
def filter_ascii_remove_crlf_spasi_ganda(text):
    text = re.sub(r"[^\x20-\x7E\n\r\t]+", " ", str(text))  # Sisakan hanya ASCII printable & whitespace
    text = re.sub(r"[\r\n]+", " ", text)                   # Ganti newline/linefeed menjadi spasi
    text = re.sub(r"\s+", " ", text).strip()               # Ganti spasi ganda/berlebih menjadi spasi tunggal
    return text

df["text_raw"] = df["text_raw"].apply(filter_ascii_remove_crlf_spasi_ganda)
df = df[df["text_raw"].str.len() >= 10]  # Buang komentar terlalu pendek/spam
df = df.drop_duplicates(subset=["text_raw"]).reset_index(drop=True)

# 2. Anonimisasi (menyamarkan identitas & data sensitif sesuai aturan UTS)
df["user_id_anon"] = [f"User_{i+1:04d}" for i in range(len(df))]

def mask_sensitive(text):
    text = re.sub(r"@\w+", "[USER]", text)                                  # Samarkan mention
    text = re.sub(r"\b\d{10,14}\b", "[PHONE]", text)                        # Samarkan no HP
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[EMAIL]", text)           # Samarkan email
    return text

df["text_anon"] = df["text_raw"].apply(mask_sensitive)

# Hapus kolom author_raw dan text_raw agar dataset bersih dari data pribadi
df_clean_raw = df[["user_id_anon", "video_id", "kategori_video", "kanal", "time_text", "likes", "text_anon"]]

# Simpan dataset bersih ke CSV
df_clean_raw.to_csv("data/01_dataset_ai_raw_anon.csv", index=False)

print(f"Total komentar unik setelah deduplikasi & anonimisasi: {len(df_clean_raw)}")
df_clean_raw.head()