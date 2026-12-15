import os
import re
import json
import time
from datetime import datetime
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Ambil API Key dari environment variable (atau isi sementara untuk uji lokal)
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if NVIDIA_API_KEY is None:
    raise ValueError("NVIDIA_API_KEY tidak ditemukan di environment variables. Pastikan .env sudah benar.")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

MODEL_NAME = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")

SYSTEM_PROMPT = """Kamu adalah analis sentimen media sosial berbahasa Indonesia.
Tugasmu adalah menilai sentimen komentar YouTube terkait penggunaan AI di kampus dan tempat kerja.

Aturan penilaian:
1. Berikan skor bilangan bulat antara 1 sampai 5:
   - 1 = sangat negatif (penolakan keras, ketakutan besar, kritik tajam, pesimis ekstrem)
   - 2 = negatif (kritik, kekhawatiran, keraguan, sarkasme negatif)
   - 3 = netral (pertanyaan, opini seimbang/campuran, informatif, tidak memihak)
   - 4 = positif (dukungan, terbantu, optimis)
   - 5 = sangat positif (sangat antusias, pujian kuat, sangat terbantu)
2. Pahami konteks bahasa gaul, emoji, negasi, dan SARKASME.

Contoh:
- "AI ngebantu banget buat belajar coding dari nol, makasih bang!" -> {"score": 5, "sentiment": "positif", "alasan": "Merasa sangat terbantu dan antusias"}
- "Keren banget AI, bentar lagi kita semua nganggur massal nih wkwk" -> {"score": 2, "sentiment": "negatif", "alasan": "Sarkasme berisi kekhawatiran kehilangan pekerjaan"}
- "AI bagus sih buat kerja cepat, tapi tetap harus dicek ulang biar gak halu" -> {"score": 3, "sentiment": "netral", "alasan": "Opini seimbang antara manfaat dan risiko"}

WAJIB balas HANYA dalam format JSON valid tanpa teks tambahan:
{"score": 3, "sentiment": "netral", "alasan": "penjelasan maksimal 10 kata"}
"""

INPUT_FILE = "data/01_dataset_ai_raw_anon.csv"
OUTPUT_FILE = "data/02b_dataset_ai_labeled.csv"
LOG_FILE = "log/02b_llm_response_log.jsonl"
DIST_LOG_FILE = "log/02b_distribusi_sentimen.log"


def write_llm_log(record: dict, log_path: str = LOG_FILE):
    """Menyimpan satu entri log respons LLM ke file JSONL secara real-time."""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def label_with_nemotron(row_idx, user_id, text):
    timestamp = datetime.now().isoformat(timespec="seconds")
    raw_out = None
    usage_info = None

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Komentar: {text}"}
            ],
            temperature=0.0,
            max_tokens=512,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": False
                }
            }
        )
        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        msg = choice.message

        # Ambil content secara aman; fallback ke reasoning_content jika content bernilai None
        content_text = msg.content if msg.content is not None else getattr(msg, "reasoning_content", None)
        raw_out = content_text.strip() if isinstance(content_text, str) else ""

        if getattr(response, "usage", None):
            usage_info = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }

        match = re.search(r"\{.*\}", raw_out, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            score = max(1, min(5, int(round(float(data.get("score", 3))))))
            if score <= 2:
                sent = "negatif"
            elif score >= 4:
                sent = "positif"
            else:
                sent = "netral"
            alasan = data.get("alasan", "")

            write_llm_log({
                "timestamp": timestamp,
                "row_idx": int(row_idx),
                "user_id_anon": user_id,
                "status": "success",
                "finish_reason": finish_reason,
                "input_text": text,
                "raw_response": raw_out,
                "parsed": {"score": score, "sentiment": sent, "alasan": alasan},
                "usage": usage_info
            })
            return score, sent, alasan

        write_llm_log({
            "timestamp": timestamp,
            "row_idx": int(row_idx),
            "user_id_anon": user_id,
            "status": "parse_error",
            "finish_reason": finish_reason,
            "input_text": text,
            "raw_response": raw_out,
            "error": f"JSON parse failed (finish_reason={finish_reason})",
            "usage": usage_info
        })
        return None, "error", f"JSON parse failed ({finish_reason})"

    except Exception as e:
        write_llm_log({
            "timestamp": timestamp,
            "row_idx": int(row_idx),
            "user_id_anon": user_id,
            "status": "api_error",
            "input_text": text,
            "raw_response": raw_out,
            "error": str(e)
        })
        return None, "error", str(e)

# Muat data & cek checkpoint
start_time = datetime.now()
if os.path.exists(OUTPUT_FILE):
    df_work = pd.read_csv(OUTPUT_FILE)
    print("Melanjutkan dari checkpoint sebelumnya...")
else:
    df_work = pd.read_csv(INPUT_FILE)
    df_work["llm_score"] = None
    df_work["llm_sentiment"] = None
    df_work["llm_alasan"] = None

for idx, row in df_work.iterrows():
    if pd.notna(row["llm_sentiment"]) and row["llm_sentiment"] != "error":
        continue

    score, sent, alasan = label_with_nemotron(idx, row["user_id_anon"], row["text_anon"])
    df_work.at[idx, "llm_score"] = score
    df_work.at[idx, "llm_sentiment"] = sent
    df_work.at[idx, "llm_alasan"] = alasan

    if (idx + 1) % 25 == 0:
        df_work.to_csv(OUTPUT_FILE, index=False)
        print(f"Checkpoint tersimpan: {idx + 1}/{len(df_work)} baris diproses.")

    time.sleep(1.5)

df_work.to_csv(OUTPUT_FILE, index=False)
end_time = datetime.now()
elapsed = end_time - start_time
elapsed_hms = str(elapsed).split(".")[0]

dist_counts = df_work["llm_sentiment"].value_counts(dropna=False)
dist_pct = (df_work["llm_sentiment"].value_counts(normalize=True, dropna=False) * 100).round(2)

os.makedirs(os.path.dirname(DIST_LOG_FILE), exist_ok=True)
with open(DIST_LOG_FILE, "w", encoding="utf-8") as f:
    f.write(f"Waktu Mulai   : {start_time.isoformat(timespec='seconds')}\n")
    f.write(f"Waktu Selesai : {end_time.isoformat(timespec='seconds')}\n")
    f.write(f"Durasi        : {elapsed_hms} ({elapsed.total_seconds():.2f} detik)\n")
    f.write(f"Model         : {MODEL_NAME}\n")
    f.write(f"Input         : {INPUT_FILE}\n")
    f.write(f"Output        : {OUTPUT_FILE}\n")
    f.write(f"Total data    : {len(df_work)}\n\n")
    f.write("Distribusi Sentimen:\n")
    for label, count in dist_counts.items():
        f.write(f"- {label}: {count} ({dist_pct[label]}%)\n")

print(f"\nSelesai dalam {elapsed_hms} ({elapsed.total_seconds():.2f} detik)! Distribusi sentimen:")
print(dist_counts)
print(f"Log respons tersimpan di: {LOG_FILE}")
print(f"Statistik distribusi tersimpan di: {DIST_LOG_FILE}")