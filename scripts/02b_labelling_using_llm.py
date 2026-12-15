# Cara menjalankan:
#   python run.py label
#   python run.py 02b

from datetime import datetime
import json
from pathlib import Path
import re
import time

import pandas as pd

from scripts.config import (
    LABELED_DATA_FILE,
    LLM_MODEL,
    LLM_RESPONSE_LOG_FILE,
    LOG_DIR,
    RAW_DATA_FILE,
)
from scripts.utils import (
    create_llm_client,
    format_distribution,
    score_to_sentiment,
    write_stats_log,
)

DIST_LOG_FILE = LOG_DIR / "02b_distribusi_sentimen.log"
CHECKPOINT_EVERY = 25
SLEEP_SECONDS = 1.5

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


def write_llm_log(record: dict, log_path: Path = LLM_RESPONSE_LOG_FILE) -> None:
    """Simpan satu entri log respons LLM ke file JSONL secara real-time."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def label_with_llm(client, row_idx: int, user_id: str, text: str) -> tuple[int | None, str, str]:
    """Kirim satu komentar ke API LLM dan kembalikan (score, sentiment, alasan)."""
    timestamp = datetime.now().isoformat(timespec="seconds")
    raw_out: str | None = None
    usage_info: dict[str, int] | None = None

    try:
        # Panggil API LLM dengan mode thinking dinonaktifkan agar respons langsung berupa JSON
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Komentar: {text}"},
            ],
            temperature=0.0,
            max_tokens=512,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        msg = choice.message

        # Ambil content secara aman; fallback ke reasoning_content jika content bernilai None
        content_text = (
            msg.content if msg.content is not None else getattr(msg, "reasoning_content", None)
        )
        raw_out = content_text.strip() if isinstance(content_text, str) else ""

        # Catat penggunaan token untuk pemantauan biaya/kuota
        if getattr(response, "usage", None):
            usage_info = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        # Ekstrak objek JSON dari respons LLM dan petakan skor 1-5 ke label sentimen
        match = re.search(r"\{.*\}", raw_out, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            score = max(1, min(5, int(round(float(data.get("score", 3))))))
            sentiment = score_to_sentiment(score)
            alasan = str(data.get("alasan", ""))

            write_llm_log({
                "timestamp": timestamp,
                "row_idx": int(row_idx),
                "user_id_anon": user_id,
                "status": "success",
                "finish_reason": finish_reason,
                "input_text": text,
                "raw_response": raw_out,
                "parsed": {"score": score, "sentiment": sentiment, "alasan": alasan},
                "usage": usage_info,
            })
            return score, sentiment, alasan

        write_llm_log({
            "timestamp": timestamp,
            "row_idx": int(row_idx),
            "user_id_anon": user_id,
            "status": "parse_error",
            "finish_reason": finish_reason,
            "input_text": text,
            "raw_response": raw_out,
            "error": f"JSON parse failed (finish_reason={finish_reason})",
            "usage": usage_info,
        })
        return None, "error", f"JSON parse failed ({finish_reason})"

    except Exception as exc:
        write_llm_log({
            "timestamp": timestamp,
            "row_idx": int(row_idx),
            "user_id_anon": user_id,
            "status": "api_error",
            "input_text": text,
            "raw_response": raw_out,
            "error": str(exc),
        })
        return None, "error", str(exc)


def main() -> None:
    start_time = datetime.now()
    client = create_llm_client()

    # 1. Muat dataset & lanjutkan dari checkpoint jika sudah tersedia
    if LABELED_DATA_FILE.exists():
        df_work = pd.read_csv(LABELED_DATA_FILE)
        print("Melanjutkan dari checkpoint sebelumnya...")
    else:
        if not RAW_DATA_FILE.exists():
            raise FileNotFoundError(f"File input tidak ditemukan: {RAW_DATA_FILE}")
        df_work = pd.read_csv(RAW_DATA_FILE)
        df_work["llm_score"] = None
        df_work["llm_sentiment"] = None
        df_work["llm_alasan"] = None

    # 2. Proses pelabelan baris per baris dengan checkpoint berkala
    LABELED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    for idx, row in df_work.iterrows():
        if pd.notna(row["llm_sentiment"]) and row["llm_sentiment"] != "error":
            continue

        score, sentiment, alasan = label_with_llm(
            client, idx, row["user_id_anon"], row["text_anon"]
        )
        df_work.at[idx, "llm_score"] = score
        df_work.at[idx, "llm_sentiment"] = sentiment
        df_work.at[idx, "llm_alasan"] = alasan

        if (idx + 1) % CHECKPOINT_EVERY == 0:
            df_work.to_csv(LABELED_DATA_FILE, index=False)
            print(f"Checkpoint tersimpan: {idx + 1}/{len(df_work)} baris diproses.")

        time.sleep(SLEEP_SECONDS)

    # 3. Simpan hasil akhir & catat statistik distribusi sentimen ke file log
    df_work.to_csv(LABELED_DATA_FILE, index=False)
    end_time = datetime.now()
    elapsed_hms, elapsed_sec = write_stats_log(
        log_path=DIST_LOG_FILE,
        start_time=start_time,
        end_time=end_time,
        metadata={
            "Model": LLM_MODEL,
            "Input": RAW_DATA_FILE,
            "Output": LABELED_DATA_FILE,
            "Total Data": len(df_work),
        },
        sections={
            "Distribusi Sentimen": format_distribution(df_work["llm_sentiment"]),
        },
    )

    print(f"\nSelesai dalam {elapsed_hms} ({elapsed_sec:.2f} detik)! Distribusi sentimen:")
    print(df_work["llm_sentiment"].value_counts(dropna=False))
    print(f"Log respons tersimpan di: {LLM_RESPONSE_LOG_FILE}")
    print(f"Statistik distribusi tersimpan di: {DIST_LOG_FILE}")


if __name__ == "__main__":
    main()
