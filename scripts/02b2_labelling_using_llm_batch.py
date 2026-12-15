# Cara menjalankan:
#   python run.py label-batch
#   python run.py 02b2

from datetime import datetime
import json
from pathlib import Path
import re
import time

import pandas as pd

from scripts.config import (
    LABELED_DATA_FILE,
    LLM_BATCH_SIZE,
    LLM_MODEL,
    LOG_DIR,
    RAW_DATA_FILE,
)
from scripts.utils import (
    create_llm_client,
    format_distribution,
    score_to_sentiment,
    write_stats_log,
)

BATCH_RESPONSE_LOG_FILE = LOG_DIR / "02b2_llm_batch_response_log.jsonl"
DIST_LOG_FILE = LOG_DIR / "02b2_distribusi_sentimen.log"
SLEEP_SECONDS = 1.5

SYSTEM_PROMPT = """Kamu adalah analis sentimen media sosial berbahasa Indonesia.
Tugasmu adalah menilai sentimen sekumpulan komentar YouTube terkait penggunaan AI di kampus dan tempat kerja.

Aturan penilaian untuk SETIAP komentar:
1. Berikan skor bilangan bulat antara 1 sampai 5:
   - 1 = sangat negatif (penolakan keras, ketakutan besar, kritik tajam, pesimis ekstrem)
   - 2 = negatif (kritik, kekhawatiran, keraguan, sarkasme negatif)
   - 3 = netral (pertanyaan, opini seimbang/campuran, informatif, tidak memihak)
   - 4 = positif (dukungan, terbantu, optimis)
   - 5 = sangat positif (sangat antusias, pujian kuat, sangat terbantu)
2. Pahami konteks bahasa gaul, emoji, negasi, dan SARKASME.
3. Pertahankan "user_id_anon" persis sesuai input dan kembalikan hasil untuk SELURUH item pada batch.

WAJIB balas HANYA dalam format JSON array valid tanpa teks tambahan:
[
  {"user_id_anon": "User_0001", "score": 3, "sentiment": "netral", "alasan": "penjelasan maksimal 10 kata"}
]
"""


def write_batch_log(record: dict, log_path: Path = BATCH_RESPONSE_LOG_FILE) -> None:
    """Simpan satu entri log respons batch LLM ke file JSONL secara real-time."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def label_batch_with_llm(
    client,
    batch_idx: int,
    batch_items: list[dict[str, str]],
) -> dict[str, tuple[int | None, str, str]]:
    """Kirim satu batch komentar ke API LLM dan kembalikan hasil per user_id_anon."""
    timestamp = datetime.now().isoformat(timespec="seconds")
    raw_out: str | None = None
    usage_info: dict[str, int] | None = None
    user_ids = [item["user_id_anon"] for item in batch_items]

    try:
        # Panggil API LLM dengan mode thinking dinonaktifkan dan max_tokens proporsional
        payload = json.dumps(batch_items, ensure_ascii=False)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Daftar komentar:\n{payload}"},
            ],
            temperature=0.0,
            max_tokens=max(512, len(batch_items) * 120),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        msg = choice.message

        content_text = (
            msg.content if msg.content is not None else getattr(msg, "reasoning_content", None)
        )
        raw_out = content_text.strip() if isinstance(content_text, str) else ""

        if getattr(response, "usage", None):
            usage_info = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        # Ekstrak JSON array dari respons LLM dan petakan berdasarkan user_id_anon
        match = re.search(r"\[.*\]", raw_out, re.DOTALL)
        if match:
            parsed_list = json.loads(match.group(0))
            results: dict[str, tuple[int | None, str, str]] = {}
            for entry in parsed_list:
                uid = str(entry.get("user_id_anon", "")).strip()
                if not uid:
                    continue
                score = max(1, min(5, int(round(float(entry.get("score", 3))))))
                sentiment = score_to_sentiment(score)
                alasan = str(entry.get("alasan", ""))
                results[uid] = (score, sentiment, alasan)

            # Tandai item yang terlewat dari respons agar bisa diproses ulang
            missing = [uid for uid in user_ids if uid not in results]
            for uid in missing:
                results[uid] = (None, "error", "Missing in batch JSON response")

            write_batch_log({
                "timestamp": timestamp,
                "batch_idx": batch_idx,
                "batch_size": len(batch_items),
                "user_ids": user_ids,
                "missing_ids": missing,
                "status": "success" if not missing else "partial_success",
                "finish_reason": finish_reason,
                "raw_response": raw_out,
                "usage": usage_info,
            })
            return results

        write_batch_log({
            "timestamp": timestamp,
            "batch_idx": batch_idx,
            "batch_size": len(batch_items),
            "user_ids": user_ids,
            "status": "parse_error",
            "finish_reason": finish_reason,
            "raw_response": raw_out,
            "error": f"JSON array parse failed (finish_reason={finish_reason})",
            "usage": usage_info,
        })
        return {uid: (None, "error", f"JSON parse failed ({finish_reason})") for uid in user_ids}

    except Exception as exc:
        write_batch_log({
            "timestamp": timestamp,
            "batch_idx": batch_idx,
            "batch_size": len(batch_items),
            "user_ids": user_ids,
            "status": "api_error",
            "raw_response": raw_out,
            "error": str(exc),
        })
        return {uid: (None, "error", str(exc)) for uid in user_ids}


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

    # 2. Kumpulkan indeks baris yang belum berlabel valid, lalu proses per batch
    pending_indices = [
        idx
        for idx, row in df_work.iterrows()
        if pd.isna(row["llm_sentiment"]) or row["llm_sentiment"] == "error"
    ]
    total_batches = (len(pending_indices) + LLM_BATCH_SIZE - 1) // LLM_BATCH_SIZE
    print(f"Baris pending: {len(pending_indices)} | Batch size: {LLM_BATCH_SIZE} | Total batch: {total_batches}")

    LABELED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    for b_idx, start in enumerate(range(0, len(pending_indices), LLM_BATCH_SIZE), start=1):
        chunk_indices = pending_indices[start : start + LLM_BATCH_SIZE]
        batch_items = [
            {
                "user_id_anon": str(df_work.at[idx, "user_id_anon"]),
                "komentar": str(df_work.at[idx, "text_anon"]),
            }
            for idx in chunk_indices
        ]

        print(f"Memproses batch {b_idx}/{total_batches} ({len(batch_items)} komentar)...")
        batch_results = label_batch_with_llm(client, b_idx, batch_items)

        for idx in chunk_indices:
            uid = str(df_work.at[idx, "user_id_anon"])
            score, sentiment, alasan = batch_results.get(
                uid, (None, "error", "ID tidak ditemukan")
            )
            df_work.at[idx, "llm_score"] = score
            df_work.at[idx, "llm_sentiment"] = sentiment
            df_work.at[idx, "llm_alasan"] = alasan

        # Simpan checkpoint setiap selesai 1 batch
        df_work.to_csv(LABELED_DATA_FILE, index=False)
        if b_idx < total_batches:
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
            "Batch Size": LLM_BATCH_SIZE,
            "Total Batch Diproses": total_batches,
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
    print(f"Log respons batch tersimpan di: {BATCH_RESPONSE_LOG_FILE}")
    print(f"Statistik distribusi tersimpan di: {DIST_LOG_FILE}")


if __name__ == "__main__":
    main()
