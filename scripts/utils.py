"""Utilitas bersama untuk logging statistik, pemetaan sentimen, dan klien LLM."""

from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts.config import NVIDIA_API_KEY, NVIDIA_BASE_URL


def log_step(step: str, detail: str = "") -> None:
    """Cetak progres tahapan eksekusi ke terminal secara langsung (unbuffered)."""
    msg = f"[{step}]" if not detail else f"[{step}] {detail}"
    print(msg, flush=True)


def format_duration(start_time: datetime, end_time: datetime) -> tuple[str, float]:
    """Hitung selisih waktu dan kembalikan (format HH:MM:SS, total detik)."""
    elapsed = end_time - start_time
    return str(elapsed).split(".")[0], elapsed.total_seconds()


def format_distribution(series: pd.Series, dropna: bool = False) -> list[str]:
    """Format distribusi jumlah dan persentase nilai suatu Series pandas."""
    counts = series.value_counts(dropna=dropna)
    pcts = (series.value_counts(normalize=True, dropna=dropna) * 100).round(2)
    return [f"- {label}: {count} ({pcts[label]}%)" for label, count in counts.items()]


def write_stats_log(
    log_path: Path,
    start_time: datetime,
    end_time: datetime,
    metadata: dict[str, object],
    sections: dict[str, list[str]] | None = None,
) -> tuple[str, float]:
    """Simpan log statistik terstandar dengan waktu mulai, selesai, dan durasi."""
    elapsed_hms, elapsed_sec = format_duration(start_time, end_time)
    rows = {
        "Waktu Mulai": start_time.isoformat(timespec="seconds"),
        "Waktu Selesai": end_time.isoformat(timespec="seconds"),
        "Durasi": f"{elapsed_hms} ({elapsed_sec:.2f} detik)",
        **metadata,
    }
    pad = max(len(k) for k in rows)

    lines = [f"{key:<{pad}} : {val}" for key, val in rows.items()]
    if sections:
        for title, body_lines in sections.items():
            lines.append("")
            lines.append(f"{title}:")
            lines.extend(body_lines)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return elapsed_hms, elapsed_sec


def score_to_sentiment(score: int) -> str:
    """Petakan skor bilangan bulat 1-5 menjadi label polaritas sentimen."""
    if score <= 2:
        return "negatif"
    if score >= 4:
        return "positif"
    return "netral"


def resolve_existing_path(*candidates: Path, label: str = "File") -> Path:
    """Kembalikan path pertama yang tersedia dari daftar kandidat."""
    for path in candidates:
        if path.exists():
            return path
    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"{label} tidak ditemukan. Dicek: {checked}")


def create_llm_client():
    """Buat instance klien OpenAI untuk NVIDIA NIM menggunakan NVIDIA_API_KEY."""
    if not NVIDIA_API_KEY:
        raise ValueError(
            "NVIDIA_API_KEY tidak ditemukan di environment variables. Pastikan .env sudah benar."
        )
    from openai import OpenAI

    return OpenAI(base_url=NVIDIA_BASE_URL, api_key=NVIDIA_API_KEY)
