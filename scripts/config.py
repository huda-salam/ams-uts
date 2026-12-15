"""Konfigurasi terpusat: path proyek, konstanta default, dan variabel .env."""

import os
from pathlib import Path

from dotenv import dotenv_values

# Direktori utama proyek
ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"

DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "log"
VALIDASI_SAMPLE_DIR = DATA_DIR / "validasi_sample"

OUTPUT_DIR = ROOT_DIR / "03_outputs"
MODELS_DIR = OUTPUT_DIR / "models"
MODELS_TUNED_DIR = OUTPUT_DIR / "models_tuned"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

# File data & log utama
RAW_DATA_FILE = DATA_DIR / "01_dataset_ai_raw_anon.csv"
LABELED_DATA_FILE = DATA_DIR / "02b_dataset_ai_labeled.csv"
LLM_RESPONSE_LOG_FILE = LOG_DIR / "02b_llm_response_log.jsonl"
LOG_FILE = LLM_RESPONSE_LOG_FILE  # Alias kompatibilitas
KAMUS_ALAY_FILE = ROOT_DIR / "01_data" / "raw" / "kamus_alay.csv"
CLEAN_DATA_FILE = ROOT_DIR / "01_data" / "processed" / "dataset_ai_clean.csv"

# Konstanta domain & modeling
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_LLM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_LLM_BATCH_SIZE = 10
DEFAULT_LIMIT_PER_VIDEO = 20
RANDOM_STATE = 42
KATEGORI_LIST = ["edukasi_pemanfaatan", "dampak_ancaman"]
SENTIMENT_ORDER = ["negatif", "netral", "positif"]


def _auto_cast(value: str | None):
    """Konversi otomatis nilai string .env menjadi bool, int, float, atau str."""
    if value is None:
        return None
    stripped = value.strip()
    lowered = stripped.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        pass
    return stripped


# Muat seluruh pasangan KEY=VALUE dari .env menjadi konstanta modul
_env_data = dotenv_values(ENV_FILE) if ENV_FILE.exists() else {}
for _key, _val in _env_data.items():
    if _key and _key.isidentifier():
        globals()[_key] = _auto_cast(_val)
        os.environ.setdefault(_key, "" if _val is None else str(_val))

# Nilai fallback yang terjamin selalu terdefinisi
NVIDIA_API_KEY = globals().get("NVIDIA_API_KEY") or os.getenv("NVIDIA_API_KEY")
LIMIT_PER_VIDEO = int(globals().get("LIMIT_PER_VIDEO", DEFAULT_LIMIT_PER_VIDEO))
LLM_MODEL = str(globals().get("LLM_MODEL", DEFAULT_LLM_MODEL))
LLM_BATCH_SIZE = max(1, int(globals().get("LLM_BATCH_SIZE", DEFAULT_LLM_BATCH_SIZE)))
