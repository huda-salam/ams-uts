import os
from pathlib import Path
from dotenv import dotenv_values

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"

DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "log"
VALIDASI_SAMPLE_DIR = DATA_DIR / "validasi_sample"

RAW_DATA_FILE = DATA_DIR / "01_dataset_ai_raw_anon.csv"
LABELED_DATA_FILE = DATA_DIR / "02b_dataset_ai_labeled.csv"
LOG_FILE = LOG_DIR / "02b_llm_response_log.jsonl"
KAMUS_ALAY_FILE = ROOT_DIR / "01_data" / "raw" / "kamus_alay.csv"
CLEAN_DATA_FILE = ROOT_DIR / "01_data" / "processed" / "dataset_ai_clean.csv"
OUTPUT_DIR = ROOT_DIR / "03_outputs"
MODELS_DIR = OUTPUT_DIR / "models"
RANDOM_STATE = 42


def _auto_cast(value: str):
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


_env_data = dotenv_values(ENV_FILE) if ENV_FILE.exists() else {}
for _key, _val in _env_data.items():
    if _key and _key.isidentifier():
        globals()[_key] = _auto_cast(_val)
        os.environ.setdefault(_key, "" if _val is None else str(_val))
