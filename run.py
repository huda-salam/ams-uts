import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
ENV_FILE = ROOT_DIR / ".env"

TASKS = {
    "models": {
        "alias": "00",
        "script": SCRIPTS_DIR / "00_cek_available_models.py",
        "desc": "Cek daftar model LLM yang tersedia di NVIDIA NIM",
    },
    "crawl": {
        "alias": "01",
        "script": SCRIPTS_DIR / "01_youtube_crawl.py",
        "desc": "Crawling, filter ASCII/whitespace, & anonimisasi komentar YouTube",
    },
    "sample": {
        "alias": "02a",
        "script": SCRIPTS_DIR / "02a_siapkan_validasi_sample.py",
        "desc": "Siapkan 4 file sampel validasi HITL (40 komentar stratified)",
    },
    "label": {
        "alias": "02b",
        "script": SCRIPTS_DIR / "02b_labelling_using_llm.py",
        "desc": "Pelabelan sentimen & skor 1-5 menggunakan LLM",
    },
    "label-batch": {
        "alias": "02b2",
        "script": SCRIPTS_DIR / "02b2_labelling_using_llm_batch.py",
        "desc": "Pelabelan sentimen & skor 1-5 menggunakan LLM (mode batch)",
    },
    "eval": {
        "alias": "02c",
        "script": SCRIPTS_DIR / "02c_evaluasi_agreement.py",
        "desc": "Hitung agreement rate & analisis bias HITL vs LLM",
    },
    "preprocess": {
        "alias": "03",
        "script": SCRIPTS_DIR / "03_preprocessing.py",
        "desc": "Preprocessing teks NLP (case folding, slang, stopword, stemming)",
    },
    "train": {
        "alias": "04",
        "script": SCRIPTS_DIR / "04_modeling.py",
        "desc": "Split data 80:20, TF-IDF, dan pelatihan model NB, SVM, & LR",
    },
    "train-tuned": {
        "alias": "04b",
        "script": SCRIPTS_DIR / "04b_modeling_tuned.py",
        "desc": "Modeling tuned (TF-IDF ringkas, class weight & undersampling)",
    },
    "evaluate": {
        "alias": "05",
        "script": SCRIPTS_DIR / "05_evaluasi.py",
        "desc": "Evaluasi 3 model, error analysis, & visualisasi insight",
    },
    "evaluate-tuned": {
        "alias": "05b",
        "script": SCRIPTS_DIR / "05b_evaluasi_tuned.py",
        "desc": "Evaluasi model tuned & perbandingan dengan baseline",
    },
}

ALIASES = {info["alias"]: name for name, info in TASKS.items()}
ALL_SEQUENCE = ["crawl", "sample", "label", "preprocess", "train", "evaluate"]


def load_env_vars() -> dict[str, str]:
    """Muat .env ke os.environ dan kembalikan salinan env dengan PYTHONPATH ke root."""
    try:
        from dotenv import load_dotenv

        if ENV_FILE.exists():
            load_dotenv(dotenv_path=ENV_FILE, override=False)
    except ImportError:
        # Fallback jika run.py dijalankan dengan Python sistem tanpa python-dotenv
        if ENV_FILE.exists():
            for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    root_str = str(ROOT_DIR)
    env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str
    return env


def detect_python() -> str:
    """Deteksi interpreter Python di dalam venv sesuai OS, fallback ke sys.executable."""
    if sys.platform == "win32":
        candidates = [ROOT_DIR / "venv" / "Scripts" / "python.exe"]
    else:
        candidates = [
            ROOT_DIR / "venv" / "bin" / "python3",
            ROOT_DIR / "venv" / "bin" / "python",
        ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def print_menu(python_bin: str) -> None:
    print("Penggunaan: python run.py <perintah> [argumen...]\n")
    print(f"Python aktif : {python_bin}")
    print(f"Root proyek  : {ROOT_DIR}\n")
    print("Daftar perintah yang tersedia:")
    for name, info in TASKS.items():
        rel_script = info["script"].relative_to(ROOT_DIR)
        status = "" if info["script"].exists() else " [file tidak ditemukan]"
        label = f"{name} ({info['alias']})"
        print(f"  {label:<14} -> {str(rel_script):<40} ({info['desc']}){status}")
    print(f"  {'all':<14} -> {' -> '.join(ALL_SEQUENCE):<40} (Jalankan pipeline utama berurutan)")


def run_task(task_name: str, python_bin: str, env: dict[str, str], extra_args: list[str]) -> int:
    info = TASKS[task_name]
    script_path = info["script"]
    if not script_path.exists():
        print(f"[ERROR] File target tidak ditemukan: {script_path}", file=sys.stderr)
        return 1

    rel_script = script_path.relative_to(ROOT_DIR)
    print(f"\n>>> Menjalankan [{task_name}]: {rel_script}")
    result = subprocess.run(
        [python_bin, str(script_path), *extra_args],
        cwd=str(ROOT_DIR),
        env=env,
    )
    return result.returncode


def main() -> int:
    env = load_env_vars()
    python_bin = detect_python()

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print_menu(python_bin)
        return 0

    raw_task = sys.argv[1].lower()
    task_name = ALIASES.get(raw_task, raw_task)
    extra_args = sys.argv[2:]

    if task_name == "all":
        for step in ALL_SEQUENCE:
            code = run_task(step, python_bin, env, [])
            if code != 0:
                print(f"\n[STOP] Tahap '{step}' gagal dengan exit code {code}.", file=sys.stderr)
                return code
        print("\n[SELESAI] Seluruh tahap 'all' berhasil dijalankan.")
        print("Catatan: Isi kolom 'human_score' pada data/validasi_sample/*.csv lalu jalankan 'python run.py eval'.")
        return 0

    if task_name not in TASKS:
        print(f"[ERROR] Perintah tidak dikenal: '{task_name}'\n", file=sys.stderr)
        print_menu(python_bin)
        return 1

    return run_task(task_name, python_bin, env, extra_args)


if __name__ == "__main__":
    sys.exit(main())
