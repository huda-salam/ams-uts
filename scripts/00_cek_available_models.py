# Cara menjalankan:
#   python run.py models
#   python run.py 00

from scripts.utils import create_llm_client

KEYWORDS = ("nemotron", "llama")


def main() -> None:
    """Tampilkan daftar model Nemotron/Llama yang tersedia pada endpoint NVIDIA NIM."""
    client = create_llm_client()
    models = client.models.list()

    print("=== MODEL TERSEDIA (NEMOTRON / LLAMA) ===")
    for model in models.data:
        if any(kw in model.id.lower() for kw in KEYWORDS):
            print(f"- {model.id}")


if __name__ == "__main__":
    main()
