import os
from anyio import Path
from openai import OpenAI
from dotenv import load_dotenv

env_path =  ".env"
load_dotenv(dotenv_path=env_path)

base_url="https://integrate.api.nvidia.com/v1"
api_key=os.getenv("NVIDIA_API_KEY")

print("API key:", api_key)

if api_key is None:
    raise ValueError("NVIDIA_API_KEY tidak ditemukan di environment variables. Pastikan .env sudah benar.")

client = OpenAI(
    base_url=base_url,
    api_key=api_key
)

models = client.models.list()
for m in models.data:
    if "nemotron" in m.id.lower() or "llama" in m.id.lower():
        print(m.id)