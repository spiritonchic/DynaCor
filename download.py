from huggingface_hub import hf_hub_download
from dotenv import load_dotenv

# Скачивание всего датасета (или отдельного файла, если указать filename)
# Для скачивания всего репозитория лучше использовать snapshot_download
from huggingface_hub import snapshot_download
import os

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

snapshot_download(
    repo_id="kiran06/breast_cancer_us",
    repo_type="dataset",
    local_dir="./breast_cancer_us",
    token=HF_TOKEN
)