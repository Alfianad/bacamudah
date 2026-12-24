"""Local or public GitHub Release LoRA adapter. Never fetch executable code."""
import json
import os
import shutil
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path
from threading import Lock

from .cloud import valid_release_url
from .data import ROOT
from .pairs import BASE_MODEL

ADAPTER_DIR = ROOT / "artifacts" / "qwen_simplifier"
ADAPTER_CACHE = ROOT / "artifacts" / ".adapter_cache"
ALLOWED = {"adapter_config.json", "adapter_model.safetensors", "training_metrics.json",
           "training_history.csv", "test_generations.csv", "challenge_generation.csv"}
REQUIRED = {"adapter_config.json","adapter_model.safetensors","training_metrics.json"}
LIMIT = 128 * 1024**2
_LOCK = Lock()


def adapter_url():
    return os.getenv("BACAMUDAH_QWEN_ADAPTER_URL","").strip()


def adapter_ready(folder=ADAPTER_DIR):
    folder=Path(folder)
    if not all((folder/name).is_file() for name in REQUIRED):
        return False
    try:
        config=json.loads((folder/"adapter_config.json").read_text(encoding="utf-8"))
        metrics=json.loads((folder/"training_metrics.json").read_text(encoding="utf-8"))
        return (config.get("base_model_name_or_path")==BASE_MODEL and
                metrics.get("base_model")==BASE_MODEL and
                (folder/"adapter_model.safetensors").stat().st_size>0)
    except (OSError,ValueError):
        return False


def adapter_path(url):
    return ADAPTER_CACHE / sha256(url.encode()).hexdigest()[:24]


def resolve_adapter(url=""):
    if not url:
        if not adapter_ready():
            raise FileNotFoundError("Adapter Qwen belum dilatih atau belum lengkap.")
        return ADAPTER_DIR
    if not valid_release_url(url):
        raise ValueError("Gunakan URL langsung ZIP adapter dari GitHub Releases.")
    import requests
    target=adapter_path(url)
    with _LOCK:
        if adapter_ready(target):
            return target
        ADAPTER_CACHE.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ADAPTER_CACHE) as tmp:
            tmp=Path(tmp)
            archive_path=tmp/"adapter.zip"
            total=0
            with requests.get(url,stream=True,timeout=(30,120)) as response, archive_path.open("wb") as out:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024*1024):
                    total+=len(chunk)
                    if total>LIMIT:
                        raise ValueError("Adapter ZIP terlalu besar.")
                    out.write(chunk)
            extracted=tmp/"model"
            extracted.mkdir()
            total=0
            prefix="artifacts/qwen_simplifier/"
            with zipfile.ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    if info.is_dir() or not info.filename.startswith(prefix):
                        continue
                    name=info.filename[len(prefix):]
                    if name not in ALLOWED:
                        continue
                    total+=info.file_size
                    if total>LIMIT:
                        raise ValueError("Adapter hasil ekstraksi terlalu besar.")
                    with archive.open(info) as src,(extracted/name).open("wb") as dst:
                        shutil.copyfileobj(src,dst)
            if not adapter_ready(extracted):
                raise ValueError("Adapter tidak lengkap atau model dasarnya tidak sesuai.")
            if target.exists():
                shutil.rmtree(target)
            extracted.rename(target)
    return target
