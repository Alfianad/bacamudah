"""Resolve the fine-tuned checkpoint locally or from a Hugging Face model repo."""
import os
from pathlib import Path

from .data import MODEL_DIR

WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json")
ALLOW_PATTERNS = [
    "*.safetensors", "model.safetensors.index.json", "config.json",
    "vocab.txt", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "metrics.json",
]


def local_ready(folder=MODEL_DIR):
    folder = Path(folder)
    return (
        (folder / "metrics.json").is_file()
        and (folder / "config.json").is_file()
        and (folder / "vocab.txt").is_file()
        and any((folder / name).is_file() for name in WEIGHT_FILES)
    )


def remote_config():
    repo = os.getenv("BACAMUDAH_MODEL_REPO", "").strip()
    revision = os.getenv("BACAMUDAH_MODEL_REVISION", "main").strip() or "main"
    return repo, revision


def cloud_enabled():
    return bool(remote_config()[0] or release_config()) or os.getenv("BACAMUDAH_CLOUD", "0") == "1"


def fetch_metrics(repo_id, revision):
    """Download only the small metrics file; loading the UI does not load models."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        repo_id=repo_id, filename="metrics.json", revision=revision,
        token=os.getenv("HF_TOKEN") or None,
    ))


def resolve_snapshot(repo_id, revision):
    """Fetch model/tokenizer files lazily and reuse the local Hub cache."""
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(
        repo_id=repo_id, revision=revision, allow_patterns=ALLOW_PATTERNS,
        token=os.getenv("HF_TOKEN") or None,
    ))
    if not local_ready(folder):
        raise FileNotFoundError(
            "Checkpoint di Hugging Face belum lengkap. Unggah isi artifacts/indobert_readability "
            "(model.safetensors, config.json, vocab.txt, konfigurasi tokenizer, metrics.json)."
        )
    return folder

# GitHub Release is the simplest option for this project: deploy the source
# repository and attach the existing checkpoint_indobert.zip to a release.
from hashlib import sha256
from threading import Lock
from urllib.parse import urlsplit
import re
import shutil
import tempfile
import zipfile

_RELEASE_LOCK = Lock()
RELEASE_CACHE = MODEL_DIR.parent / ".release_cache"
MAX_ARCHIVE_BYTES = 2 * 1024**3


def release_config():
    return os.getenv("BACAMUDAH_CHECKPOINT_URL", "").strip()


def valid_release_url(url):
    parsed = urlsplit(url)
    return (
        parsed.scheme == "https" and parsed.netloc == "github.com"
        and bool(re.fullmatch(r"/[^/]+/[^/]+/releases/download/[^/]+/[^/]+\.zip", parsed.path))
        and not parsed.query and not parsed.fragment
    )


def release_path(url):
    return RELEASE_CACHE / sha256(url.encode("utf-8")).hexdigest()[:24]


def resolve_release(url):
    """Download a public release ZIP to disk and extract only expected model files."""
    if not valid_release_url(url):
        raise ValueError("Gunakan URL HTTPS langsung ke ZIP pada GitHub Releases.")
    import requests
    target = release_path(url)
    with _RELEASE_LOCK:
        if local_ready(target):
            return target
        RELEASE_CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RELEASE_CACHE) as tmp:
            tmp = Path(tmp)
            archive_path = tmp / "checkpoint.zip"
            # Stream into a file to avoid keeping a 500 MB ZIP in RAM.
            with requests.get(url, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                total = 0
                with archive_path.open("wb") as out:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        total += len(chunk)
                        if total >= MAX_ARCHIVE_BYTES:
                            raise ValueError("ZIP checkpoint terlalu besar.")
                        out.write(chunk)
            unpacked = tmp / "model"
            unpacked.mkdir()
            total = 0
            prefix = "artifacts/indobert_readability/"
            with zipfile.ZipFile(archive_path) as archive:
                for item in archive.infolist():
                    if item.is_dir() or not item.filename.startswith(prefix):
                        continue
                    name = item.filename[len(prefix):]
                    if "/" in name or "\\" in name:
                        continue
                    if name not in ALLOW_PATTERNS and not name.endswith(".safetensors"):
                        continue
                    total += item.file_size
                    if total >= MAX_ARCHIVE_BYTES:
                        raise ValueError("Checkpoint setelah ekstraksi terlalu besar.")
                    with archive.open(item) as source, (unpacked / name).open("wb") as out:
                        shutil.copyfileobj(source, out)
            if not local_ready(unpacked):
                raise FileNotFoundError("Checkpoint ZIP tidak lengkap. Gunakan hasil unduhan Colab V2 asli.")
            if target.exists():
                # Only this app's generated cache may be replaced.
                shutil.rmtree(target)
            unpacked.rename(target)
        return target
