import os
import io
import sys
import zipfile
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from bacamudah.cloud import local_ready, remote_config, cloud_enabled, valid_release_url, release_path, resolve_release


class CloudConfigTests(unittest.TestCase):
    def test_release_url(self):
        url = "https://github.com/example/bacamudah/releases/download/v1/checkpoint_indobert.zip"
        self.assertTrue(valid_release_url(url))
        self.assertFalse(valid_release_url("https://example.com/checkpoint.zip"))
        self.assertFalse(valid_release_url("https://github.com/example/bacamudah/releases/tag/v1"))
        self.assertEqual(release_path(url), release_path(url))

    def test_release_download_and_cache(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            for name in ("metrics.json", "config.json", "vocab.txt", "model.safetensors"):
                z.writestr("artifacts/indobert_readability/" + name, "mock")
            z.writestr("artifacts/indobert_readability/../unwanted.txt", "unwanted")
        payload = stream.getvalue()

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def raise_for_status(self): pass
            def iter_content(self, chunk_size): yield payload

        calls = []
        def fake_get(*args, **kwargs):
            calls.append(args)
            return FakeResponse()

        url = "https://github.com/example/bacamudah/releases/download/v1/checkpoint_indobert.zip"
        with tempfile.TemporaryDirectory() as directory, patch("bacamudah.cloud.RELEASE_CACHE", Path(directory)), patch.dict(sys.modules, {"requests": SimpleNamespace(get=fake_get)}):
            folder = resolve_release(url)
            self.assertTrue(local_ready(folder))
            self.assertFalse((folder.parent / "unwanted.txt").exists())
            self.assertEqual(resolve_release(url), folder)
            self.assertEqual(len(calls), 1)

    def test_local_checkpoint_ignores_missing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            self.assertFalse(local_ready(p))
            for name in ("metrics.json", "config.json", "vocab.txt", "model.safetensors"):
                (p / name).touch()
            self.assertTrue(local_ready(p))

    @patch.dict(os.environ, {"BACAMUDAH_MODEL_REPO": "example/bacamudah", "BACAMUDAH_MODEL_REVISION": "main"}, clear=True)
    def test_remote_env(self):
        self.assertEqual(remote_config(), ("example/bacamudah", "main"))
        self.assertTrue(cloud_enabled())


if __name__ == "__main__":
    unittest.main()
