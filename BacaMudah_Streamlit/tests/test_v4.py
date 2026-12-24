import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from bacamudah.adapter import adapter_ready, resolve_adapter
from bacamudah.data import split_dataset
from bacamudah.pairs import BASE_MODEL, prepare_pairs, reference_overlap
from bacamudah.prompts import build_adapter_messages
from bacamudah.agent import run_agent


class V4Tests(unittest.TestCase):
    def test_training_pairs_split(self):
        all_ids=[]
        for split,n in zip(split_dataset(), [154,33,33]):
            pairs,dropped=prepare_pairs(split)
            self.assertEqual(len(pairs),n)
            self.assertEqual(dropped,0)
            all_ids.extend(p['pair_id'] for p in pairs)
        self.assertEqual(len(set(all_ids)),220)

    def test_adapter_prompt(self):
        messages=build_adapter_messages("Proses AI tidak berubah selama 12 hari.")
        self.assertIn("bukan meringkas",messages[0]["content"])
        self.assertIn("Proses AI tidak berubah selama 12 hari.",messages[1]["content"])
        self.assertNotEqual(messages,build_adapter_messages("Proses AI tidak berubah selama 12 hari.",attempt=2))

    def test_reference_overlap(self):
        self.assertEqual(reference_overlap("Ini teks","ini teks"),1.0)
        self.assertEqual(reference_overlap("Apel","Pisang"),0.0)

    def test_rejected_output_visible(self):
        r=run_agent("Data 20.",1,lambda _: .9,lambda *_:"Data 21.",lambda x:len(x.split()))
        self.assertEqual(r["trace"][-1]["candidate"], "Data 21.")
        self.assertIsNone(r["trace"][-1]["skor_sulit"])

    def test_adapter_zip_validated_and_cached(self):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,"w") as zipped:
            prefix="artifacts/qwen_simplifier/"
            zipped.writestr(prefix+"adapter_config.json",json.dumps({"base_model_name_or_path":BASE_MODEL}))
            zipped.writestr(prefix+"adapter_model.safetensors",b"mock")
            zipped.writestr(prefix+"training_metrics.json",json.dumps({"base_model":BASE_MODEL}))
            zipped.writestr(prefix+"../escape.py","bad")
        payload=buffer.getvalue()
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def raise_for_status(self): pass
            def iter_content(self,chunk_size): yield payload
        calls=[]
        def fake_get(*args,**kwargs):
            calls.append(args); return FakeResponse()
        url="https://github.com/example/bacamudah/releases/download/v4/checkpoint_qwen_v4.zip"
        with tempfile.TemporaryDirectory() as tmp,patch("bacamudah.adapter.ADAPTER_CACHE",Path(tmp)),patch.dict("sys.modules",{"requests":SimpleNamespace(get=fake_get)}):
            folder=resolve_adapter(url)
            self.assertTrue(adapter_ready(folder))
            self.assertFalse((folder.parent/"escape.py").exists())
            self.assertEqual(folder,resolve_adapter(url))
            self.assertEqual(len(calls),1)

    def test_incompatible_adapter_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"adapter_config.json").write_text('{"base_model_name_or_path":"wrong"}')
            (root/"training_metrics.json").write_text(json.dumps({"base_model":BASE_MODEL}))
            (root/"adapter_model.safetensors").write_bytes(b"mock")
            self.assertFalse(adapter_ready(root))


if __name__=="__main__":
    unittest.main()
