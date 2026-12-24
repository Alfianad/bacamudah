"""Model yang telah dilatih dan generator; aplikasi tidak melatih ulang."""
import json
import os
from threading import RLock

import torch
from transformers import BertTokenizer, BertForSequenceClassification, AutoTokenizer, AutoModelForCausalLM

from .agent import MAX_TOKENS, GenerationLimitError
from .data import MODEL_DIR
from .prompts import build_messages, build_adapter_messages
from .pairs import BASE_MODEL

GENERATORS = {
    "Fine-tuned Qwen (0.5B)": BASE_MODEL,
    "Cepat (0.5B)": "Qwen/Qwen2.5-0.5B-Instruct",
    "Kualitas (1.5B)": "Qwen/Qwen2.5-1.5B-Instruct",
}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_cpu(device, low_memory=False):
    # Hindari terlalu banyak thread untuk inferensi satu kalimat; bisa diubah via environment.
    if device.type == "cpu":
        default = min(os.cpu_count() or 1, 2 if low_memory else 8)
        threads = int(os.environ.get("BACAMUDAH_THREADS", default))
        torch.set_num_threads(max(1, threads))


class ReadabilityModel:
    """BertForSequenceClassification hasil fine-tuning, hanya inferensi."""
    def __init__(self, model_dir=MODEL_DIR, low_memory=False):
        if not (model_dir / "metrics.json").is_file():
            raise FileNotFoundError(
                "Checkpoint IndoBERT belum siap. Jalankan train.py atau notebook Colab, "
                "lalu ekstrak folder artifacts/indobert_readability di folder proyek."
            )
        self.device = torch.device("cpu") if low_memory else get_device()
        configure_cpu(self.device, low_memory)
        self.lock = RLock()
        self.tokenizer = BertTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = BertForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True,
            **({"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True} if low_memory else {}),
        ).to(self.device)
        self.model.eval()
        self.evaluation = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        self.difficulty_index = self.model.config.label2id["Sulit"]

    def count_tokens(self, text):
        with self.lock:
            return len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False))

    def score(self, text):
        with self.lock, torch.inference_mode():
            encoded = self.tokenizer(text, return_tensors="pt", truncation=False).to(self.device)
            if encoded.input_ids.size(-1) > MAX_TOKENS:
                raise ValueError(f"Input terlalu panjang (maks. {MAX_TOKENS} token).")
            logits = self.model(**encoded).logits
            return float(torch.softmax(logits.float(), dim=-1)[0, self.difficulty_index].item())


def output_budget(source_token_count):
    """Panjang generasi adaptif, tidak selalu 768 token untuk satu kalimat."""
    return min(512, max(64, int(source_token_count * 1.8) + 32))


class Simplifier:
    """Generator Qwen yang dimuat hanya jika input dinilai sulit."""
    def __init__(self, mode="Cepat (0.5B)", low_memory=False, adapter_dir=None):
        self.device = torch.device("cpu") if low_memory else get_device()
        configure_cpu(self.device, low_memory)
        self.lock = RLock()
        name = GENERATORS[mode]
        self.fine_tuned = mode == "Fine-tuned Qwen (0.5B)"
        if self.fine_tuned and adapter_dir is None:
            raise FileNotFoundError("Adapter LoRA Qwen belum tersedia.")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        dtype = torch.bfloat16 if low_memory else (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dtype, **({"low_cpu_mem_usage": True} if low_memory else {})
        ).to(self.device)
        if self.fine_tuned:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_dir, is_trainable=False)
        self.model.eval()

    def simplify(self, original, previous, attempt):
        messages = (build_adapter_messages(original, previous if attempt > 1 else "", attempt)
                    if self.fine_tuned else build_messages(original, previous, attempt))
        with self.lock, torch.inference_mode():
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
            n = len(self.tokenizer.encode(original, add_special_tokens=False))
            budget = output_budget(n)
            output = self.model.generate(
                **inputs, max_new_tokens=budget, do_sample=False, use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            generated = output[0, inputs["input_ids"].shape[1]:]
            eos_ids = self.model.generation_config.eos_token_id
            eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
            if generated.numel() >= budget and int(generated[-1].item()) not in eos_ids:
                # Jangan menerima paragraf yang mungkin terpotong saat batas panjang habis.
                raise GenerationLimitError("Output mencapai batas token sebelum selesai.")
            return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
