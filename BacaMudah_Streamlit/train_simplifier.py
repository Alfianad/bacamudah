"""Supervised LoRA fine-tuning for Qwen, using only assistant-token loss."""
import argparse
import gc
import json
import random
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model

from bacamudah.agent import numbers
from bacamudah.data import DATA_PATH, ROOT, SEED, split_dataset
from bacamudah.pairs import BASE_MODEL, prepare_pairs, reference_overlap
from bacamudah.prompts import build_adapter_messages


def encode(pair, tokenizer, max_length):
    attempt = pair["pair_id"] % 3 + 1
    messages = build_adapter_messages(pair["source"], attempt=attempt)
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": pair["target"]}],
        tokenize=True, add_generation_prompt=False,
    )
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise RuntimeError("Template Qwen berbeda: prompt dan jawaban tidak dapat dipisah dengan aman.")
    if len(full) > max_length:
        return None
    return {"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]}


def loader(pairs, tokenizer, max_length, batch_size, shuffle):
    examples = [x for pair in pairs if (x := encode(pair, tokenizer, max_length)) is not None]
    if not examples:
        raise ValueError("Tidak ada pasangan yang memenuhi batas token.")
    def collate(rows):
        n = max(len(x["input_ids"]) for x in rows)
        ids, masks, labels = [], [], []
        for row in rows:
            pad = n - len(row["input_ids"])
            ids.append(row["input_ids"] + [tokenizer.pad_token_id] * pad)
            masks.append([1] * len(row["input_ids"]) + [0] * pad)
            labels.append(row["labels"] + [-100] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k,v in
                (("input_ids",ids),("attention_mask",masks),("labels",labels))}
    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=torch.Generator().manual_seed(SEED) if shuffle else None), len(examples)


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    loss, tokens = 0.0, 0
    for batch in batches:
        batch = {k:v.to(device) for k,v in batch.items()}
        n = int((batch["labels"][:,1:] != -100).sum())
        out = model(**batch, use_cache=False)
        loss += float(out.loss) * n
        tokens += n
    return loss / tokens


@torch.inference_mode()
def generate(model, tokenizer, source, device):
    messages = build_adapter_messages(source)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    budget = min(512, max(64, int(len(tokenizer.encode(source, add_special_tokens=False))*1.8)+32))
    output = model.generate(**batch, max_new_tokens=budget, do_sample=False, use_cache=True,
                            pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--output", type=Path, default=ROOT/"artifacts"/"qwen_simplifier")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.max_length < 128:
        p.error("Konfigurasi training tidak valid.")
    if not torch.cuda.is_available():
        raise RuntimeError("Gunakan GPU Colab untuk fine-tuning Qwen agar tidak membebani CPU laptop.")
    device = torch.device("cuda")
    random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output/"training_metrics.json").unlink(missing_ok=True)
    splits = split_dataset(args.data, SEED)
    pair_splits, dropped = zip(*(prepare_pairs(f) for f in splits))
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prepared = [loader(pairs,tokenizer,args.max_length,args.batch_size,i==0)
                for i,pairs in enumerate(pair_splits)]
    train, valid, test = [x[0] for x in prepared]
    used = [x[1] for x in prepared]
    print("Pasangan latih/validasi/uji:", used, "| pasangan dikeluarkan karena angka/singkatan:", dropped, flush=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32).to(device)
    model.config.use_cache = False
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                        task_type="CAUSAL_LM", target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    steps = len(train)*args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, min(steps-1,max(1,steps//10)), steps)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype==torch.float16)
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1,args.epochs+1):
        model.train()
        total,tokens = 0.0,0
        for step,batch in enumerate(train,1):
            batch = {k:v.to(device) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params,1.0)
            old_scale=scaler.get_scale()
            scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            n=int((batch["labels"][:,1:] != -100).sum())
            total+=float(loss.detach())*n; tokens+=n
            if step % 10 == 0 or step == len(train):
                print(f"Epoch {epoch}/{args.epochs} · batch {step}/{len(train)} · loss {float(loss.detach()):.4f}",flush=True)
        val=evaluate(model,valid,device)
        row={"epoch":epoch,"train_loss":total/tokens,"val_loss":val}
        history.append(row)
        pd.DataFrame(history).to_csv(output/"training_history.csv",index=False)
        print(row,flush=True)
        if val < best:
            best,best_epoch=val,epoch
            model.save_pretrained(output,safe_serialization=True)
    if best_epoch == 0:
        raise RuntimeError("Tidak ada checkpoint valid.")
    del model, params, optimizer, scheduler, scaler, loss
    gc.collect(); torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32).to(device)
    model = PeftModel.from_pretrained(base,output,is_trainable=False)
    model.eval()
    test_loss = evaluate(model,test,device)
    # Identical held-out inputs and prompt: compare base vs trained adapter.
    examples = random.Random(SEED).sample(pair_splits[2],min(12,len(pair_splits[2])))
    rows=[]
    for item in examples:
        with model.disable_adapter():
            before=generate(model,tokenizer,item["source"],device)
        after=generate(model,tokenizer,item["source"],device)
        rows.append({**item,"base_output":before,"adapter_output":after,
                     "base_overlap_f1":reference_overlap(before,item["target"]),
                     "adapter_overlap_f1":reference_overlap(after,item["target"]),
                     "base_numbers_preserved":numbers(before)==numbers(item["source"]),
                     "adapter_numbers_preserved":numbers(after)==numbers(item["source"])})
    pd.DataFrame(rows).to_csv(output/"test_generations.csv",index=False)
    # Independent challenge from the reported failure; never included in training.
    challenge = ("Penurunan presisi susunan kata wajar terjadi karena model proaktif "
                 "mengeksekusi teknik eksplisitasi atau penambahan frasa penjelas guna "
                 "mengeliminasi ambiguitas.")
    with model.disable_adapter():
        before=generate(model,tokenizer,challenge,device)
    after=generate(model,tokenizer,challenge,device)
    pd.DataFrame([{"source":challenge,"base_output":before,"adapter_output":after}]).to_csv(
        output/"challenge_generation.csv",index=False)
    print("Contoh independen:",challenge,"\nQwen dasar:",before,"\nQwen LoRA:",after,flush=True)

    metrics={"base_model":BASE_MODEL,"trainable_parameters":n_params,"best_epoch":best_epoch,
             "train_pairs":used[0],"validation_pairs":used[1],"test_pairs":used[2],
             "filtered_pairs":[int(x) for x in dropped], "test_loss":test_loss,"history":history,
             "comparison_examples":len(rows),
             "base_reference_overlap":sum(r["base_overlap_f1"] for r in rows)/len(rows),
             "adapter_reference_overlap":sum(r["adapter_overlap_f1"] for r in rows)/len(rows),
             "base_number_preservation":sum(r["base_numbers_preserved"] for r in rows)/len(rows),
             "adapter_number_preservation":sum(r["adapter_numbers_preserved"] for r in rows)/len(rows)}
    (output/"training_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
