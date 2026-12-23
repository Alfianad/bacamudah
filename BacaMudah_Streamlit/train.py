"""Fine-tune IndoBERT untuk klasifikasi keterbacaan sekali, di luar Streamlit."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup

from bacamudah.data import BERT_NAME, DATA_PATH, MODEL_DIR, SEED, split_dataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--freeze-layers", type=int, default=8,
                        help="Bekukan N blok encoder awal dan embedding jika N>0; 0 melatih semua.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--cpu", action="store_true", help="Paksa CPU.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr or not 8 <= args.max_length <= 512:
        parser.error("Epoch, batch size, lr, atau panjang token tidak valid.")
    if not 0 <= args.freeze_layers <= 11:
        parser.error("freeze-layers harus 0–11 agar minimal satu blok encoder dilatih.")
    return args


def make_loader(frame, tokenizer, batch_size, max_length, shuffle=False, seed=SEED):
    # Dynamic padding: hanya sepanjang teks terpanjang dalam batch.
    rows = frame[["teks", "label"]].to_dict("records")

    def collate(batch):
        encoded = tokenizer(
            [item["teks"] for item in batch], padding=True, truncation=True,
            max_length=max_length, return_tensors="pt"
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        return encoded

    return DataLoader(
        rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        num_workers=0,
    )


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    all_true, all_pred = [], []
    loss_sum, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        size = batch["labels"].size(0)
        loss_sum += float(out.loss.item()) * size
        n += size
        all_true.extend(batch["labels"].cpu().tolist())
        all_pred.extend(out.logits.argmax(dim=-1).cpu().tolist())
    return {
        "loss": loss_sum / n,
        "accuracy": float(accuracy_score(all_true, all_pred)),
        "macro_f1": float(f1_score(all_true, all_pred, labels=[0, 1], average="macro", zero_division=0)),
        "confusion": confusion_matrix(all_true, all_pred, labels=[0, 1]).tolist(),
        "report": classification_report(
            all_true, all_pred, labels=[0, 1], target_names=["Mudah", "Sulit"],
            output_dict=True, zero_division=0
        ),
        "predictions": all_pred,
    }


def main():
    args = parse_args()
    start = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Metadata lama tidak boleh tampil untuk checkpoint yang sedang dilatih ulang.
    (output / "metrics.json").unlink(missing_ok=True)

    train, valid, test = split_dataset(args.data, args.seed)
    sizes = {"train": len(train), "validation": len(valid), "test": len(test)}
    print(f"Perangkat: {device} | Data: {sizes} | Epoch: {args.epochs}", flush=True)
    if device.type == "cpu":
        print("Peringatan: fine-tuning CPU berjalan lebih lambat. Colab GPU direkomendasikan.", flush=True)

    tokenizer = BertTokenizer.from_pretrained(BERT_NAME)
    model = BertForSequenceClassification.from_pretrained(
        BERT_NAME, num_labels=2, id2label={0: "Mudah", 1: "Sulit"},
        label2id={"Mudah": 0, "Sulit": 1},
    ).to(device)
    if args.freeze_layers:
        for p in model.bert.embeddings.parameters():
            p.requires_grad_(False)
        for layer in model.bert.encoder.layer[:args.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trained_params = sum(p.numel() for p in trainable)
    print(f"Parameter dilatih: {trained_params:,} / {total_params:,}", flush=True)

    train_loader = make_loader(train, tokenizer, args.batch_size, args.max_length, True, args.seed)
    valid_loader = make_loader(valid, tokenizer, args.batch_size, args.max_length)
    test_loader = make_loader(test, tokenizer, args.batch_size, args.max_length)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best_rank, best_epoch = [], (-1.0, float("-inf")), None
    print("Mulai fine-tuning...", flush=True)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        if args.freeze_layers:
            model.bert.embeddings.eval()
            for layer in model.bert.encoder.layer[:args.freeze_layers]:
                layer.eval()
        train_loss, train_n, train_correct = 0.0, 0, 0
        for i, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16 if amp else torch.bfloat16, enabled=amp):
                out = model(**batch)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            n = batch["labels"].size(0)
            train_loss += float(loss.item()) * n
            train_n += n
            train_correct += int((out.logits.argmax(dim=-1) == batch["labels"]).sum().item())
            if i % 5 == 0 or i == len(train_loader):
                print(f"Epoch {epoch}/{args.epochs} | batch {i}/{len(train_loader)} | loss {loss.item():.4f}", flush=True)
        validation = evaluate(model, valid_loader, device)
        row = {
            "epoch": epoch, "train_loss": train_loss / train_n,
            "train_accuracy": train_correct / train_n,
            "val_loss": validation["loss"], "val_accuracy": validation["accuracy"],
            "val_macro_f1": validation["macro_f1"],
            "seconds": round(time.perf_counter() - epoch_start, 2),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
        print(
            f"Epoch {epoch}: train loss={row['train_loss']:.4f} | "
            f"val loss={row['val_loss']:.4f} | val accuracy={row['val_accuracy']:.1%} | "
            f"val F1={row['val_macro_f1']:.4f}", flush=True
        )
        # Model terbaik dipilih hanya dengan data validasi.
        rank = (validation["macro_f1"], -validation["loss"])
        if rank > best_rank:
            best_rank, best_epoch = rank, epoch
            model.save_pretrained(output, safe_serialization=True)
            tokenizer.save_pretrained(output)
            print("Checkpoint terbaik disimpan.", flush=True)

    # Bebaskan model/optimizer sebelum memuat checkpoint terbaik.
    del model, optimizer, scheduler, scaler, trainable, out, loss
    if device.type == "cuda":
        torch.cuda.empty_cache()
    best_model = BertForSequenceClassification.from_pretrained(output, local_files_only=True).to(device)
    metrics = evaluate(best_model, test_loader, device)
    predictions = metrics.pop("predictions")
    test_result = test[["pair_id", "domain", "teks", "label"]].copy()
    test_result["prediksi"] = predictions
    test_result.to_csv(output / "test_predictions.csv", index=False)
    split_manifest = pd.concat([
        frame.assign(split=name) for frame, name in
        ((train, "train"), (valid, "validation"), (test, "test"))
    ])
    split_manifest[["pair_id", "domain", "label", "split"]].to_csv(output / "splits.csv", index=False)
    result = {
        "schema_version": 2, "model": BERT_NAME, "total": sum(sizes.values()),
        **sizes, "best_epoch": best_epoch, "epochs": args.epochs,
        "freeze_layers": args.freeze_layers, "trainable_parameters": trained_params,
        "total_parameters": total_params, "seed": args.seed, "learning_rate": args.lr,
        "batch_size": args.batch_size, "max_length": args.max_length,
        "device": str(device), "seconds": round(time.perf_counter() - start, 2),
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "history": history, **metrics,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TEST: accuracy={metrics['accuracy']:.1%}; macro F1={metrics['macro_f1']:.4f}", flush=True)
    print(f"Checkpoint dan evaluasi tersedia di: {output}", flush=True)


if __name__ == "__main__":
    main()
