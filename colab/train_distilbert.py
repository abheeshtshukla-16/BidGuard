"""
BidGuard: fine-tune DistilBERT for document classification (run on Google Colab, GPU).

Uses the SAME data and split as src/classifier.py, so the results are directly comparable
with the TF-IDF models:
    train = templates 0-2, test = held-out template 3   (from data/synthetic/docs.csv)

Colab steps
-----------
1. Runtime -> Change runtime type -> T4 GPU
2. Upload this file and  bidguard/data/synthetic/docs.csv  (Files panel on the left)
3. In a cell:   !python train_distilbert.py
   (quick smoke test first:  !python train_distilbert.py --epochs 1 --no-curve)
4. Download  bidguard_distilbert.zip  and unzip it into  bidguard/models/
   so you get  bidguard/models/distilbert/config.json ...

Outputs (in the current folder)
-------------------------------
  distilbert/                       fine-tuned model + tokenizer
  distilbert_results.json           accuracy, macro-F1, per-class report, learning curve
  distilbert_confusion_matrix.png
  distilbert_learning_curve.csv
  bidguard_distilbert.zip           all of the above, ready to download
"""
import argparse
import json
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = ["GST", "PAN", "TURNOVER", "EXPERIENCE", "EMD", "MSME"]
L2I = {l: i for i, l in enumerate(LABELS)}


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def encode(tok, texts, labels, max_len):
    enc = tok(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    y = torch.tensor([L2I[l] for l in labels])
    return list(zip(enc["input_ids"], enc["attention_mask"], y))


def collate(batch):
    ids, mask, y = zip(*batch)
    return torch.stack(ids), torch.stack(mask), torch.stack(y)


@torch.no_grad()
def predict(model, data, device, bs=64):
    model.eval()
    preds = []
    for ids, mask, _ in DataLoader(data, batch_size=bs, collate_fn=collate):
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        preds += logits.argmax(-1).cpu().tolist()
    return [LABELS[p] for p in preds]


def train_model(args, tok, train_df, device, seed=42, verbose=True):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I).to(device)
    data = encode(tok, train_df.text, train_df.doc_type, args.max_len)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    # with very few examples, take more passes so the model actually sees enough updates
    epochs = args.epochs if len(train_df) > 100 else max(args.epochs, 10)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    model.train()
    for ep in range(epochs):
        losses = []
        for ids, mask, y in loader:
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(out.loss.item())
        if verbose:
            print(f"  epoch {ep + 1}/{epochs}  loss={np.mean(losses):.4f}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="docs.csv")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--no-curve", action="store_true", help="skip the learning-curve experiment")
    ap.add_argument("--curve-sizes", default="2,5,10,20,50")
    ap.add_argument("--max-train", type=int, default=None, help="debug: limit training docs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}" + ("" if device == "cuda" else "   (WARNING: no GPU - enable T4 in Colab)"))

    df = pd.read_csv(args.data)
    train, test = df[df.split == "train"], df[df.split == "test"]
    if args.max_train:
        train = train.sample(args.max_train, random_state=0)
    print(f"train docs: {len(train)}   test docs (held-out template): {len(test)}")
    tok = AutoTokenizer.from_pretrained(args.model)
    test_data = encode(tok, test.text, test.doc_type, args.max_len)

    # ---------------- 1. full training run ----------------
    t0 = time.time()
    model = train_model(args, tok, train, device)
    pred = predict(model, test_data, device)
    acc, f1 = accuracy_score(test.doc_type, pred), f1_score(test.doc_type, pred, average="macro")
    print(f"\nDistilBERT  accuracy={acc:.4f}  macro-F1={f1:.4f}   (train time {time.time() - t0:.0f}s)\n")
    print(classification_report(test.doc_type, pred, labels=LABELS, digits=3))

    model.save_pretrained("distilbert")
    tok.save_pretrained("distilbert")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(confusion_matrix(test.doc_type, pred, labels=LABELS),
                           display_labels=LABELS).plot(ax=ax, cmap="Purples", colorbar=False)
    ax.set_title("Document classification - DistilBERT\n(held-out template)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("distilbert_confusion_matrix.png", dpi=150)

    results = {"model": args.model, "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
               "epochs": args.epochs, "max_len": args.max_len, "lr": args.lr,
               "report": classification_report(test.doc_type, pred, labels=LABELS, output_dict=True),
               "errors": [{"true": t, "pred": p, "text": x[:200]}
                          for t, p, x in zip(test.doc_type, pred, test.text) if t != p][:15]}

    # ---------------- 2. learning curve (same sizes as the TF-IDF curve) ----------------
    if not args.no_curve:
        rows = []
        for n in [int(s) for s in args.curve_sizes.split(",")]:
            scores = []
            for seed in range(3):
                sub = train.groupby("doc_type", group_keys=False).apply(
                    lambda g: g.sample(min(n, len(g)), random_state=seed))
                m = train_model(args, tok, sub, device, seed=seed, verbose=False)
                scores.append(f1_score(test.doc_type, predict(m, test_data, device), average="macro"))
                del m
                torch.cuda.empty_cache()
            rows.append({"per_class": n, "model": "DistilBERT", "macro_f1": float(np.mean(scores))})
            print(f"learning curve: {n:>3} docs/class -> macro-F1 {np.mean(scores):.3f}")
        rows.append({"per_class": int(train.doc_type.value_counts().min()), "model": "DistilBERT", "macro_f1": f1})
        pd.DataFrame(rows).to_csv("distilbert_learning_curve.csv", index=False)
        results["learning_curve"] = rows

    with open("distilbert_results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # ---------------- 3. package for download ----------------
    pkg = "bidguard_distilbert"
    shutil.rmtree(pkg, ignore_errors=True)
    shutil.copytree("distilbert", f"{pkg}/distilbert")
    for f in ["distilbert_results.json", "distilbert_confusion_matrix.png", "distilbert_learning_curve.csv"]:
        try:
            shutil.copy(f, pkg)
        except FileNotFoundError:
            pass
    shutil.make_archive(pkg, "zip", pkg)
    print(f"\nDone. Download {pkg}.zip and unzip its contents into bidguard/models/")
    try:  # auto-download when running inside Colab
        from google.colab import files
        files.download(f"{pkg}.zip")
    except Exception:
        pass


if __name__ == "__main__":
    main()
