"""Approach 2: fine-tuned transformer (DistilBERT). Runs on a Colab T4 in ~2 min per run."""
import math
import time
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments, set_seed)
from config import SEEDS, RESULTS_DIR, TRANSFORMER, MAX_LEN, LABELS
from data import load, train_val_split, loro_splits

L2I = {l: i for i, l in enumerate(LABELS)}


def _ds(df, tok):
    d = Dataset.from_pandas(df.assign(labels=df.label.map(L2I))[["text", "labels"]])
    return d.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN), batched=True)


def _train_eval(tr, va, te, seed, epochs=3, lr=3e-5):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(TRANSFORMER)
    model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER, num_labels=len(LABELS))
    total_steps = math.ceil(len(tr) / 16) * epochs
    args = TrainingArguments(
        output_dir=f"/tmp/ft_{seed}", num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=16, per_device_eval_batch_size=64, weight_decay=0.01,
        warmup_steps=int(0.1 * total_steps),          # 10% warm-up (works in transformers v4 and v5)
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss",   # model selection on VAL only
        save_total_limit=1, seed=seed, fp16=torch.cuda.is_available(), report_to="none", logging_steps=50)
    trainer = Trainer(model=model, args=args, train_dataset=_ds(tr, tok),
                      eval_dataset=_ds(va, tok), processing_class=tok)
    t0 = time.time(); trainer.train(); tr_s = time.time() - t0
    t0 = time.time(); logits = trainer.predict(_ds(te, tok)).predictions; inf_s = time.time() - t0
    return [LABELS[i] for i in logits.argmax(-1)], tr_s, inf_s


def run(masked=False):
    train, test, _ = load(masked)
    rows = []
    for seed in SEEDS:
        tr, va = train_val_split(train, seed)
        pred, tr_s, inf_s = _train_eval(tr, va, test, seed)
        rows.append(pd.DataFrame({"seed": seed, "id": test.index, "repo": test.repo, "text": test.text,
                                  "gold": test.label, "pred": pred, "train_s": tr_s, "infer_s": inf_s}))
    out = pd.concat(rows)
    out.to_csv(RESULTS_DIR / f"preds_distilbert{'_masked' if masked else ''}.csv", index=False)
    return out


def run_loro(masked=False, seed=42):
    train, test, _ = load(masked)
    rows = []
    for repo, tr_all, te in loro_splits(train, test):
        tr, va = train_val_split(tr_all, seed)
        pred, _, _ = _train_eval(tr, va, te, seed)
        rows.append(pd.DataFrame({"heldout_repo": repo, "gold": te.label, "pred": pred}))
    out = pd.concat(rows)
    out.to_csv(RESULTS_DIR / f"loro_distilbert{'_masked' if masked else ''}.csv", index=False)
    return out


if __name__ == "__main__":
    run(False); run(True); run_loro(False)
