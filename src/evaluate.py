"""Metrics, statistics, figures and error sampling."""
import glob
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (precision_recall_fscore_support, matthews_corrcoef,
                             classification_report, confusion_matrix)
from config import RESULTS_DIR, LABELS


def load_preds():
    return {p.split("preds_")[1][:-4]: pd.read_csv(p) for p in sorted(glob.glob(str(RESULTS_DIR / "preds_*.csv")))}


def _scores(g):
    p, r, f, _ = precision_recall_fscore_support(g.gold, g.pred, labels=LABELS, average="macro", zero_division=0)
    return p, r, f, matthews_corrcoef(g.gold, g.pred)


def summary_table(runs):
    rows = []
    for name, df in runs.items():
        a = np.array([_scores(g) for _, g in df.groupby("seed")])
        row = {"approach": name, "n_seeds": len(a)}
        for i, m in enumerate(["P", "R", "macroF1", "MCC"]):
            row[m] = f"{a[:, i].mean():.3f} ± {a[:, i].std():.3f}"
            row[f"_{m}"] = a[:, i].mean()
        row["invalid_%"] = round(100 * (df.pred == "invalid").mean(), 2)
        # LLM files store per-item latency (have a "tokens" column); others store per-run totals
        agg = "sum" if "tokens" in df else "first"
        per_seed = df.groupby("seed").agg(train_s=("train_s", "first"), infer_s=("infer_s", agg))
        row["train_s"] = round(per_seed.train_s.mean(), 1)
        row["infer_s"] = round(per_seed.infer_s.mean(), 1)
        row["ms_per_item"] = round(1000 * row["infer_s"] / df.groupby("seed").size().mean(), 2)
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("_macroF1", ascending=False)
    t.drop(columns=[c for c in t if c.startswith("_")]).to_csv(RESULTS_DIR / "summary.csv", index=False)
    return t.drop(columns=[c for c in t if c.startswith("_")])


def per_class(df, seed=None):
    g = df if seed is None else df[df.seed == seed]
    return classification_report(g.gold, g.pred, labels=LABELS, zero_division=0, digits=3)


def per_class_table(runs):
    rows = []
    for name, df in runs.items():
        for _, g in df.groupby("seed"):
            p, r, f, _ = precision_recall_fscore_support(g.gold, g.pred, labels=LABELS, zero_division=0)
            for k, lab in enumerate(LABELS):
                rows.append({"approach": name, "class": lab, "P": p[k], "R": r[k], "F1": f[k]})
    return pd.DataFrame(rows).groupby(["approach", "class"]).mean().round(3).unstack("class")


def confusion(df, seed=42):
    g = df[df.seed == seed] if seed in set(df.seed) else df
    return pd.DataFrame(confusion_matrix(g.gold, g.pred, labels=LABELS), index=LABELS, columns=LABELS)


def _paired(a, b, seed):
    sa = seed if seed in set(a.seed) else a.seed.iloc[0]
    sb = seed if seed in set(b.seed) else b.seed.iloc[0]
    return a[a.seed == sa][["id", "gold", "pred"]].merge(b[b.seed == sb][["id", "pred"]], on="id", suffixes=("_a", "_b"))


def mcnemar(a, b, seed=42):
    """Exact McNemar test on the same test items (binomial test on discordant pairs)."""
    m = _paired(a, b, seed)
    ca, cb = m.pred_a == m.gold, m.pred_b == m.gold
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": p}


def bootstrap_diff(a, b, seed=42, n=2000):
    """95% bootstrap CI for macro-F1(a) - macro-F1(b)."""
    m = _paired(a, b, seed)
    rng = np.random.default_rng(0)
    f1 = lambda g, p: precision_recall_fscore_support(g, p, labels=LABELS, average="macro", zero_division=0)[2]
    d = [f1(s.gold, s.pred_a) - f1(s.gold, s.pred_b)
         for s in (m.iloc[rng.integers(0, len(m), len(m))] for _ in range(n))]
    lo, mid, hi = np.percentile(d, [2.5, 50, 97.5])
    return {"diff": round(mid, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def loro_table():
    rows = []
    for p in sorted(glob.glob(str(RESULTS_DIR / "loro_*.csv"))):
        df = pd.read_csv(p)
        for repo, g in df.groupby("heldout_repo"):
            rows.append({"approach": p.split("loro_")[1][:-4], "heldout_repo": repo, "macroF1": _scores(g)[2]})
    return pd.DataFrame(rows).pivot(index="heldout_repo", columns="approach", values="macroF1").round(3)


def error_sample(df, n=30, seed=42):
    """Misclassified items to label by hand (the brief requires >= 20)."""
    g = df[df.seed == seed] if seed in set(df.seed) else df
    e = g[g.gold != g.pred]
    return e.sample(min(n, len(e)), random_state=0)[["id", "repo", "gold", "pred", "text"]].assign(error_category="")


if __name__ == "__main__":
    print(summary_table(load_preds()).to_string(index=False))
