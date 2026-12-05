"""Approach 1: TF-IDF + Logistic Regression (classical baseline)."""
import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from config import SEEDS, RESULTS_DIR
from data import load, train_val_split, loro_splits


def make_model(seed):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=3000, random_state=seed))


def _fit_predict(train, test, seed):
    m = make_model(seed)
    t0 = time.time(); m.fit(train.text, train.label); tr_s = time.time() - t0
    t0 = time.time(); pred = m.predict(test.text); inf_s = time.time() - t0
    return m, pred, tr_s, inf_s


def run(masked=False):
    train, test, _ = load(masked)
    rows = []
    for seed in SEEDS:
        tr, _va = train_val_split(train, seed)       # same training subset as the transformer
        _, pred, tr_s, inf_s = _fit_predict(tr, test, seed)
        rows.append(pd.DataFrame({"seed": seed, "id": test.index, "repo": test.repo, "text": test.text,
                                  "gold": test.label, "pred": pred, "train_s": tr_s, "infer_s": inf_s}))
    out = pd.concat(rows)
    out.to_csv(RESULTS_DIR / f"preds_tfidf_lr{'_masked' if masked else ''}.csv", index=False)
    return out


def run_loro(masked=False, seed=42):
    train, test, _ = load(masked)
    rows = []
    for repo, tr, te in loro_splits(train, test):
        _, pred, tr_s, inf_s = _fit_predict(tr, te, seed)
        rows.append(pd.DataFrame({"heldout_repo": repo, "gold": te.label, "pred": pred}))
    out = pd.concat(rows)
    out.to_csv(RESULTS_DIR / f"loro_tfidf_lr{'_masked' if masked else ''}.csv", index=False)
    return out


def top_features(n=15, seed=42):
    """Most indicative n-grams per class (used to show shortcut cues in the paper)."""
    train, _, _ = load(False)
    m = make_model(seed).fit(train.text, train.label)
    vec, lr = m.named_steps["tfidfvectorizer"], m.named_steps["logisticregression"]
    names = vec.get_feature_names_out()
    return {c: [names[i] for i in lr.coef_[k].argsort()[::-1][:n]] for k, c in enumerate(lr.classes_)}


if __name__ == "__main__":
    for mk in (False, True):
        run(mk); run_loro(mk)
    print(top_features())
