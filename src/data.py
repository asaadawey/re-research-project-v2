"""Loading, cleaning, leakage control, cue masking and splits."""
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from config import TRAIN_FILE, TEST_FILE, VAL_SIZE, REPOS

URL_RE = re.compile(r"https?://\S+")
CODE_RE = re.compile(r"```.*?```", re.S)
WS_RE = re.compile(r"\s+")

# ---- Cue masking (RQ2) -----------------------------------------------------
# 1) label words that can name the class directly
LABEL_WORDS = re.compile(
    r"\b(bugs?|feature[s]?|questions?|request(ed|s)?|proposals?|enhancements?|"
    r"issue[ _-]?type|type:\s*\w+)\b", re.I)
# 2) bracketed title tags such as "[DevTools Bug]" or "[Feature]"
TITLE_TAG = re.compile(r"^\s*\[[^\]]{1,40}\]\s*")
# 3) issue-template markdown headers ("### Current behavior", "### Issue type", ...)
TEMPLATE_HDR = re.compile(r"^\s*#{1,6}\s.*$", re.M)
# 4) checklist lines ("- [x] I searched ...", PR readiness checklist)
CHECKLIST = re.compile(r"^\s*[-*]\s*\[[ xX]\].*$", re.M)


def mask_cues(title: str, body: str) -> tuple[str, str]:
    title = TITLE_TAG.sub("", title)
    title = LABEL_WORDS.sub(" ", title)
    body = TEMPLATE_HDR.sub(" ", body)
    body = CHECKLIST.sub(" ", body)
    body = LABEL_WORDS.sub(" ", body)
    return title, body


def _clean(s: str) -> str:
    s = CODE_RE.sub(" <code> ", str(s))
    s = URL_RE.sub(" <url> ", s)
    return WS_RE.sub(" ", s).strip()


def _prepare(df: pd.DataFrame, masked: bool) -> pd.DataFrame:
    df = df.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    if masked:
        tb = [mask_cues(t, b) for t, b in zip(df.title, df.body)]
        df["title"], df["body"] = [t for t, _ in tb], [b for _, b in tb]
    df["title"] = df["title"].map(_clean)
    df["body"] = df["body"].map(_clean)
    df["text"] = df["title"] + " . " + df["body"]
    df["label"] = df["label"].str.strip().str.lower()
    return df[["repo", "title", "body", "text", "label"]]


def load(masked: bool = False):
    """Returns (train, test, cleaning_log). Leakage control is done on the
    UNMASKED text so that masked/unmasked experiments use identical items."""
    tr_raw, te_raw = pd.read_csv(TRAIN_FILE), pd.read_csv(TEST_FILE)
    log = {"train_raw": len(tr_raw), "test_raw": len(te_raw)}
    key = lambda d: (d.title.fillna("") + " " + d.body.fillna("")).str.lower().str.replace(r"\s+", " ", regex=True)
    tr_raw, te_raw = tr_raw.assign(_k=key(tr_raw)), te_raw.assign(_k=key(te_raw))

    tr_raw = tr_raw.drop_duplicates("_k")
    log["train_after_dedup"] = len(tr_raw)
    te_raw = te_raw.drop_duplicates("_k")
    log["test_after_dedup"] = len(te_raw)
    # remove from TRAIN anything that also appears in TEST (same text or same title)
    leak = tr_raw._k.isin(te_raw._k) | tr_raw.title.isin(set(te_raw.title))
    tr_raw = tr_raw[~leak]
    log["train_after_leakage_removal"] = len(tr_raw)

    train = _prepare(tr_raw, masked).reset_index(drop=True)
    test = _prepare(te_raw, masked).reset_index(drop=True)
    return train, test, log


def train_val_split(train: pd.DataFrame, seed: int):
    """Stratified on label x repo so every project/class is represented."""
    strat = train.label + "|" + train.repo
    tr, va = train_test_split(train, test_size=VAL_SIZE, stratify=strat, random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def loro_splits(train: pd.DataFrame, test: pd.DataFrame):
    """Leave-one-repo-out (RQ3): train on 4 projects, test on the unseen 5th."""
    for repo in REPOS:
        yield repo, train[train.repo != repo].reset_index(drop=True), test[test.repo == repo].reset_index(drop=True)
