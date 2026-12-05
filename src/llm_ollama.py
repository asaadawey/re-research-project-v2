"""Approach 3: local LLM classification with Ollama (zero-shot and few-shot).

Run LOCALLY on your GPU:  `ollama serve`  then  `python src/llm_ollama.py`
Predictions are written incrementally to results/ (safe to stop and resume) and the
Colab notebook loads these cached files, because Colab cannot reach your local GPU.
"""
import json
import time
import pandas as pd
from config import SEEDS, RESULTS_DIR, LLM_MODELS, LLM_MAX_WORDS, LABELS
from data import load, train_val_split

DEFINITIONS = {
    "bug": "reports that existing functionality is broken, crashes, or behaves differently than expected",
    "feature": "asks for new functionality, an enhancement, or a change to existing behaviour",
    "question": "asks for help, clarification, or how to use something; does not report a defect or request a change",
}
SYSTEM = "You are an expert software maintainer who triages GitHub issue reports."


def _short(text, n=LLM_MAX_WORDS):
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def build_prompt(text, shots=None, use_defs=True):
    p = ["Classify the GitHub issue below into exactly one label: bug, feature, or question."]
    if use_defs:
        p.append("Definitions:")
        p += [f"- {k}: {v}" for k, v in DEFINITIONS.items()]
    if shots is not None:
        p.append("\nLabelled examples:")
        for r in shots.itertuples():
            p.append(f"Issue: {_short(r.text, 80)}\nAnswer: {{\"label\": \"{r.label}\"}}")
    p.append(f"\nIssue: {_short(text)}")
    p.append('Respond with JSON only: {"label": "bug" | "feature" | "question"}')
    return "\n".join(p)


def ask(model, prompt):
    import ollama          # imported lazily: only needed for local runs, not in Colab
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    opts = {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 20}  # a label needs < 10 tokens
    try:
        r = ollama.chat(model=model, format="json", options=opts, messages=msgs)
    except ollama.ResponseError:
        try:   # rare degenerate output in JSON mode: retry once without the JSON constraint
            r = ollama.chat(model=model, options=opts, messages=msgs)
            txt = r["message"]["content"].lower()
            lab = next((l for l in LABELS if l in txt), "invalid")
            return lab, r.get("prompt_eval_count", 0) + r.get("eval_count", 0)
        except ollama.ResponseError:
            return "invalid", 0                        # counted as an error and reported
    try:
        lab = str(json.loads(r["message"]["content"]).get("label", "")).strip().lower()
    except json.JSONDecodeError:
        lab = ""
    toks = r.get("prompt_eval_count", 0) + r.get("eval_count", 0)
    return (lab if lab in LABELS else "invalid"), toks   # invalid outputs count as errors


def run(model, k_shot=0, use_defs=True, masked=False, seeds=None):
    """Zero-shot at temperature 0 is deterministic, so it runs once (seed 42).
    Few-shot repeats with 3 seeds because the sampled examples change."""
    seeds = seeds or (SEEDS if k_shot else [42])
    train, test, _ = load(masked)
    tag = f"llm_{model.split(':')[0].replace('.', '')}_{k_shot}shot{'' if use_defs else '_nodefs'}{'_masked' if masked else ''}"
    path = RESULTS_DIR / f"preds_{tag}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["seed", "id"])
    for seed in seeds:
        tr, _ = train_val_split(train, seed)
        shots = (tr.groupby("label").sample(k_shot, random_state=seed).sample(frac=1, random_state=seed)
                 if k_shot else None)                     # examples from TRAIN only -> no leakage; shuffled order
        seen = set(done[done.seed == seed].id)
        buf = []
        for i, row in test.iterrows():
            if i in seen:
                continue
            t0 = time.time()
            pred, toks = ask(model, build_prompt(row.text, shots, use_defs))
            buf.append({"seed": seed, "id": i, "repo": row.repo, "text": row.text, "gold": row.label,
                        "pred": pred, "train_s": 0.0, "infer_s": time.time() - t0, "tokens": toks})
            if len(buf) == 50:                            # checkpoint every 50 items
                done = pd.concat([done, pd.DataFrame(buf)]); done.to_csv(path, index=False); buf = []
                print(f"{tag} seed={seed}: {len(done[done.seed == seed])}/{len(test)}")
        done = pd.concat([done, pd.DataFrame(buf)]); done.to_csv(path, index=False)
    return done


if __name__ == "__main__":
    main = LLM_MODELS[0]
    run(main, k_shot=0)                           # RQ1 zero-shot
    run(main, k_shot=3)                           # RQ1 few-shot (3 per class x 3 seeds)
    run(main, k_shot=0, use_defs=False)           # ablation: no label definitions
    run(main, k_shot=0, masked=True)              # RQ2: cue masking
    run(LLM_MODELS[1], k_shot=0)                  # second model for comparison
