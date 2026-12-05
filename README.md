# Shortcut Cues in Issue Report Classification

Research project for **Requirements Engineering and Architectural Design (0103613)**, Al Ain University, Fall 2026-27. **Track A1: automated issue report classification.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asaadawey/re-issue-classification/blob/main/notebooks/issue_classification.ipynb)

## Problem

Issue trackers receive reports that must be triaged as **bug**, **feature** or **question** before they flow into requirements and maintenance work. We compare three families of classifiers and test whether their accuracy comes from understanding the report or from _shortcut cues_: label words in titles (`[Bug]`, `Feature request:`) and project issue-template headers.

| RQ  | Question                                                                                  | Method                          |
| --- | ----------------------------------------------------------------------------------------- | ------------------------------- |
| RQ1 | How do TF-IDF+LR, fine-tuned DistilBERT and local LLMs compare in macro-F1, MCC and cost? | 3 seeds, McNemar + bootstrap CI |
| RQ2 | How much does each approach rely on label-revealing cues?                                 | cue-masking ablation            |
| RQ3 | How well does each approach transfer to an unseen project?                                | leave-one-repo-out              |

## Data

`data/issues_train.csv`, `data/issues_test.csv`: 1,500 + 1,500 GitHub issues from 5 repositories (facebook/react, tensorflow/tensorflow, microsoft/vscode, bitcoin/bitcoin, opencv/opencv), 100 per class per repository per split. Provided by the course (Track A1). Cleaning removes 1 duplicate per split and 27 training issues whose text or title also occurs in the test split (leakage control); the official test split is never used for tuning.

## Approaches

1. **TF-IDF + Logistic Regression** (uni+bigrams): `src/baseline.py`
2. **DistilBERT** fine-tuned, 3 epochs, best epoch chosen on validation loss: `src/finetune.py`
3. **Local LLMs via Ollama** (Qwen2.5-7B-Instruct, Llama-3.1-8B), zero-shot and 3-shot-per-class, JSON-constrained output, temperature 0: `src/llm_ollama.py`

## Reproduce

**Colab (everything except LLM generation):** click the badge, `Runtime → Run all` (T4 GPU, ~30 min).

**Local LLM runs (NVIDIA GPU ≥ 8 GB):**

```bash
pip install -r requirements.txt
# install Ollama from https://ollama.com, then:
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b
python src/llm_ollama.py        # resumable; writes results/preds_llm_*.csv
```

The notebook loads the cached LLM predictions from `results/` because Colab cannot reach a local GPU.

## Results

All numbers on the official test split (1,499 issues); mean ± sd over 3 seeds where applicable. Full tables: `results/summary.csv`, `results/stat_tests.csv`.

| Approach            | macro-F1          | MCC       | ms / item | macro-F1, cues masked  | macro-F1, unseen project (LORO) |
| ------------------- | ----------------- | --------- | --------- | ---------------------- | ------------------------------- |
| TF-IDF + LR         | 0.769 ± 0.002     | 0.656     | 0.1       | 0.743 (p = 0.003)      | 0.555                           |
| DistilBERT          | **0.779 ± 0.008** | **0.671** | 1.1       | 0.745 (p = 0.005)      | **0.643**                       |
| Qwen2.5-7B 0-shot   | 0.646             | 0.532     | 197       | 0.643 (p = 0.16, n.s.) | 0.641 (no training data)        |
| Qwen2.5-7B 3-shot   | 0.699 ± 0.015     | 0.585     | 193       | –                      | –                               |
| Llama-3.1-8B 0-shot | 0.558             | 0.467     | 222       | –                      | –                               |

**Key findings:** supervised models are best in-project (DistilBERT ≈ TF-IDF, p = 0.91) but rely partly on label words/templates and lose 14–21 points on unseen projects; the local LLM is insensitive to cues and, with no training data, matches DistilBERT on new projects.

## Repository layout

```
notebooks/   Colab notebook (runs top to bottom)
src/         config, data/cleaning/masking, baseline, fine-tuning, LLM, evaluation
data/        dataset CSVs
results/     predictions, summary tables, statistical tests, figures, error analysis
paper/       IEEE 4-page paper (LaTeX source + PDF)
```

## Licence

Code: MIT (see `LICENSE`). Data: see the licence of the original dataset distributed with the course.
