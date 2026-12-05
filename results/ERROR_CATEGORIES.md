# Manual error analysis guide

1. Open `error_sample.csv` (30 misclassified test issues from the best model).
2. Read each issue and fill `error_category` with ONE of the codes below (add new codes if needed).
3. Save as `error_analysis_labeled.csv` and re-run the error-analysis cell.

| Code | Meaning |
|---|---|
| `bug_vs_question` | user reports odd behaviour but is really asking how to use it (or vice versa) |
| `feature_as_bug` | missing behaviour described as a defect ("X doesn't support Y") |
| `pr_template` | body is a pull-request/checklist template with little content |
| `code_or_log_only` | body is mostly code/stack trace, title is vague |
| `doc_issue` | documentation problem: annotators disagree on bug vs feature |
| `label_noise` | gold label looks wrong after reading the issue |
| `cue_misleading` | title contains a label word that contradicts the gold label |
| `too_short` | almost no information |
