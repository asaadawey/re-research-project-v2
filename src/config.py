"""Central settings for the A1 issue-report classification study."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATA_DIR / "issues_train.csv"
TEST_FILE = DATA_DIR / "issues_test.csv"      # official held-out test split, never used for tuning
LABELS = ["bug", "feature", "question"]
REPOS = ["bitcoin/bitcoin", "facebook/react", "microsoft/vscode",
         "opencv/opencv", "tensorflow/tensorflow"]

SEEDS = [42, 43, 44]          # >= 3 seeds required by the brief
VAL_SIZE = 0.15               # carved from the official train split

TRANSFORMER = "distilbert-base-uncased"
MAX_LEN = 256                 # tokens; median issue is ~150 words
LLM_MODELS = ["qwen2.5:7b-instruct", "llama3.1:8b"]   # `ollama pull <name>`
LLM_MAX_WORDS = 300           # body truncation for prompts (keeps latency/cost bounded)
