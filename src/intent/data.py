"""Load the Banking77 dataset (PolyAI, CC BY 4.0): 13,083 customer messages, 77 intents."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models" / "distilbert-banking77"
REPORTS_DIR = ROOT / "reports"
SEED = 42


def load_split(name: str) -> pd.DataFrame:
    """name is "train" or "test". Columns: text, category."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    df["text"] = df["text"].astype(str).str.strip()
    return df


def label_maps(categories) -> tuple[dict, dict]:
    """Stable label <-> id mapping (sorted, so it is the same on every run)."""
    labels = sorted(set(categories))
    label2id = {label: i for i, label in enumerate(labels)}
    return label2id, {i: label for label, i in label2id.items()}


def load_all(val_size: float = 0.1):
    """Train / validation / test.

    The official test set is kept untouched for the final score. Validation (10% of the
    official train set, stratified by intent) is used for early stopping and model choice.
    """
    train_full, test = load_split("train"), load_split("test")
    train, val = train_test_split(
        train_full, test_size=val_size, stratify=train_full["category"], random_state=SEED
    )
    label2id, id2label = label_maps(train_full["category"])
    return train.reset_index(drop=True), val.reset_index(drop=True), test, label2id, id2label


def pretty(label: str) -> str:
    """card_arrival -> Card arrival"""
    return label.replace("_", " ").capitalize()


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
