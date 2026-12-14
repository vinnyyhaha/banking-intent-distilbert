"""Plot validation macro-F1 per epoch against the baseline. Run: python -m src.intent.plot_history"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import REPORTS_DIR


def main():
    bert = json.loads((REPORTS_DIR / "distilbert_results.json").read_text())
    base = json.loads((REPORTS_DIR / "baseline_results.json").read_text())
    evals = [h for h in bert["history"] if "eval_macro_f1" in h]
    epochs = [h["epoch"] for h in evals]
    f1 = [h["eval_macro_f1"] for h in evals]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, f1, marker="o", color="#4C72B0", label="DistilBERT (validation)")
    ax.axhline(base["validation"]["macro_f1"], color="#999999", linestyle="--", label="TF-IDF baseline (validation)")
    best = max(range(len(f1)), key=f1.__getitem__)
    ax.annotate(f"best: epoch {epochs[best]:.0f}", (epochs[best], f1[best]),
                textcoords="offset points", xytext=(-10, -22), ha="center")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.65, 0.95)
    ax.set_title("Validation macro-F1 during fine-tuning")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curve.png", dpi=150)


if __name__ == "__main__":
    main()
