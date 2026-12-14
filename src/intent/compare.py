"""Is DistilBERT really better than the baseline, or is the gap luck?

McNemar's test looks only at test messages where exactly one model is right.
If the models were equally good, those disagreements would split about 50/50.
Run: python -m src.intent.compare   (after baseline and train)
"""
import json

import numpy as np
import torch
from scipy.stats import binomtest

from .baseline import build
from .data import MODEL_DIR, REPORTS_DIR, load_all, save_json
from .predict import IntentClassifier


@torch.no_grad()
def distilbert_predictions(texts, batch_size: int = 128) -> list[str]:
    clf = IntentClassifier(MODEL_DIR)
    preds = []
    for i in range(0, len(texts), batch_size):
        batch = clf.tokenizer(texts[i:i + batch_size], truncation=True, max_length=64,
                              padding=True, return_tensors="pt")
        ids = clf.model(**batch).logits.argmax(dim=-1).tolist()
        preds.extend(clf.model.config.id2label[j] for j in ids)
    return preds


def main():
    train, _, test, _, _ = load_all()
    texts, truth = list(test["text"]), np.array(test["category"])
    base_ok = build().fit(train["text"], train["category"]).predict(texts) == truth
    bert_ok = np.array(distilbert_predictions(texts)) == truth

    only_bert = int((bert_ok & ~base_ok).sum())
    only_base = int((base_ok & ~bert_ok).sum())
    p_value = binomtest(only_bert, only_bert + only_base, 0.5).pvalue

    result = {
        "test_messages": len(truth),
        "baseline_accuracy": round(float(base_ok.mean()), 4),
        "distilbert_accuracy": round(float(bert_ok.mean()), 4),
        "both_right": int((bert_ok & base_ok).sum()),
        "both_wrong": int((~bert_ok & ~base_ok).sum()),
        "only_distilbert_right": only_bert,
        "only_baseline_right": only_base,
        "mcnemar_exact_p_value": round(float(p_value), 5),
    }
    save_json(result, REPORTS_DIR / "comparison.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
