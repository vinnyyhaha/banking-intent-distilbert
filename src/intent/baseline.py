"""Classic baseline: TF-IDF word and character n-grams + logistic regression.

A fine-tuned transformer is only worth its size and cost if it clearly beats this.
Run: python -m src.intent.baseline
"""
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import REPORTS_DIR, load_all, save_json
from .metrics import score, top_confusions, worst_classes


def build() -> Pipeline:
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        # Character n-grams cope with typos and word forms ("activate", "activated").
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    # alpha = 1/C: light regularisation, since there are many features and little noise.
    return Pipeline([("tfidf", features), ("clf", LogisticRegression(alpha=0.1, max_iter=3000))])


def main():
    train, val, test, _, _ = load_all()
    model = build().fit(train["text"], train["category"])
    val_scores = score(val["category"], model.predict(val["text"]))

    pred = model.predict(test["text"])
    # Latency: one message at a time, the same way DistilBERT is timed.
    sample = list(test["text"][:200])
    start = time.perf_counter()
    for text in sample:
        model.predict([text])
    ms_per_message = (time.perf_counter() - start) / len(sample) * 1000

    result = {
        "model": "TF-IDF (word 1-2 + char 2-5 grams) + logistic regression",
        "validation": val_scores,
        "test": score(test["category"], pred),
        "ms_per_message_cpu": round(ms_per_message, 3),
        "worst_classes": worst_classes(test["category"], pred),
        "top_confusions": top_confusions(test["category"], pred),
    }
    save_json(result, REPORTS_DIR / "baseline_results.json")
    print(f"validation {val_scores} | test {result['test']} | {ms_per_message:.2f} ms/message")


if __name__ == "__main__":
    main()
