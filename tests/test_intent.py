"""Tests. Model tests run only when the fine-tuned model exists (train it first)."""
import numpy as np
import pytest

from src.intent.baseline import build
from src.intent.data import MODEL_DIR, label_maps, load_all, pretty
from src.intent.metrics import coverage_at_confidence, score, top_confusions, worst_classes


def test_dataset_shape_and_splits_are_disjoint():
    train, val, test, label2id, id2label = load_all()
    assert len(label2id) == 77
    assert len(train) + len(val) == 10003 and len(test) == 3080
    assert set(train["text"]).isdisjoint(set(val["text"]))
    assert set(val["category"]) == set(label2id)  # stratified: every intent is in validation


def test_label_maps_are_stable_and_inverse():
    label2id, id2label = label_maps(["b", "a", "c", "a"])
    assert label2id == {"a": 0, "b": 1, "c": 2}
    assert all(id2label[i] == label for label, i in label2id.items())


def test_pretty():
    assert pretty("card_arrival") == "Card arrival"


def test_metrics_helpers():
    y_true = ["a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", "b", "a"]
    assert score(y_true, y_pred)["accuracy"] == 0.6
    assert worst_classes(y_true, y_pred, n=1)[0]["intent"] == "c"
    assert top_confusions(y_true, y_pred, n=1)[0]["count"] == 1
    rows = coverage_at_confidence(np.array([0.95, 0.6, 0.3]), np.array([True, True, False]), thresholds=(0.5,))
    assert rows[0] == {"threshold": 0.5, "automated_share": 0.6667, "accuracy_on_automated": 1.0}


def test_baseline_learns_something():
    train, _, test, _, _ = load_all()
    model = build().fit(train["text"], train["category"])
    assert score(test["category"], model.predict(test["text"]))["accuracy"] > 0.8


needs_model = pytest.mark.skipif(not MODEL_DIR.exists(), reason="fine-tune the model first")


@needs_model
def test_fine_tuned_model_on_clear_messages():
    from src.intent.predict import IntentClassifier
    clf = IntentClassifier()
    assert clf.predict("my new card still hasn't arrived")[0].intent == "card_arrival"
    assert clf.predict("I forgot my PIN, how do I change it?")[0].intent == "change_pin"
    top = clf.predict("why was my card payment declined?", top_k=3)
    assert len(top) == 3 and top[0].confidence >= top[1].confidence >= top[2].confidence


@needs_model
def test_routing_and_empty_input():
    from src.intent.predict import IntentClassifier
    clf = IntentClassifier(handoff_threshold=1.01)  # nothing can be this confident
    assert clf.route("my card hasn't arrived")["action"] == "handoff_to_human"
    with pytest.raises(ValueError):
        clf.predict("   ")
