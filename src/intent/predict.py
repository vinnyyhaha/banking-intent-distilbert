"""Use the fine-tuned model: top intents with confidence, and hand-off to a human when unsure."""
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import MODEL_DIR, pretty

# Below this confidence, route the message to a human agent. On the test set, 0.9 automates
# 85% of messages at 97.7% accuracy (see reports/distilbert_results.json). It also catches
# some off-topic messages, which the model was never trained to reject.
DEFAULT_HANDOFF = 0.9


@dataclass
class Prediction:
    intent: str
    label: str
    confidence: float


class IntentClassifier:
    def __init__(self, model_dir: str | Path = MODEL_DIR, handoff_threshold: float = DEFAULT_HANDOFF):
        if not Path(model_dir).exists():
            raise FileNotFoundError(f"No model at {model_dir}. Train one first: python -m src.intent.train")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).eval()
        self.handoff_threshold = handoff_threshold

    @torch.no_grad()
    def predict(self, text: str, top_k: int = 3) -> list[Prediction]:
        text = text.strip()
        if not text:
            raise ValueError("empty message")
        inputs = self.tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
        probs = torch.softmax(self.model(**inputs).logits[0], dim=-1)
        values, ids = probs.topk(top_k)
        labels = self.model.config.id2label
        return [Prediction(labels[int(i)], pretty(labels[int(i)]), round(float(v), 4)) for v, i in zip(values, ids)]

    def route(self, text: str) -> dict:
        """What a support bot would do: answer automatically, or hand off to a person."""
        top = self.predict(text, top_k=3)
        return {
            "intent": top[0].intent,
            "confidence": top[0].confidence,
            "action": "automate" if top[0].confidence >= self.handoff_threshold else "handoff_to_human",
            "alternatives": [p.intent for p in top[1:]],
        }
