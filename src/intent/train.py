"""Fine-tune DistilBERT on Banking77 with the Hugging Face Trainer.

Run: python -m src.intent.train            (about 5-10 minutes on an Apple-silicon GPU)
"""
import math
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    EarlyStoppingCallback, Trainer, TrainingArguments, set_seed,
)

from .data import MODEL_DIR, REPORTS_DIR, ROOT, SEED, load_all, save_json
from .metrics import coverage_at_confidence, score, top_confusions, worst_classes

BASE_MODEL = "distilbert-base-uncased"  # 66M parameters: 40% smaller and ~60% faster than BERT-base
MAX_LENGTH = 64  # the longest Banking77 message is well under 64 tokens


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        # Padding is left to the collator, so each batch is only as long as its longest message.
        self.encodings = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "macro_f1": f1_score(labels, preds, average="macro")}


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    set_seed(SEED)
    train, val, test, label2id, id2label = load_all()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )
    to_ids = lambda df: [label2id[c] for c in df["category"]]  # noqa: E731
    train_ds = TextDataset(train["text"], to_ids(train), tokenizer)
    val_ds = TextDataset(val["text"], to_ids(val), tokenizer)
    test_ds = TextDataset(test["text"], to_ids(test), tokenizer)
    print(f"device: {device()} | train {len(train_ds)}, validation {len(val_ds)}, test {len(test_ds)}")

    epochs, batch_size = 6, 32
    total_steps = math.ceil(len(train_ds) / batch_size) * epochs
    args = TrainingArguments(
        output_dir=str(ROOT / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=5e-5,
        # Warm up over the first 10% of steps, so the randomly initialised classifier head
        # doesn't push large updates into the pretrained weights at the start.
        warmup_steps=int(0.1 * total_steps),
        weight_decay=0.01,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=128,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,   # keep the epoch with the best validation macro-F1
        metric_for_best_model="macro_f1",
        logging_strategy="epoch",
        report_to="none",
        seed=SEED,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    start = time.time()
    trainer.train()
    train_minutes = (time.time() - start) / 60

    history = [
        {k: round(v, 4) if isinstance(v, float) else v for k, v in log.items()}
        for log in trainer.state.log_history if "eval_macro_f1" in log or "loss" in log
    ]

    # Final, one-time evaluation on the untouched official test set.
    output = trainer.predict(test_ds)
    probs = torch.softmax(torch.tensor(output.predictions), dim=-1).numpy()
    pred_ids = probs.argmax(axis=1)
    y_true = list(test["category"])
    y_pred = [id2label[i] for i in pred_ids]
    confidence = probs.max(axis=1)
    correct = np.array(y_true) == np.array(y_pred)

    # Latency: one message at a time, as a chatbot would call it.
    model = trainer.model.eval()
    sample = list(test["text"][:200])
    with torch.no_grad():
        start = time.perf_counter()
        for text in sample:
            model(**tokenizer(text, return_tensors="pt").to(model.device))
        ms_per_message = (time.perf_counter() - start) / len(sample) * 1000

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    result = {
        "model": f"{BASE_MODEL} fine-tuned",
        "device": device(),
        "train_minutes": round(train_minutes, 1),
        "best_epoch_val_macro_f1": round(trainer.state.best_metric, 4),
        "test": score(y_true, y_pred),
        f"ms_per_message_{device()}": round(ms_per_message, 2),
        "confidence_handoff": coverage_at_confidence(confidence, correct),
        "worst_classes": worst_classes(y_true, y_pred),
        "top_confusions": top_confusions(y_true, y_pred),
        "history": history,
    }
    save_json(result, REPORTS_DIR / "distilbert_results.json")
    print(f"\ntest {result['test']} | {ms_per_message:.1f} ms/message | trained in {train_minutes:.1f} min")
    print("confidence hand-off:", result["confidence_handoff"])


if __name__ == "__main__":
    main()
