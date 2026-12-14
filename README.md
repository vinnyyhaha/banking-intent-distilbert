# Banking Intent Classifier: fine-tuned DistilBERT vs a TF-IDF baseline

Reads a bank customer's message ("my card still hasn't arrived") and sorts it into one of **77 intents**, the first step of any support chatbot. A fine-tuned DistilBERT is compared against a strong classic baseline, with a significance test, error analysis and a confidence rule that hands unsure messages to a human.

**Stack:** Python · PyTorch · Hugging Face Transformers · scikit-learn · SciPy · Gradio · pytest. Trained on an Apple-silicon GPU (MPS).

**Data:** [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (PolyAI, CC BY 4.0): 10,003 training and 3,080 test messages, 77 fine-grained intents. Many intents are close neighbours ("top-up failed" vs "top-up reverted"), which is what makes it hard.

## Results (official test set, 3,080 messages, scored once)

| Model | Accuracy | Macro-F1 | Latency (one message) | Size |
|---|---|---|---|---|
| TF-IDF (words + character n-grams) + logistic regression | 90.9% | 0.909 | 0.4 ms (CPU) | 23 MB |
| **DistilBERT, fine-tuned** | **92.3%** | **0.923** | 10 ms (Apple GPU) | 256 MB |

**Is the gap real?** McNemar's test looks at the messages where only one model was right. DistilBERT was right on 130 that the baseline missed, and the baseline on 86 that DistilBERT missed. The exact p-value is **0.003**, so the 1.4-point gain is very unlikely to be luck. (`python -m src.intent.compare`, results in `reports/comparison.json`.)

**But note:** on the 1,001-message validation set the two models were tied (macro-F1 0.922 vs 0.921, see `reports/training_curve.png`). Small evaluation sets hide real differences, which is why the final comparison uses the larger test set and a significance test.

**Is it worth it?** DistilBERT is about 1.4 points more accurate but 25× slower and 11× bigger. For a chatbot answering one message at a time, 10 ms is fine. For classifying millions of archived messages on CPUs, the baseline may be the better engineering choice.

## Training

- `distilbert-base-uncased` (66M parameters) plus a new 77-way classification layer.
- Learning rate 5e-5 with linear decay and warm-up over the first 10% of steps, weight decay 0.01, batch size 32, up to 6 epochs, max 64 tokens, and dynamic padding.
- 10% of the training set (stratified) held out for validation. Early stopping keeps the epoch with the best validation macro-F1, which was **epoch 5**. Training took **7 minutes** on an Apple M5 GPU.

| Epoch | 1 | 2 | 3 | 4 | **5** | 6 |
|---|---|---|---|---|---|---|
| Validation macro-F1 | 0.687 | 0.883 | 0.915 | 0.908 | **0.922** | 0.914 |

## Hand-off to a human

The model returns a confidence for every answer. A support bot should answer automatically only when the model is sure, and pass everything else to a person:

| Confidence threshold | Messages automated | Accuracy on automated messages |
|---|---|---|
| 0.5 | 96.9% | 94.0% |
| 0.7 | 92.9% | 95.6% |
| **0.9 (default)** | **85.4%** | **97.7%** |

**Limitation found in testing:** the model was trained only on banking intents, so it has no "none of these" option. *"What's the weather like tomorrow?"* was classified as `card_delivery_estimate` with 78% confidence. The 0.9 threshold sends that message to a human, but confidence alone is not a reliable out-of-scope detector. A production system would add an out-of-scope class trained on non-banking messages (for example from the CLINC150 dataset).

## Error analysis

The most frequent mistakes are between intents that are genuinely close:

| True intent | Predicted as | Count |
|---|---|---|
| why_verify_identity | verify_my_identity | 8 |
| card_arrival | card_delivery_estimate | 4 |
| card_delivery_estimate | card_arrival | 4 |
| declined_transfer | declined_card_payment | 4 |
| balance_not_updated_after_bank_transfer | transfer_timing | 4 |

Lowest-F1 intents: `pending_transfer` (0.80), `topping_up_by_card` (0.81), `balance_not_updated_after_bank_transfer` (0.83). Several of these pairs could reasonably be merged for a real bot, or answered together.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.intent.baseline        # TF-IDF baseline (seconds)
python -m src.intent.train           # fine-tune DistilBERT (~7 min on Apple GPU, longer on CPU)
python -m src.intent.compare         # McNemar significance test
python -m src.intent.plot_history    # training curve chart
pytest                               # 7 tests (2 need the trained model)
python app/app.py                    # Gradio demo at http://localhost:7860
```

The trained model (256 MB) is not stored in git because it exceeds GitHub's file-size limit. `python -m src.intent.train` rebuilds it.

```python
from src.intent.predict import IntentClassifier
clf = IntentClassifier()
clf.route("I still haven't received my new card")
# {'intent': 'card_arrival', 'confidence': 0.988, 'action': 'automate', 'alternatives': [...]}
```

## Project layout

```
src/intent/   data loading, baseline, fine-tuning, prediction + hand-off, metrics, significance test
app/          Gradio demo
tests/        data, metrics, baseline and model tests
reports/      results JSON, training curve, training log
data/         Banking77 CSVs (CC BY 4.0, see data/README.md)
```

## Next steps
- Add an out-of-scope class so off-topic messages are rejected, not just routed on low confidence.
- Try a lower learning rate (3e-5) and average over several random seeds.
- Calibrate confidences (temperature scaling) so "0.9" means a 90% chance of being right.
- Export to ONNX or quantise to int8 for faster CPU serving.
