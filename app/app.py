"""Gradio demo. Run locally with: python app/app.py
On Hugging Face Spaces, set MODEL_DIR to the model folder or a Hub model id."""
import os
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.intent.data import MODEL_DIR  # noqa: E402
from src.intent.predict import IntentClassifier  # noqa: E402

classifier = IntentClassifier(os.getenv("MODEL_DIR", MODEL_DIR))

EXAMPLES = [
    "I still haven't received my new card, it's been two weeks",
    "Why was I charged a fee for taking money out of the ATM?",
    "My card payment was declined at the supermarket",
    "How do I change my PIN?",
    "Someone I don't know has made payments with my card",
    "Can I get cash back on my purchase?",
]


def classify(text: str):
    if not text or not text.strip():
        return {}, "Type a message first."
    top = classifier.predict(text, top_k=5)
    routed = classifier.route(text)
    if routed["action"] == "automate":
        note = f"**Automate:** confident it's *{top[0].label}* ({top[0].confidence:.0%})."
    else:
        note = (f"**Hand off to a human:** top guess *{top[0].label}* is only {top[0].confidence:.0%} "
                f"confident (below {classifier.handoff_threshold:.0%}).")
    return {p.label: p.confidence for p in top}, note


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=2, label="Customer message", placeholder="e.g. My card hasn't arrived yet"),
    outputs=[gr.Label(num_top_classes=5, label="Top intents"), gr.Markdown(label="Routing")],
    examples=EXAMPLES,
    title="Banking intent classifier (fine-tuned DistilBERT)",
    description="Sorts a banking customer message into one of 77 intents (Banking77 dataset). "
                "Low-confidence messages are routed to a human.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_port=int(os.getenv("PORT", "7860")))
