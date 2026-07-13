"""
Web frontend for the description -> Python code generator.
Loads the fine-tuned CodeT5 model once at startup and serves a single page
where you type a description and get generated code back.

Run:
    pip install flask
    python3 app.py
Then open http://localhost:5000 in your browser.
"""

from flask import Flask, request, jsonify, render_template
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

OUTPUT_DIR = "./codegen-model"          # fine-tuned model folder
BASE_MODEL = "Salesforce/codet5-base"  # fallback if not trained yet
MAX_INPUT_LEN = 128
MAX_TARGET_LEN = 256

app = Flask(__name__)

# ---- Load the model ONCE at startup (not per request) ----
print("Loading model...")
try:
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(OUTPUT_DIR)
    print(f"Loaded fine-tuned model from {OUTPUT_DIR}")
except Exception:
    print(f"No fine-tuned model in {OUTPUT_DIR}; using base model {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()
print(f"Ready on {device}.")


def generate_code(description: str) -> str:
    prompt = "Generate Python: " + description
    inputs = tokenizer(prompt, return_tensors="pt", max_length=MAX_INPUT_LEN,
                       truncation=True).to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=MAX_TARGET_LEN,
            num_beams=5,
            early_stopping=True,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    data = request.get_json(silent=True) or {}
    description = (data.get("description") or "").strip()
    if not description:
        return jsonify({"error": "Type a description first."}), 400
    try:
        code = generate_code(description)
        return jsonify({"code": code})
    except Exception as e:
        return jsonify({"error": f"Generation failed: {e}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
