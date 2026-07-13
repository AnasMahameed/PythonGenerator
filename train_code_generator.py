"""
Description -> Python code generator  (accuracy-tuned, with metrics + plot)
==========================================================================
You write a natural-language description of what a function should do, and the
model generates Python code by fine-tuning a pretrained seq2seq Transformer.
 - The ENCODER reads your sentence (attention over the sentence).
 - The DECODER generates Python tokens, conditioned on the encoder via cross-attention.

During training this reports VALIDATION TOKEN ACCURACY every 50 steps and, when
training finishes, writes a PNG graph of loss + accuracy to ./training_stats.png

----------------------------------------------------------------------
SETUP (run once):
    pip install torch transformers datasets evaluate accelerate matplotlib

USAGE:
    python3 train_code_generator.py --train
    python3 train_code_generator.py --generate "sort a list of numbers"
----------------------------------------------------------------------

IMPORTANT — how to read "accuracy" here:
  The reported number is TOKEN ACCURACY: the fraction of predicted tokens that
  match the reference code token-for-token. It is a useful TREND signal (is the
  model improving?), NOT a measure of whether the code actually runs. Two correct
  programs written differently can score low; real "does it work" accuracy
  (pass@k) needs executing code against tests, which this dataset doesn't provide.
  So: watch the trend, don't read it as "X% of my code is correct."

READ THIS — the biggest levers for accuracy are NOT hyperparameters:
  1. MODEL_NAME: bigger model = much better. small(60M) < base(220M) < codet5p-770m.
  2. DATA_SPLIT: more data = much better. "train[:2%]" is a toy slice.
  The defaults below are set to the strongest version that's still realistic to
  run (base model + larger slice). Even so, a fine-tuned CodeT5 will not be
  "highly accurate" on full algorithms — that needs much larger pretrained models.
"""

import argparse
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)

# Our hand-written T5/CodeT5 architecture (see codet5_model.py).
from codet5_model import from_pretrained_codet5, build_codet5_small

# Set True to train the architecture with RANDOM weights (pure from-scratch:
# needs lots of data/time, accuracy will be low). False loads the real CodeT5
# pretrained weights INTO our architecture so fine-tuning converges as before.
FROM_SCRATCH = True

# ======================================================================
# CONFIG — tune these
# ======================================================================
# --- Model & data (HIGHEST IMPACT) ---
# Tuned for a 4GB GPU (Legion T7, i7-12700H): small model + trimmed sequences so
# it fits in VRAM and trains fast. To push accuracy higher at the cost of speed,
# raise DATA_SPLIT toward "train[:40%]" first; move to codet5-base only if you
# later get a bigger GPU (it will likely OOM on 4GB).
MODEL_NAME = "Salesforce/codet5-small"    # 60M params: fits your 4GB GPU, trains fast
OUTPUT_DIR = "./codegen-model"
DATA_SPLIT = "train[:15%]"               # ~18k examples: enough to learn, still quick

# --- Sequence lengths ---
MAX_INPUT_LEN = 96          # most docstrings fit; shorter = faster
MAX_TARGET_LEN = 192        # most functions fit; shorter = faster

# --- Training hyperparameters ---
LEARNING_RATE = 2e-4
TRAIN_BATCH_SIZE = 8                      # small model fits a real batch on 4GB
GRAD_ACCUM_STEPS = 4                       # effective batch = 8 * 4 = 32 (good for accuracy)
NUM_EPOCHS = 4                           # early stopping ends sooner if it plateaus
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
EARLY_STOP_PATIENCE = 2

# --- Evaluation / logging cadence ---
EVAL_EVERY_STEPS = 200                    # eval is slow; do it less often to keep training fast

# --- Generation (inference) ---
NUM_BEAMS = 4                            # fewer beams = faster generation
REPETITION_PENALTY = 1.2

STATS_PNG = "./training_stats.png"


# ======================================================================
# DATA
# ======================================================================
def load_and_prepare_data(tokenizer):
    """CodeSearchNet (Python): pairs of (docstring, code)."""
    dataset = load_dataset("code_search_net", "python",
                           split=DATA_SPLIT)
    dataset = dataset.filter(lambda x: x["func_documentation_string"].strip() != "")

    def preprocess(batch):
        inputs = ["Generate Python: " + d for d in batch["func_documentation_string"]]
        targets = batch["func_code_string"]
        model_inputs = tokenizer(
            inputs, max_length=MAX_INPUT_LEN, truncation=True, padding=False
        )
        labels = tokenizer(
            text_target=targets, max_length=MAX_TARGET_LEN, truncation=True, padding=False
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)
    return tokenized.train_test_split(test_size=0.1)


# ======================================================================
# METRIC — validation token accuracy
# ======================================================================
def preprocess_logits_for_metrics(logits, labels):
    """Convert logits to token ids on-GPU each step, BEFORE they accumulate.
    Without this, eval tries to store full-vocab logits for the whole val set
    and runs out of memory. argmax shrinks vocab dim (~32k) down to 1."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def build_compute_metrics(tokenizer):
    """
    Token accuracy = fraction of non-padding reference tokens the model predicted
    correctly. Reported as a percentage. See the header note on what this means.
    """
    pad_id = tokenizer.pad_token_id

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]
        # logits -> token ids if needed
        if preds.ndim == 3:
            preds = preds.argmax(-1)

        preds = np.asarray(preds)
        labels = np.asarray(labels)

        # labels use -100 to mark padding that should be ignored
        mask = labels != -100
        # align lengths defensively (beam/generate can differ by a token)
        min_len = min(preds.shape[1], labels.shape[1])
        preds = preds[:, :min_len]
        labels = labels[:, :min_len]
        mask = mask[:, :min_len]

        correct = ((preds == labels) & mask).sum()
        total = mask.sum()
        acc = float(correct) / float(total) if total > 0 else 0.0
        return {"token_accuracy_pct": round(acc * 100, 2)}

    return compute_metrics


# ======================================================================
# PLOTTING
# ======================================================================
def plot_stats(log_history, out_path=STATS_PNG):
    """Write a PNG with train loss, eval loss, and eval token accuracy over steps."""
    import matplotlib
    matplotlib.use("Agg")  # no display needed (headless / WSL)
    import matplotlib.pyplot as plt

    train_steps, train_loss = [], []
    eval_steps, eval_loss, eval_acc = [], [], []

    for e in log_history:
        if "loss" in e and "eval_loss" not in e:
            train_steps.append(e["step"]); train_loss.append(e["loss"])
        if "eval_loss" in e:
            eval_steps.append(e["step"]); eval_loss.append(e["eval_loss"])
        if "eval_token_accuracy_pct" in e:
            eval_acc.append(e["eval_token_accuracy_pct"])

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.set_xlabel("training step")
    ax1.set_ylabel("loss")
    if train_loss:
        ax1.plot(train_steps, train_loss, label="train loss", color="#4c78a8", alpha=0.8)
    if eval_loss:
        ax1.plot(eval_steps, eval_loss, label="val loss", color="#e45756",
                 marker="o", markersize=3)
    ax1.tick_params(axis="y")
    ax1.legend(loc="upper left")

    if eval_acc:
        ax2 = ax1.twinx()
        ax2.set_ylabel("val token accuracy (%)")
        ax2.plot(eval_steps[:len(eval_acc)], eval_acc, label="val token acc %",
                 color="#54a24b", marker="s", markersize=3)
        ax2.set_ylim(0, 100)
        ax2.legend(loc="upper right")

    plt.title("Training stats")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"Saved training graph to {out_path}")


# ======================================================================
# TRAINING
# ======================================================================
def train():
    if FROM_SCRATCH:
        # Pure from-scratch: random weights in our architecture.
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
        model = build_codet5_small(vocab_size=tokenizer.vocab_size)
        print("Using OUR architecture with RANDOM init (from scratch).")
    else:
        # Our architecture, but with the real pretrained CodeT5 weights copied in.
        model, tokenizer = from_pretrained_codet5(MODEL_NAME)
        print("Using OUR architecture with PRETRAINED CodeT5 weights loaded in.")

    splits = load_and_prepare_data(tokenizer)
    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=1,          # tiny eval batch: avoids the OOM at evaluation
        eval_accumulation_steps=1,             # move eval predictions GPU->CPU each step (key fix)
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",   # slightly better generalization, free
        weight_decay=WEIGHT_DECAY,
        eval_strategy="steps",                # evaluate on a step cadence...
        eval_steps=EVAL_EVERY_STEPS,          # ...every 50 steps
        save_strategy="steps",
        save_steps=EVAL_EVERY_STEPS,
        logging_strategy="steps",
        logging_steps=EVAL_EVERY_STEPS,       # so accuracy prints alongside eval
        predict_with_generate=False,          # metric uses teacher-forced logits (fast)
        load_best_model_at_end=True,
        metric_for_best_model="eval_token_accuracy_pct",
        greater_is_better=True,               # higher accuracy = better checkpoint
        save_total_limit=2,
        save_safetensors=False,   # our model has tied weights; .bin handles them, safetensors rejects them
        # fp16 can be unstable with a hand-written model; enable only on GPU and
        # disable it here if you see NaN losses (set fp16=False).
        fp16=torch.cuda.is_available() and not FROM_SCRATCH,
        report_to="none",
        dataloader_num_workers=4,     # i7 feeds the GPU faster, less idle time
        # gradient_checkpointing left OFF: small model fits 4GB, and OFF is faster
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=splits["train"],
        eval_dataset=splits["test"],
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=build_compute_metrics(tokenizer),
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    print("Starting fine-tuning...")
    print(f"Validation token accuracy will print every {EVAL_EVERY_STEPS} steps.\n")
    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Done. Best model saved to {OUTPUT_DIR}")

    # write the graph
    try:
        plot_stats(trainer.state.log_history)
    except Exception as e:
        print(f"(Could not write graph: {e})")


# ======================================================================
# INFERENCE / GENERATION
# ======================================================================
def generate(description: str):
    import os
    # Build our architecture and load weights: prefer the fine-tuned checkpoint,
    # else fall back to pretrained CodeT5 weights in our architecture.
    ckpt = os.path.join(OUTPUT_DIR, "pytorch_model.bin")
    model, tokenizer = from_pretrained_codet5(MODEL_NAME)
    if os.path.isdir(OUTPUT_DIR) and os.path.exists(ckpt):
        try:
            state = torch.load(ckpt, map_location="cpu")
            # strict=False: lm_head.weight may be absent (it's tied to shared); we re-tie below
            model.load_state_dict(state, strict=False)
            model.tie_weights()   # re-point lm_head at shared embedding after load
            tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR, use_fast=False)
            print(f"Loaded fine-tuned weights from {OUTPUT_DIR}")
        except Exception as e:
            print(f"Could not load fine-tuned checkpoint ({e}); using pretrained weights.")
    else:
        print(f"No fine-tuned model in {OUTPUT_DIR}; using pretrained CodeT5 weights.")
        print("(Run with --train first for results tuned to your data.)\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    prompt = "Generate Python: " + description
    inputs = tokenizer(prompt, return_tensors="pt", max_length=MAX_INPUT_LEN,
                       truncation=True).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=MAX_TARGET_LEN,
        )
    code = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print("\n=== Description ===")
    print(description)
    print("\n=== Generated Python ===")
    print(code)


# ======================================================================
# CLI
# ======================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Description -> Python code generator")
    parser.add_argument("--train", action="store_true", help="Fine-tune the model")
    parser.add_argument("--generate", type=str, metavar="DESCRIPTION",
                        help="Generate code from a natural-language description")
    cli = parser.parse_args()

    if cli.train:
        train()
    elif cli.generate:
        generate(cli.generate)
    else:
        parser.print_help()