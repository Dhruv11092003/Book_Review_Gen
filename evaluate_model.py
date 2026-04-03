"""
evaluate_model.py  —  Book Review Generator
─────────────────────────────────────────────────────────────
Model health-check and evaluation utilities.

What this file does:
  1. Loads training history (loss / accuracy curves)
  2. Plots and saves:
       - model/loss_curve.png        ← train vs val loss
       - model/accuracy_curve.png    ← train vs val accuracy
  3. Prints model architecture summary + parameter count
  4. Prints vocabulary size + perplexity (exp of val_loss)
  5. Generates 5 sample reviews using generate_review.py
     to visually verify output quality

Run:
    python evaluate_model.py
─────────────────────────────────────────────────────────────
"""

import os
import pickle
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import tensorflow as tf

from config import (
    MODEL_PATH,
    TOKENIZER_PATH,
    HISTORY_PATH,
    MODEL_DIR,
)


# ─────────────────────────────────────────────────────────────
#  1. PLOT TRAINING CURVES
# ─────────────────────────────────────────────────────────────

def plot_curves(history: dict, save_dir: str = MODEL_DIR) -> None:
    """
    Plot and save loss + accuracy curves side by side.

    Parameters
    ----------
    history  : dict loaded from training_history.pkl
               keys: 'loss', 'val_loss', 'accuracy', 'val_accuracy'
    save_dir : folder where PNGs will be saved
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)

    # ── Loss curve ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["loss"],     "b-o", markersize=3,
            label="Training loss")
    ax.plot(epochs, history["val_loss"], "r-o", markersize=3,
            label="Validation loss")

    # Mark best epoch (lowest val_loss)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    best_val   = min(history["val_loss"])
    ax.axvline(x=best_epoch, color="green", linestyle="--", alpha=0.7,
               label=f"Best epoch: {best_epoch}")
    ax.annotate(f"  val_loss={best_val:.4f}",
                xy=(best_epoch, best_val),
                fontsize=8, color="green")

    ax.set_title("Training vs Validation Loss", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (sparse_categorical_crossentropy)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    loss_path = os.path.join(save_dir, "loss_curve.png")
    fig.savefig(loss_path, dpi=120)
    plt.close(fig)
    print(f"✔  Loss curve saved     → {loss_path}")

    # ── Accuracy curve ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [v * 100 for v in history["accuracy"]],
            "b-o", markersize=3, label="Training accuracy")
    ax.plot(epochs, [v * 100 for v in history["val_accuracy"]],
            "r-o", markersize=3, label="Validation accuracy")

    # Mark best val_accuracy epoch
    best_acc_epoch = int(np.argmax(history["val_accuracy"])) + 1
    best_acc       = max(history["val_accuracy"]) * 100
    ax.axvline(x=best_acc_epoch, color="green", linestyle="--", alpha=0.7,
               label=f"Best epoch: {best_acc_epoch}")
    ax.annotate(f"  val_acc={best_acc:.1f}%",
                xy=(best_acc_epoch, best_acc),
                fontsize=8, color="green")

    ax.set_title("Training vs Validation Accuracy", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    acc_path = os.path.join(save_dir, "accuracy_curve.png")
    fig.savefig(acc_path, dpi=120)
    plt.close(fig)
    print(f"✔  Accuracy curve saved → {acc_path}")


# ─────────────────────────────────────────────────────────────
#  2. PRINT MODEL STATS
# ─────────────────────────────────────────────────────────────

def print_model_stats(history: dict) -> None:
    """
    Print a human-friendly summary of training results.

    Includes:
    - Epochs trained
    - Best epoch & metrics
    - Perplexity  = exp(val_loss)
      → lower is better; a language model with perplexity 50
        is roughly as uncertain as choosing uniformly from 50 words
    """
    hist = history
    n_epochs       = len(hist["loss"])
    best_epoch     = int(np.argmin(hist["val_loss"])) + 1
    best_val_loss  = min(hist["val_loss"])
    best_val_acc   = hist["val_accuracy"][best_epoch - 1] * 100
    final_train_acc = hist["accuracy"][-1] * 100
    perplexity      = math.exp(best_val_loss)

    print("\n── Model Training Summary ──────────────────────────────")
    print(f"   Epochs trained       : {n_epochs}")
    print(f"   Best epoch           : {best_epoch}")
    print(f"   Best val_loss        : {best_val_loss:.4f}")
    print(f"   Best val_accuracy    : {best_val_acc:.1f}%")
    print(f"   Final train_accuracy : {final_train_acc:.1f}%")
    print(f"   Perplexity           : {perplexity:.1f}")
    print(f"   (Perplexity ≈ avg word choices the model is uncertain about)")

    # Health check
    overfit_gap = final_train_acc - best_val_acc
    print(f"\n── Health Check ───────────────────────────────────────")
    if overfit_gap > 30:
        print(f"   ⚠  Overfitting gap: {overfit_gap:.1f}% — consider more Dropout or data")
    elif overfit_gap > 15:
        print(f"   ⚡ Mild overfit gap: {overfit_gap:.1f}% — normal for small datasets")
    else:
        print(f"   ✔  Train/val gap: {overfit_gap:.1f}% — good generalisation")

    if perplexity < 30:
        print(f"   ✔  Perplexity {perplexity:.1f} — good. Model is focused.")
    elif perplexity < 80:
        print(f"   ✔  Perplexity {perplexity:.1f} — acceptable for a character-level review model.")
    else:
        print(f"   ⚠  Perplexity {perplexity:.1f} — high. Consider more data or longer training.")


# ─────────────────────────────────────────────────────────────
#  3. PRINT VOCAB & ARCHITECTURE
# ─────────────────────────────────────────────────────────────

def print_architecture_info() -> None:
    """Load model + tokenizer and print architecture summary."""

    if not os.path.exists(MODEL_PATH):
        print(f"⚠  Model not found at {MODEL_PATH}")
        return
    if not os.path.exists(TOKENIZER_PATH):
        print(f"⚠  Tokenizer not found at {TOKENIZER_PATH}")
        return

    print("\n── Loading Model & Tokenizer ──────────────────────────")
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    vocab_size    = len(tokenizer.word_index)
    total_params  = model.count_params()
    trainable     = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )

    print(f"   Vocabulary size      : {vocab_size:,} words")
    print(f"   Total parameters     : {total_params:,}")
    print(f"   Trainable parameters : {trainable:,}")

    print("\n── Layer Architecture ─────────────────────────────────")
    model.summary()


# ─────────────────────────────────────────────────────────────
#  4. GENERATE SAMPLE REVIEWS
# ─────────────────────────────────────────────────────────────

def generate_samples() -> None:
    """
    Generate 5 sample reviews to visually check output quality.
    Uses the generate_review.py module.
    """
    # Import here to avoid circular imports at module level
    try:
        from generate_review import generate
    except ImportError as e:
        print(f"⚠  Could not import generate_review: {e}")
        return

    test_cases = [
        dict(item_name="Atomic Habits",       sentiment="Positive",
             rating=5, recommendation="Yes",   temperature=0.45),
        dict(item_name="The Alchemist",        sentiment="Positive",
             rating=5, recommendation="Yes",   temperature=0.5),
        dict(item_name="The Great Gatsby",     sentiment="Neutral",
             rating=3, recommendation="Maybe", temperature=0.45),
        dict(item_name="Fifty Shades of Grey", sentiment="Negative",
             rating=2, recommendation="No",    temperature=0.4),
        dict(item_name="Sapiens",              sentiment="Positive",
             rating=4, recommendation="Yes",   temperature=0.5),
    ]

    print("\n── Sample Generated Reviews ───────────────────────────")
    for i, tc in enumerate(test_cases, 1):
        print(f"\n  [{i}] Book: {tc['item_name']}")
        print(f"      Sentiment: {tc['sentiment']}  |  "
              f"Rating: {tc['rating']}/5  |  "
              f"Recommend: {tc['recommendation']}")
        print(f"      Temp: {tc['temperature']}")
        print(f"      Review:")
        print(f"      {'─' * 50}")
        try:
            review = generate(
                item_name=tc["item_name"],
                sentiment=tc["sentiment"],
                rating=tc["rating"],
                recommendation=tc["recommendation"],
                max_words=80,
                temperature=tc["temperature"],
            )
            # Word-wrap at 60 chars for readability
            words = review.split()
            line, lines = [], []
            for w in words:
                line.append(w)
                if sum(len(x) + 1 for x in line) > 60:
                    lines.append(" ".join(line[:-1]))
                    line = [line[-1]]
            if line:
                lines.append(" ".join(line))
            for ln in lines:
                print(f"      {ln}")
        except Exception as e:
            print(f"      ⚠  Generation failed: {e}")


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def evaluate() -> None:
    print("=" * 58)
    print("  EVALUATE MODEL  —  Book Review Generator")
    print("=" * 58)

    # ── Load training history ──────────────────────────────
    if not os.path.exists(HISTORY_PATH):
        print(f"⚠  History file not found: {HISTORY_PATH}")
        print("   Run train_model.py first, then re-run this script.")
        return

    with open(HISTORY_PATH, "rb") as f:
        history = pickle.load(f)
    print(f"✔  History loaded from : {HISTORY_PATH}")

    # ── Plot curves ────────────────────────────────────────
    plot_curves(history)

    # ── Print training stats ───────────────────────────────
    print_model_stats(history)

    # ── Print architecture ────────────────────────────────
    print_architecture_info()

    # ── Generate sample reviews ───────────────────────────
    generate_samples()

    print("\n" + "=" * 58)
    print("  Evaluation complete!")
    print(f"  Check model/ folder for loss_curve.png and accuracy_curve.png")
    print("=" * 58)
    print("\nNext step → run:  streamlit run app.py")


if __name__ == "__main__":
    evaluate()