"""
train_model.py  — Book Review Generator
─────────────────────────────────────────────────────────────
Builds and trains the LSTM next-word prediction model.

Architecture:
    Input(sequence of token IDs)
    → Embedding(7305, 64)           # dense word vectors
    → LSTM(128, return_sequences=True)
    → Dropout(0.2)
    → LSTM(64)
    → Dropout(0.2)
    → Dense(7305, activation='softmax')   # probability over vocab

Loss     : sparse_categorical_crossentropy  (y stays as int, no one-hot)
Optimizer: Adam(lr=0.001)
Metric   : accuracy

Callbacks used:
    EarlyStopping   — stops if val_loss stops improving (patience=8)
    ReduceLROnPlateau — halves LR if val_loss plateaus (patience=4)
    ModelCheckpoint — saves best weights automatically

Saves:
    model/lstm_model.h5          ← trained weights
    model/training_history.pkl   ← loss/accuracy curves

Run:
    python train_model.py
─────────────────────────────────────────────────────────────
"""

import os
import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)
from tensorflow.keras.optimizers import Adam

from config import (
    PROCESSED_PKL,
    MODEL_PATH,
    HISTORY_PATH,
    MODEL_DIR,
    EMBEDDING_DIM,
    LSTM_UNITS_1,
    LSTM_UNITS_2,
    DROPOUT_RATE,
    BATCH_SIZE,
    EPOCHS,
    VALIDATION_SPLIT,
)


# ─────────────────────────────────────────────────────────────
#  1. LOAD PROCESSED DATA
# ─────────────────────────────────────────────────────────────

def load_data(pkl_path: str = PROCESSED_PKL) -> dict:
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(
            f"Not found: {pkl_path}\n"
            "Run tokenize_sequences.py first."
        )
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    print(f"✔  Loaded processed data")
    print(f"   X shape    : {data['X'].shape}")
    print(f"   y shape    : {data['y'].shape}")
    print(f"   Vocab size : {data['vocab_size']:,}")
    print(f"   Seq length : {data['max_len']}")
    return data


# ─────────────────────────────────────────────────────────────
#  2. BUILD MODEL
# ─────────────────────────────────────────────────────────────

def build_model(vocab_size: int, seq_len: int) -> tf.keras.Model:
    """
    Two-layer stacked LSTM for next-word prediction.

    Why this architecture:
    - Embedding: learns dense 64-dim vectors for each word
      (better than one-hot — similar words cluster together)
    - LSTM-1 with return_sequences=True: reads full sequence,
      passes hidden state at every timestep to LSTM-2
    - LSTM-2: compresses to final context vector
    - Dense softmax: outputs probability for every vocab word
    """
    model = Sequential([
        # Word embeddings — trainable, start random, learn during training
        Embedding(
            input_dim=vocab_size,
            output_dim=EMBEDDING_DIM,
            input_length=seq_len - 1,   # seq_len-1 because last token is y
            name="embedding"
        ),

        # First LSTM — captures local patterns (phrases, collocations)
        LSTM(
            LSTM_UNITS_1,
            return_sequences=True,  # pass all timesteps to next LSTM
            name="lstm_1"
        ),
        Dropout(DROPOUT_RATE, name="dropout_1"),

        # Second LSTM — captures longer-range dependencies
        LSTM(
            LSTM_UNITS_2,
            return_sequences=False,  # only final state needed
            name="lstm_2"
        ),
        Dropout(DROPOUT_RATE, name="dropout_2"),

        # Output layer — probability distribution over entire vocabulary
        Dense(vocab_size, activation="softmax", name="output"),
    ])

    model.compile(
        loss="sparse_categorical_crossentropy",  # y is integer, not one-hot
        optimizer=Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )
    return model


# ─────────────────────────────────────────────────────────────
#  3. TRAIN
# ─────────────────────────────────────────────────────────────

def train(pkl_path: str = PROCESSED_PKL,
          model_path: str = MODEL_PATH,
          history_path: str = HISTORY_PATH) -> tf.keras.Model:

    print("=" * 58)
    print("  LSTM TRAINING — Book Review Generator")
    print("=" * 58)

    # Load data
    data       = load_data(pkl_path)
    X          = data["X"]
    y          = data["y"]
    vocab_size = data["vocab_size"]
    seq_len    = data["max_len"]

    # Build model
    print(f"\n   Building model …")
    model = build_model(vocab_size, seq_len)
    model.summary()

    # ── Callbacks ──────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)

    callbacks = [
        # Stop training when val_loss hasn't improved for 8 epochs
        # restore_best_weights=True → roll back to best checkpoint
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),

        # Halve the learning rate if val_loss stalls for 4 epochs
        # Helps the model escape flat regions without overshooting
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),

        # Save the best model weights during training
        # so we never lose the best checkpoint even if training crashes
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ── Train ──────────────────────────────────────────────
    print(f"\n   Training for up to {EPOCHS} epochs …")
    print(f"   Batch size       : {BATCH_SIZE}")
    print(f"   Validation split : {VALIDATION_SPLIT}")
    print(f"   Early stopping   : patience=8 on val_loss")
    print(f"   Steps/epoch      : ~{len(X) // BATCH_SIZE}\n")

    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Save history ───────────────────────────────────────
    with open(history_path, "wb") as f:
        pickle.dump(history.history, f)
    print(f"\n✔  History saved  → {history_path}")

    # ── Training summary ───────────────────────────────────
    hist = history.history
    best_epoch = int(np.argmin(hist["val_loss"])) + 1
    best_val_loss = min(hist["val_loss"])
    best_val_acc  = hist["val_accuracy"][best_epoch - 1]
    final_train_acc = hist["accuracy"][-1]

    print("\n── Training Summary ────────────────────────────────────")
    print(f"   Epochs trained   : {len(hist['loss'])}")
    print(f"   Best epoch       : {best_epoch}")
    print(f"   Best val_loss    : {best_val_loss:.4f}")
    print(f"   Best val_acc     : {best_val_acc:.4f}  ({best_val_acc*100:.1f}%)")
    print(f"   Final train_acc  : {final_train_acc:.4f}  ({final_train_acc*100:.1f}%)")
    print(f"\n✔  Model saved    → {model_path}")
    print("=" * 58)
    print("\nNext step → run: python generate_review.py")

    return model


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Reproducibility
    tf.random.set_seed(42)
    np.random.seed(42)

    # GPU memory growth (prevents OOM on shared GPUs)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"   GPU detected: {len(gpus)} device(s)")
    else:
        print("   No GPU detected — training on CPU")
        print("   Expected training time: ~15-25 mins on CPU")

    train()