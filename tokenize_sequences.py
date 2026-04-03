"""
tokenize_sequences.py  — Book Review Generator
─────────────────────────────────────────────────────────────
Converts cleaned text into padded n-gram sequences for LSTM.

Steps:
  1. Load cleaned_reviews.csv
  2. Fit Keras Tokenizer on all training_text → word-to-index vocab
  3. For every review, generate ALL n-gram sub-sequences
       e.g.  "i love this book" →
             [i, love]
             [i, love, this]
             [i, love, this, book]
  4. Pad every sequence to MAX_SEQUENCE_LEN (left-padding with 0s)
  5. Split into:
       X  = all tokens except the last  (input)
       y  = last token only             (label / next word)
  6. y stays as INTEGER index (not one-hot) →
     use sparse_categorical_crossentropy in training
     (one-hot would need ~3 GB RAM — not practical)
  7. Save:
       model/tokenizer.pkl        ← word↔index mappings
       data/processed/processed_data.pkl  ← X, y arrays + metadata

Run:
    python tokenize_sequences.py
─────────────────────────────────────────────────────────────
"""

import os
import pickle
import numpy as np
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import (
    CLEANED_CSV,
    PROCESSED_PKL,
    TOKENIZER_PATH,
    MODEL_DIR,
    PROCESSED_DIR,
    MAX_SEQUENCE_LEN,
)


def build_ngram_sequences(token_ids: list, max_len: int) -> list:
    """
    Given a list of token IDs for one review, return all
    n-gram subsequences of length 2 up to max_len.

    Example (token_ids = [4, 7, 2, 9], max_len = 5):
        → [[4, 7],
           [4, 7, 2],
           [4, 7, 2, 9]]

    Each sub-sequence will be padded to max_len later.
    The last token is the prediction target (y).
    """
    sequences = []
    for i in range(2, len(token_ids) + 1):
        seq = token_ids[:i]
        sequences.append(seq)
    return sequences


def tokenize(input_path: str = CLEANED_CSV,
             output_pkl: str = PROCESSED_PKL,
             tokenizer_path: str = TOKENIZER_PATH,
             max_len: int = MAX_SEQUENCE_LEN) -> dict:

    print("=" * 58)
    print("  TOKENISATION & SEQUENCE BUILDER")
    print("=" * 58)

    # ── 1. Load data ──────────────────────────────────────────
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Not found: {input_path}\n"
            "Run preprocess.py then synthetic_generator.py first."
        )

    df = pd.read_csv(input_path)
    texts = df["training_text"].dropna().tolist()
    print(f"\n✔  Loaded    : {len(texts):,} training texts")

    # ── 2. Fit Tokenizer ──────────────────────────────────────
    print("\n   Fitting tokenizer on corpus …")
    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    vocab_size = len(tokenizer.word_index) + 1   # +1 for padding index 0
    print(f"   Vocab size : {vocab_size:,} unique tokens (including <OOV> & pad)")

    # Show top 20 most frequent words
    top20 = sorted(tokenizer.word_counts.items(),
                   key=lambda x: x[1], reverse=True)[:20]
    print(f"   Top 20 words: {[w for w,_ in top20]}")

    # ── 3. Convert texts → token ID sequences ────────────────
    print("\n   Converting texts to token sequences …")
    all_sequences = []

    for text in texts:
        # Convert the full review text to a list of integer IDs
        token_ids = tokenizer.texts_to_sequences([text])[0]

        # Build all n-gram sub-sequences from this review
        ngrams = build_ngram_sequences(token_ids, max_len)

        # Keep only sequences that fit within max_len
        # (longer ones would lose too much context when truncated)
        for seq in ngrams:
            if len(seq) <= max_len:
                all_sequences.append(seq)

    print(f"   Total sequences generated : {len(all_sequences):,}")

    # ── 4. Pad sequences ──────────────────────────────────────
    # pad_sequences adds 0s to the LEFT so the meaningful tokens
    # are always at the right end → suits LSTM's left-to-right read
    print("\n   Padding sequences to length", max_len, "…")
    padded = pad_sequences(all_sequences, maxlen=max_len, padding="pre")
    print(f"   Padded array shape : {padded.shape}")

    # ── 5. Split into X and y ─────────────────────────────────
    # X = all columns except the last  → context tokens
    # y = last column only             → next word to predict
    X = padded[:, :-1]   # shape: (n_sequences, max_len - 1)
    y = padded[:, -1]    # shape: (n_sequences,)  — integer labels

    print(f"\n   X shape : {X.shape}  (input sequences)")
    print(f"   y shape : {y.shape}  (target word indices, sparse int)")
    print(f"   X dtype : {X.dtype}")
    print(f"   y dtype : {y.dtype}")

    # Memory report
    x_mb = X.nbytes / 1e6
    y_mb = y.nbytes / 1e6
    print(f"\n   X memory : {x_mb:.1f} MB")
    print(f"   y memory : {y_mb:.2f} MB  (sparse — no one-hot needed)")

    # ── 6. Verify a sample ────────────────────────────────────
    print("\n── Sample sequence check ───────────────────────────────")
    idx = 10
    sample_x = X[idx]
    sample_y = y[idx]
    # Reverse-lookup word from index
    index_word = {v: k for k, v in tokenizer.word_index.items()}
    decoded_x = " ".join(index_word.get(t, "<PAD>") for t in sample_x if t != 0)
    decoded_y = index_word.get(sample_y, "<UNK>")
    print(f"   Input  : … {decoded_x[-80:]}")
    print(f"   Target : '{decoded_y}'  (index {sample_y})")

    # ── 7. Save tokenizer ─────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(tokenizer_path, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"\n✔  Tokenizer saved → {tokenizer_path}")

    # ── 8. Save processed data ────────────────────────────────
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    data = {
        "X":          X,
        "y":          y,
        "vocab_size": vocab_size,
        "max_len":    max_len,
        "n_sequences": len(all_sequences),
        "tokenizer":  tokenizer,   # also embedded here for convenience
    }
    with open(output_pkl, "wb") as f:
        pickle.dump(data, f)
    print(f"✔  Processed data saved → {output_pkl}")
    print("=" * 58)

    return data


if __name__ == "__main__":
    data = tokenize()
    print(f"\nSummary:")
    print(f"  Vocab size   : {data['vocab_size']:,}")
    print(f"  Sequences    : {data['n_sequences']:,}")
    print(f"  X shape      : {data['X'].shape}")
    print(f"  Seq length   : {data['max_len']} tokens")
    print(f"\nNext step → run: python train_model.py")