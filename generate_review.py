"""
generate_review.py  v5  — Book Review Generator
─────────────────────────────────────────────────────────────
Uses PURE KERAS 3 only. Does NOT import tensorflow directly.
This avoids the TF 2.19 lazy_loader infinite recursion bug.

Your env has:  keras 3.12.0  (standalone)
               tensorflow-cpu 2.19.1
               
We use keras directly and let it use TF as its backend quietly.

Run:
    python generate_review.py
─────────────────────────────────────────────────────────────
"""

import os
import re
import sys
import types
import pickle
import numpy as np

# ── Tell Keras to use TF backend (it already does by default) ─
os.environ["KERAS_BACKEND"] = "tensorflow"

# ── Suppress TF's lazy_loader by importing TF minimally ───────
# We ONLY use tf for nothing — keras handles everything else
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── Import Keras 3 directly (NOT via tensorflow.keras) ────────
import keras

# ── pad_sequences from keras.src.legacy ──────────────────────
try:
    from keras.src.legacy.preprocessing.sequence import pad_sequences
except ImportError:
    try:
        from keras.preprocessing.sequence import pad_sequences
    except ImportError:
        # Manual implementation as last resort
        def pad_sequences(sequences, maxlen, padding="pre"):
            result = np.zeros((len(sequences), maxlen), dtype="int32")
            for i, seq in enumerate(sequences):
                if len(seq) >= maxlen:
                    result[i] = seq[-maxlen:]
                else:
                    if padding == "pre":
                        result[i, maxlen - len(seq):] = seq
                    else:
                        result[i, :len(seq)] = seq
            return result

# ── Tokenizer pickle patch ────────────────────────────────────
def _patch_tokenizer_pickle():
    """
    Make pickle find Tokenizer class regardless of how it was saved.
    Injects shims for all known module paths Keras ever used.
    """
    try:
        # Get the real Tokenizer from keras.src.legacy
        from keras.src.legacy.preprocessing.text import Tokenizer as _Tok
    except ImportError:
        try:
            from keras.preprocessing.text import Tokenizer as _Tok
        except ImportError:
            return

    # All paths pickle might look for
    paths = [
        "keras.preprocessing",
        "keras.preprocessing.text",
        "keras.src.preprocessing",
        "keras.src.preprocessing.text",
        "keras.src.legacy",
        "keras.src.legacy.preprocessing",
        "keras.src.legacy.preprocessing.text",
        "tensorflow.keras.preprocessing",
        "tensorflow.keras.preprocessing.text",
    ]

    for path in paths:
        if path not in sys.modules:
            sys.modules[path] = types.ModuleType(path)
        # Attach Tokenizer to every text module
        if path.endswith(".text"):
            sys.modules[path].Tokenizer = _Tok

# Run patch at import time
_patch_tokenizer_pickle()

from config import (
    MODEL_PATH,
    TOKENIZER_PATH,
    MAX_SEQUENCE_LEN,
    GENERATE_MAX_WORDS,
)

DEFAULT_TEMPERATURE = 0.45

BAN_LIST = {
    "br", "href", "img", "div", "span", "amp",
    "somos", "libro", "que", "vel", "thor", "vader",
    "influente", "teller", "se", "en", "de", "la", "el",
    "von", "les", "und", "das", "ist", "ein", "der",
    "blogtwitterbooktubefacebookinstamy", "pango", "booktube",
    "instagram", "twitter", "facebook",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "oct", "nov", "dec",
    "s", "t", "m", "p", "e", "j", "d", "q", "w",
    "pm", "th",
}

_model      = None
_tokenizer  = None
_index_word = None


def _load_assets():
    global _model, _tokenizer, _index_word

    if _model is not None:
        return

    # ── Load model using pure Keras 3 ────────────────────────
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\nRun train_model.py first.")

    _model = keras.models.load_model(MODEL_PATH, compile=False)
    print(f"✔  Model loaded : {MODEL_PATH}")

    # ── Load tokenizer ────────────────────────────────────────
    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}\nRun tokenize_sequences.py first.")

    _patch_tokenizer_pickle()

    with open(TOKENIZER_PATH, "rb") as f:
        _tokenizer = pickle.load(f)

    _index_word = {v: k for k, v in _tokenizer.word_index.items()}
    print(f"✔  Tokenizer loaded : vocab={len(_tokenizer.word_index):,} words")


def _sample(predictions, temperature, recent_indices, penalty=0.6):
    preds = np.asarray(predictions, dtype="float64")
    for idx in set(recent_indices[-8:]):
        if 0 < idx < len(preds):
            preds[idx] *= penalty
    preds = np.log(preds + 1e-10) / temperature
    preds = np.exp(preds)
    preds = preds / preds.sum()
    return int(np.random.choice(len(preds), p=preds))


def _build_seed(item_name, sentiment, rating, recommendation):
    name = re.sub(r"[^a-z0-9 ]", " ", item_name.lower())
    name = " ".join(name.split()[:8])
    return f"books {sentiment.lower().strip()} {rating}stars {recommendation.lower().strip()} {name}"


def _verify_seed(seed):
    _load_assets()
    verified = [t for t in seed.split() if t in _tokenizer.word_index]
    return " ".join(verified) if verified else "books positive 5stars yes"


def generate(item_name,
             sentiment      = "Positive",
             rating         = 5,
             recommendation = "Yes",
             max_words      = GENERATE_MAX_WORDS,
             temperature    = DEFAULT_TEMPERATURE):
    """
    Generate a book review.
    Returns: str
    """
    _load_assets()
    np.random.seed(None)

    seed_text    = _verify_seed(_build_seed(item_name, sentiment, rating, recommendation))
    current_text = seed_text
    generated_words = []
    recent_indices  = []

    ban_indices = {_tokenizer.word_index[w] for w in BAN_LIST if w in _tokenizer.word_index}

    for _ in range(max_words):
        token_ids = _tokenizer.texts_to_sequences([current_text])[0]
        padded    = pad_sequences([token_ids], maxlen=MAX_SEQUENCE_LEN - 1, padding="pre")
        preds     = _model.predict(padded, verbose=0)[0]

        for ban_idx in ban_indices:
            if ban_idx < len(preds):
                preds[ban_idx] = 0.0

        next_idx  = _sample(preds, temperature, recent_indices)
        next_word = _index_word.get(next_idx, "")

        if not next_word or next_word == "<OOV>" or next_idx in ban_indices or len(next_word) < 2:
            continue

        generated_words.append(next_word)
        recent_indices.append(next_idx)
        current_text += " " + next_word

    return _clean_output(" ".join(generated_words))


def _clean_output(text):
    text = re.sub(r" +", " ", text).strip()
    text = re.sub(r"([.!?])([a-zA-Z])", r"\1 \2", text)
    if text:
        text = text[0].upper() + text[1:]
    text = re.sub(r"([.!?])\s+([a-z])",
                  lambda m: m.group(1) + " " + m.group(2).upper(), text)
    return text


if __name__ == "__main__":
    print("=" * 58)
    print("  BOOK REVIEW GENERATOR  v5")
    print("=" * 58)
    review = generate("Atomic Habits", sentiment="Positive",
                      rating=5, recommendation="Yes",
                      max_words=80, temperature=0.45)
    print(f"\nReview:\n{review}\n")
    print("=" * 58)