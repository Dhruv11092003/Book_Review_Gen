"""
config.py  (v2 — Book Review Generator edition)
─────────────────────────────────────────────────────────────
Central configuration. Every other module imports from here.
Change a value ONCE → updates everywhere.
─────────────────────────────────────────────────────────────
"""

import os

# ── Root paths ────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(BASE_DIR, "data")
RAW_DIR       = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
ENRICHED_DIR  = os.path.join(DATA_DIR, "enriched")
MODEL_DIR     = os.path.join(BASE_DIR, "model")

# ── Data files ────────────────────────────────────────────────
GOODREADS_CSV = os.path.join(RAW_DIR,       "goodreads_reviews.csv")
COMBINED_CSV  = os.path.join(PROCESSED_DIR, "combined_reviews.csv")
CLEANED_CSV   = os.path.join(PROCESSED_DIR, "cleaned_reviews.csv")
PROCESSED_PKL = os.path.join(PROCESSED_DIR, "processed_data.pkl")

# ── Model files ───────────────────────────────────────────────
MODEL_PATH      = os.path.join(MODEL_DIR, "lstm_model.h5")
TOKENIZER_PATH  = os.path.join(MODEL_DIR, "tokenizer.pkl")
HISTORY_PATH    = os.path.join(MODEL_DIR, "training_history.pkl")

# ── Project scope: Books only ─────────────────────────────────
CATEGORY = "Books"

# ── Sentiment / recommendation labels ────────────────────────
SENTIMENTS      = ["Positive", "Neutral", "Negative"]
RECOMMENDATIONS = ["Yes", "No", "Maybe"]
RATING_RANGE    = [1, 2, 3, 4, 5]

# ── Scraper settings ──────────────────────────────────────────
SCRAPER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
SCRAPER_TIMEOUT        = 15
MAX_REVIEWS_PER_SOURCE = 300
SCRAPE_DELAY_SECONDS   = 2

# ── Preprocessing ─────────────────────────────────────────────
MAX_REVIEW_WORDS = 80   # words to keep per review after cleaning

# ── LSTM hyper-parameters ─────────────────────────────────────
EMBEDDING_DIM    = 64   # smaller vocab → smaller embedding is fine
LSTM_UNITS_1     = 128
LSTM_UNITS_2     = 64
DROPOUT_RATE     = 0.2
BATCH_SIZE       = 32
EPOCHS           = 80   # more epochs, smaller dataset
VALIDATION_SPLIT = 0.1
MAX_SEQUENCE_LEN = 40   # n-gram window (tokens)
TEMPERATURE      = 0.7  # generation creativity
GENERATE_MAX_WORDS = 100  # words to generate per review

# ── Transformer Model Settings ──────────────────────────────────
TRANSFORMER_MODEL_NAME = "distilgpt2"  # Options: "distilgpt2", "gpt2"
TRANSFORMER_MODEL_DIR = os.path.join(MODEL_DIR, "transformer")
MAX_SEQ_LENGTH_TRANSFORMER = 256
TRANSFORMER_BATCH_SIZE = 8
TRANSFORMER_LEARNING_RATE = 5e-5
TRANSFORMER_EPOCHS = 3
TRANSFORMER_WARMUP_STEPS = 500

# ── Generation Settings ──────────────────────────────────────────
GENERATION_TEMPERATURE = 0.8
GENERATION_TOP_K = 50
GENERATION_TOP_P = 0.9
GENERATION_REPETITION_PENALTY = 1.2
GENERATION_MAX_NEW_TOKENS = 200

# ── Hugging Face API Settings ─────────────────────────────────────
HF_API_URL = "https://api-inference.huggingface.co/models/"
HF_PRIMARY_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
HF_FALLBACK_MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.2",
    "HuggingFaceH4/zephyr-7b-beta",
]
HF_MAX_RETRIES = 3
HF_RETRY_DELAY = 20
HF_RATE_LIMIT_DELAY = 60