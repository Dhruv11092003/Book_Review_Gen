"""
preprocess.py  (v2 — Book Review Generator edition)
─────────────────────────────────────────────────────────────
Fixes the scraped data (all ratings=3, all Neutral) and
builds a clean, balanced training CSV.

Pipeline:
  1. Load combined_reviews.csv
  2. Re-derive rating / sentiment / recommendation from review_text
     using simple keyword signals (since scraper defaulted everything)
  3. Clean review_text  (HTML → lowercase → contractions → lemmatize)
  4. Truncate cleaned review to first MAX_REVIEW_WORDS words
     (long reviews hurt LSTM; 80 words is the sweet spot for 800 rows)
  5. Rebuild context_prefix:
       "books <sentiment> <rating>stars <recommendation> <item_name>"
  6. Save cleaned_reviews.csv

Run:
    python preprocess.py
─────────────────────────────────────────────────────────────
"""

import os
import re
import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from config import COMBINED_CSV, CLEANED_CSV, PROCESSED_DIR

# ── NLTK downloads ────────────────────────────────────────────
for pkg in ["wordnet", "omw-1.4", "punkt"]:
    nltk.download(pkg, quiet=True)

# How many words of cleaned review to keep per training row
MAX_REVIEW_WORDS = 80

# ── Contraction map ───────────────────────────────────────────
CONTRACTIONS = {
    "don't":"do not","doesn't":"does not","didn't":"did not",
    "isn't":"is not","aren't":"are not","wasn't":"was not",
    "weren't":"were not","haven't":"have not","hasn't":"has not",
    "hadn't":"had not","won't":"will not","wouldn't":"would not",
    "can't":"cannot","couldn't":"could not","shouldn't":"should not",
    "it's":"it is","i'm":"i am","i've":"i have","i'll":"i will",
    "i'd":"i would","you're":"you are","you've":"you have",
    "you'll":"you will","you'd":"you would","he's":"he is",
    "she's":"she is","we're":"we are","we've":"we have",
    "we'll":"we will","we'd":"we would","they're":"they are",
    "they've":"they have","they'll":"they will","they'd":"they would",
    "that's":"that is","there's":"there is","who's":"who is",
    "what's":"what is","how's":"how is","let's":"let us",
    "could've":"could have","would've":"would have",
    "should've":"should have","must've":"must have",
}

# ── Keyword signals to re-derive rating & sentiment ───────────
# We look at the raw review_text (original English) for signals
POSITIVE_SIGNALS = [
    "loved", "love", "excellent", "amazing", "fantastic", "brilliant",
    "outstanding", "wonderful", "masterpiece", "highly recommend",
    "must read", "must-read", "best book", "great book", "thoroughly enjoyed",
    "beautifully written", "couldn't put it down", "could not put it down",
    "5 stars", "five stars", "favourite", "favorite", "inspiring",
    "changed my life", "life changing", "superb", "perfect",
]
NEGATIVE_SIGNALS = [
    "disappointed", "disappointing", "waste", "boring", "overrated",
    "terrible", "awful", "not worth", "bad book", "poorly written",
    "didn't enjoy", "did not enjoy", "hated", "hate", "would not recommend",
    "1 star", "one star", "2 stars", "two stars", "gave up",
    "couldn't finish", "could not finish", "not for me", "skip this",
    "rehash", "repetitive", "fluff",
]


def infer_sentiment_rating(raw_text: str):
    """
    Returns (rating: int, sentiment: str, recommendation: str)
    based on keyword signals in the original review text.
    """
    text_lower = raw_text.lower()

    pos_hits = sum(1 for s in POSITIVE_SIGNALS if s in text_lower)
    neg_hits = sum(1 for s in NEGATIVE_SIGNALS if s in text_lower)

    if pos_hits > neg_hits:
        return 5, "Positive", "Yes"
    elif neg_hits > pos_hits:
        return 2, "Negative", "No"
    else:
        return 3, "Neutral", "Maybe"


# ── Text cleaning helpers ─────────────────────────────────────

def expand_contractions(text: str) -> str:
    for c, e in CONTRACTIONS.items():
        text = re.sub(r"\b" + re.escape(c) + r"\b", e, text, flags=re.IGNORECASE)
    return text


def clean_text(text: str, lemmatizer: WordNetLemmatizer) -> str:
    """Clean a review string. Stopwords kept for natural generation."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = re.sub(r"<[^>]+>", " ", text)            # strip HTML
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # strip URLs
    text = text.lower()
    text = expand_contractions(text)
    text = re.sub(r"[^a-z0-9 .,!?']", " ", text)   # keep basic punctuation
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [lemmatizer.lemmatize(t, pos="v") for t in text.split()]
    return " ".join(tokens)


def build_prefix(row: pd.Series) -> str:
    """
    Context prefix injected before every training review.
    Format: books <sentiment> <rating>stars <recommendation> <book_name>
    Example: books positive 5stars yes atomic habits
    """
    sentiment      = str(row["sentiment"]).lower()
    rating         = str(row["rating"])
    recommendation = str(row["recommendation"]).lower()
    item_name      = re.sub(r"\s+", " ",
                        re.sub(r"[^a-z0-9 ]", " ",
                            str(row["item_name"]).lower())).strip()
    # Truncate long book names to 8 words
    item_name = " ".join(item_name.split()[:8])
    return f"books {sentiment} {rating}stars {recommendation} {item_name}"


# ── Main pipeline ─────────────────────────────────────────────

def preprocess(input_path: str = COMBINED_CSV,
               output_path: str = CLEANED_CSV) -> pd.DataFrame:

    print("=" * 58)
    print("  BOOK REVIEW PREPROCESSOR  (v2)")
    print("=" * 58)

    # 1. Load
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Not found: {input_path}\nRun data_collection.py first.")

    df = pd.read_csv(input_path)
    print(f"\n✔  Loaded   : {len(df):,} rows")

    # Keep only Books (already all Books, but defensive)
    df = df[df["category"].str.lower() == "books"].copy()
    print(f"   Books    : {len(df):,} rows")

    # 2. Drop empty reviews
    df = df[df["review_text"].notna() & (df["review_text"].str.strip() != "")]

    # 3. Re-derive rating / sentiment / recommendation from raw text
    print("\n   Re-deriving ratings & sentiments from review text …")
    derived = df["review_text"].apply(infer_sentiment_rating)
    df["rating"]         = derived.apply(lambda x: x[0])
    df["sentiment"]      = derived.apply(lambda x: x[1])
    df["recommendation"] = derived.apply(lambda x: x[2])

    print(f"   Sentiments : {df['sentiment'].value_counts().to_dict()}")
    print(f"   Ratings    : {df['rating'].value_counts().sort_index().to_dict()}")
    print(f"   Recommend  : {df['recommendation'].value_counts().to_dict()}")

    # 4. Clean review text
    print("\n   Cleaning review text …")
    lemmatizer = WordNetLemmatizer()
    df["cleaned_review"] = df["review_text"].apply(
        lambda t: clean_text(t, lemmatizer)
    )

    # Truncate to first MAX_REVIEW_WORDS words
    df["cleaned_review"] = df["cleaned_review"].apply(
        lambda t: " ".join(t.split()[:MAX_REVIEW_WORDS])
    )

    # Drop too-short rows (< 15 words after truncation)
    before = len(df)
    df = df[df["cleaned_review"].str.split().str.len() >= 15]
    print(f"   Kept       : {len(df):,} rows  (dropped {before - len(df)} too-short)")

    # 5. Build context_prefix and training_text
    print("\n   Building context prefixes …")
    df["context_prefix"] = df.apply(build_prefix, axis=1)
    df["training_text"]  = df["context_prefix"] + " " + df["cleaned_review"]

    # 6. Show sample
    print("\n── Sample row ──────────────────────────────────────────")
    s = df.iloc[0]
    print(f"   Prefix  : {s['context_prefix']}")
    print(f"   Review  : {s['cleaned_review'][:100]} …")
    print(f"   Words   : {len(s['cleaned_review'].split())}")

    # Show balance across sentiments
    print("\n── Sentiment balance ───────────────────────────────────")
    for sent, cnt in df["sentiment"].value_counts().items():
        bar = "█" * (cnt // 5)
        print(f"   {sent:<10} {cnt:>4}  {bar}")

    # 7. Save
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    # Save only the columns needed downstream
    out_cols = [
        "source", "category", "item_name", "rating",
        "sentiment", "recommendation",
        "cleaned_review", "context_prefix", "training_text",
    ]
    df[out_cols].to_csv(output_path, index=False)
    print(f"\n✔  Saved    : {len(df):,} rows → {output_path}")
    print("=" * 58)
    return df


if __name__ == "__main__":
    df = preprocess()
    print(f"\nTotal training rows : {len(df):,}")
    print(f"Unique books        : {df['item_name'].nunique()}")
    print(f"Avg review length   : {df['cleaned_review'].str.split().str.len().mean():.0f} words")
    print("\nNext step → run: python tokenize_sequences.py")