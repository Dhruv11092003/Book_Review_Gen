"""
synthetic_generator.py  — Book Review Generator edition
─────────────────────────────────────────────────────────────
Generates template-based synthetic book reviews to supplement
the 749 real Goodreads reviews.

Why synthetic data?
  - Real data has only 107 Negative reviews (vs 367 Positive)
  - Only 29 unique books → model overfits to those titles
  - Synthetic reviews introduce wider vocabulary and tone variety

Strategy:
  - 3 sentiment tiers: Positive / Neutral / Negative
  - Each tier has 30+ sentence templates with {placeholders}
  - Placeholders filled from curated vocabulary lists
  - 200 reviews per sentiment = 600 synthetic rows
  - Combined with real data → ~1,350 total training rows

Output: data/processed/cleaned_reviews.csv  (real + synthetic)

Run:
    python synthetic_generator.py
─────────────────────────────────────────────────────────────
"""

import os
import re
import random
import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from config import CLEANED_CSV, PROCESSED_DIR

random.seed(42)

# ── NLTK ──────────────────────────────────────────────────────
for pkg in ["wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

lemmatizer = WordNetLemmatizer()

# ─────────────────────────────────────────────────────────────
#  VOCABULARY POOLS
# ─────────────────────────────────────────────────────────────

BOOK_TITLES = [
    "the midnight library", "where the crawdads sing", "project hail mary",
    "the four winds", "klara and the sun", "the vanishing half",
    "a gentleman in moscow", "normal people", "the night circus",
    "the secret history", "circe", "the goldfinch", "little fires everywhere",
    "station eleven", "the handmaid's tale", "to kill a mockingbird",
    "one hundred years of solitude", "the old man and the sea",
    "brave new world", "1984", "fahrenheit 451", "animal farm",
    "the catcher in the rye", "of mice and men", "the grapes of wrath",
    "crime and punishment", "anna karenina", "war and peace",
    "the brothers karamazov", "don quixote", "les miserables",
    "gone with the wind", "wuthering heights", "jane eyre",
    "sense and sensibility", "emma", "northanger abbey",
    "the picture of dorian gray", "heart of darkness", "the stranger",
    "nausea", "siddhartha", "the trial", "metamorphosis",
    "never let me go", "remains of the day", "the buried giant",
    "pachinko", "the overstory", "a fine balance",
    "the shadow of the wind", "the name of the rose",
    "the historian", "jonathan strange and mr norrell",
    "the pillars of the earth", "ken follett", "shogun",
    "the winds of war", "pillars of the earth",
    "thinking fast and slow", "sapiens", "homo deus",
    "educated", "becoming", "the glass castle",
    "born a crime", "when breath becomes air",
    "the immortal life of henrietta lacks",
    "just mercy", "between the world and me",
    "the body keeps the score", "man search for meaning",
    "atomic habits", "deep work", "essentialism",
    "the lean startup", "zero to one", "good to great",
    "outliers", "the tipping point", "blink", "freakonomics",
]

AUTHORS = [
    "the author", "the writer", "james clear", "malcolm gladwell",
    "haruki murakami", "toni morrison", "gabriel garcia marquez",
    "chimamanda ngozi adichie", "colson whitehead", "kazuo ishiguro",
    "donna tartt", "elena ferrante", "sally rooney", "zadie smith",
]

GENRES = [
    "self help", "literary fiction", "historical fiction", "fantasy",
    "science fiction", "memoir", "biography", "thriller", "mystery",
    "classic literature", "contemporary fiction", "non fiction",
    "philosophy", "psychology", "business", "personal development",
]

# ─────────────────────────────────────────────────────────────
#  SENTENCE TEMPLATES BY SENTIMENT
# ─────────────────────────────────────────────────────────────

POSITIVE_TEMPLATES = [
    "this book be absolutely wonderful and i love every single page of it.",
    "i could not put this book down from the moment i start read it.",
    "{book} be one of the best book i have read in a long time.",
    "the write be beautiful and the story be deeply move.",
    "i highly recommend this book to anyone who love {genre}.",
    "this be a masterpiece of {genre} that deserve every praise it receive.",
    "the character be so well develop that i feel like i know them personally.",
    "i finish this book in two day because i simply cannot stop read.",
    "this book change the way i think about {topic} and i be grateful for it.",
    "{book} be an absolute joy to read from begin to end.",
    "i give this book five star without any hesitation.",
    "the story be compel and the write be simply outstanding.",
    "every chapter leave me want more, a truly captivate read.",
    "this be exactly the kind of book that remind you why you love read.",
    "the author do an exceptional job of bring the story to life.",
    "i already recommend this book to all my friend and family.",
    "this book exceed my expectation in every possible way.",
    "the plot be clever and the pace be perfect throughout.",
    "read this book be an unforgettable experience that i will cherish.",
    "i can honestly say this be one of the most inspire book i have read.",
    "the message of this book be powerful and deeply relevant today.",
    "a beautifully craft story that stay with you long after you finish.",
    "this book be a must read for anyone interest in {genre}.",
    "i be completely absorb in this story from the very first page.",
    "the writing style be elegant and the narrative be beautifully structure.",
    "few book have move me as deeply as this one do.",
    "this book open my eye to many new idea and perspective.",
    "i return to this book again and again for inspiration.",
    "the author ability to connect with the reader be truly remarkable.",
    "an absolutely brilliant book that i will read again someday.",
]

NEUTRAL_TEMPLATES = [
    "this book be decent but not quite what i expect.",
    "there be some good idea here but also several weak point.",
    "{book} have an interesting premise that be not fully explore.",
    "i enjoy some part of this book but find other section drag.",
    "the writing be solid but the story feel a little predictable.",
    "this be a fine read for fan of {genre} but nothing extraordinary.",
    "i finish this book feel somewhat satisfy but not overly impress.",
    "the first half be strong but the book lose momentum toward the end.",
    "some chapter be excellent while other feel like unnecessary filler.",
    "the concept be intriguing but the execution be only average.",
    "i have mix feeling about this book after finish it.",
    "the author write well enough but the story not fully engage me.",
    "this book be worth read once but i will likely not return to it.",
    "there be a few genuinely insight moment but also some repetition.",
    "i be neither disappoint nor impress by this read overall.",
    "the middle section slow down considerably but the ending redeem it.",
    "this be a competent book that do not stand out from similar work.",
    "i appreciate the effort but feel the book promise more than it deliver.",
    "the character be likable enough but lack real depth.",
    "a reasonable read for what it be but not a memorable experience.",
    "the book raise interesting question but do not fully answer them.",
    "i enjoy the premise more than the execution of this book.",
    "readable and informative but not particularly groundbreaking.",
    "the book be a solid introduction to {genre} for new reader.",
    "i would rate this a three out of five, nothing more nothing less.",
    "some section resonate deeply while others feel out of place.",
    "the author make fair point but argue them in a somewhat repetitive way.",
    "overall a satisfactory read, though i wish it go deeper on some topic.",
    "this book fill a few afternoon nicely without leave a lasting impression.",
    "a middle of the road book that be pleasant but not essential read.",
]

NEGATIVE_TEMPLATES = [
    "i be very disappoint with this book and do not recommend it.",
    "this book be boring and i struggle to finish it.",
    "{book} fail to live up to the hype that surround it.",
    "i find the writing style repetitive and difficult to enjoy.",
    "the story drag terribly and nothing of interest seem to happen.",
    "i give up halfway through because the book simply bore me.",
    "this be a massive disappointment compare to what i expect.",
    "the character be flat and i never feel invest in their journey.",
    "i can not understand why this book receive such positive review.",
    "the plot be weak and feel like it have be write without care.",
    "i find this book to be overrate and not worth the time.",
    "the author spend too much time on unnecessary detail and filler.",
    "i feel mislead by the description, the actual book be very different.",
    "this book add nothing new to the {genre} genre.",
    "i rarely dislike a book this strongly but this be an exception.",
    "the first chapter be promising but the rest be a real letdown.",
    "the message become preach and repetitive very quickly.",
    "i lose interest by page fifty and force myself to finish.",
    "the pacing be terrible and the narrative never find its rhythm.",
    "this be easily the most disappoint read i have have in years.",
    "the book feel like it need far more editing and revision.",
    "i find the main character completely unlikable and irritate.",
    "avoid this book if you want your time to be well spend.",
    "there be some potential here but it be completely waste.",
    "i struggle with every chapter and feel no reward for persist.",
    "the second half of the book collapse entirely and go nowhere.",
    "the topic be interest but the author handle it poorly.",
    "i regret spend time on this book when better option exist.",
    "the conclusion be unsatisfy and leave too many question unresolved.",
    "a tedious read that i would not recommend to any reader.",
]

TOPICS = [
    "productivity", "habit formation", "leadership", "creativity",
    "human behavior", "history", "science", "technology", "philosophy",
    "relationships", "identity", "resilience", "success", "learning",
    "storytelling", "culture", "society", "the human condition",
]

# ─────────────────────────────────────────────────────────────
#  REVIEW BUILDER
# ─────────────────────────────────────────────────────────────

def fill_template(template: str) -> str:
    """Fill {placeholders} in a template string."""
    text = template
    text = text.replace("{book}",   random.choice(BOOK_TITLES))
    text = text.replace("{genre}",  random.choice(GENRES))
    text = text.replace("{author}", random.choice(AUTHORS))
    text = text.replace("{topic}",  random.choice(TOPICS))
    return text


def lemmatize_text(text: str) -> str:
    """Light lemmatization to match preprocess.py output style."""
    tokens = text.lower().split()
    return " ".join(lemmatizer.lemmatize(t, pos="v") for t in tokens)


def build_review(sentiment: str, n_sentences: int = 3) -> str:
    """
    Build a multi-sentence synthetic review for a given sentiment.
    Uses 3 randomly selected templates per review so each review
    is unique and varied.
    """
    if sentiment == "Positive":
        pool = POSITIVE_TEMPLATES
        rating = 5
        recommendation = "Yes"
    elif sentiment == "Negative":
        pool = NEGATIVE_TEMPLATES
        rating = 2
        recommendation = "No"
    else:
        pool = NEUTRAL_TEMPLATES
        rating = 3
        recommendation = "Maybe"

    # Pick n_sentences distinct templates
    chosen = random.sample(pool, min(n_sentences, len(pool)))
    sentences = [fill_template(t) for t in chosen]
    review = " ".join(sentences)
    return lemmatize_text(review), rating, recommendation


def build_prefix(sentiment: str, rating: int,
                 recommendation: str, book_title: str) -> str:
    """Build context_prefix matching preprocess.py format."""
    name = re.sub(r"[^a-z0-9 ]", " ", book_title.lower())
    name = " ".join(name.split()[:8])
    return f"books {sentiment.lower()} {rating}stars {recommendation.lower()} {name}"


# ─────────────────────────────────────────────────────────────
#  MAIN GENERATOR
# ─────────────────────────────────────────────────────────────

def generate_synthetic(n_per_sentiment: int = 200) -> pd.DataFrame:
    """
    Generate n_per_sentiment reviews for each of the 3 sentiments.
    Returns a DataFrame matching the cleaned_reviews.csv schema.
    """
    rows = []

    for sentiment in ["Positive", "Neutral", "Negative"]:
        print(f"   Generating {n_per_sentiment} {sentiment} reviews …")
        for _ in range(n_per_sentiment):
            book = random.choice(BOOK_TITLES)
            review, rating, recommendation = build_review(
                sentiment,
                n_sentences=random.randint(2, 4)   # 2–4 sentences per review
            )
            prefix = build_prefix(sentiment, rating, recommendation, book)
            rows.append({
                "source":         "synthetic",
                "category":       "Books",
                "item_name":      book,
                "rating":         rating,
                "sentiment":      sentiment,
                "recommendation": recommendation,
                "cleaned_review": review,
                "context_prefix": prefix,
                "training_text":  prefix + " " + review,
            })

    return pd.DataFrame(rows)


def merge_and_save(real_csv: str = CLEANED_CSV,
                   n_per_sentiment: int = 200) -> pd.DataFrame:
    """
    Load real cleaned reviews, append synthetic ones, shuffle,
    and overwrite cleaned_reviews.csv.
    """
    print("=" * 58)
    print("  SYNTHETIC REVIEW GENERATOR  — Books")
    print("=" * 58)

    # Load real data
    if not os.path.exists(real_csv):
        raise FileNotFoundError(
            f"Real data not found: {real_csv}\n"
            "Run preprocess.py first."
        )
    real_df = pd.read_csv(real_csv)
    print(f"\n✔  Real reviews    : {len(real_df):,} rows")
    print(f"   Sentiment split : {real_df['sentiment'].value_counts().to_dict()}")

    # Generate synthetic
    print()
    synth_df = generate_synthetic(n_per_sentiment)
    print(f"\n✔  Synthetic rows  : {len(synth_df):,}")

    # Merge
    combined = pd.concat([real_df, synth_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    # Stats
    print(f"\n── Final dataset ───────────────────────────────────────")
    print(f"   Total rows      : {len(combined):,}")
    print(f"   Unique books    : {combined['item_name'].nunique()}")
    print(f"   Sentiment split : {combined['sentiment'].value_counts().to_dict()}")
    print(f"   Rating split    : {combined['rating'].value_counts().sort_index().to_dict()}")
    print(f"   Avg review len  : {combined['cleaned_review'].str.split().str.len().mean():.0f} words")

    for sent, cnt in combined["sentiment"].value_counts().items():
        bar = "█" * (cnt // 10)
        print(f"   {sent:<10} {cnt:>4}  {bar}")

    # Save (overwrites cleaned_reviews.csv)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    combined.to_csv(real_csv, index=False)
    print(f"\n✔  Saved → {real_csv}")
    print("=" * 58)

    return combined


if __name__ == "__main__":
    df = merge_and_save(n_per_sentiment=200)
    print(f"\nSample synthetic training_text:")
    synth_sample = df[df["source"] == "synthetic"].sample(3, random_state=1)
    for _, row in synth_sample.iterrows():
        print(f"\n  [{row['sentiment']}]")
        print(f"  {row['training_text'][:180]}")
    print("\nNext step → run: python tokenize_sequences.py")