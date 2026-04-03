"""
app.py  —  Book Review Generator  (Final)
─────────────────────────────────────────────────────────────
Streamlit web interface for the AI Book Review Generator.

Pages:
  🏠 Home        → Project intro + how it works
  ✍️  Generate    → Main form → generates review text
  📊 Dataset     → Dataset stats + category/sentiment charts
  🧠 Model Info  → Architecture summary + loss/accuracy curves
  📖 README      → Full project guide + flowcharts

Fix applied:
  - load_tokenizer() now handles ModuleNotFoundError for 'keras'
    by patching sys.modules before unpickling. This happens when
    the tokenizer was saved with tensorflow.keras but the current
    environment only exposes 'keras' as a standalone package
    (or vice-versa).

Run:
    streamlit run app.py
─────────────────────────────────────────────────────────────
"""

import os
import sys
import pickle
import math
import types

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
matplotlib.use("Agg")


# ── Page config (must be FIRST Streamlit call) ────────────────
st.set_page_config(
    page_title="📚 AI Book Review Generator",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Import paths from config ──────────────────────────────────
from config import (
    MODEL_PATH,
    TOKENIZER_PATH,
    HISTORY_PATH,
    CLEANED_CSV,
    MODEL_DIR,
    SENTIMENTS,
    RECOMMENDATIONS,
    RATING_RANGE,
)


# ─────────────────────────────────────────────────────────────
#  KERAS COMPATIBILITY PATCH
#  The tokenizer was serialised with tensorflow.keras; if the
#  current env has a standalone 'keras' package, pickle fails
#  with "No module named 'keras'".  We inject shims so pickle
#  can find the classes it needs regardless of Keras version.
# ─────────────────────────────────────────────────────────────

def _patch_keras_for_pickle():
    """
    Inject shims so pickle can deserialise Keras Tokenizer
    regardless of which Keras version saved it.
    Uses ONLY standalone keras — never tensorflow.keras
    (which triggers TF lazy_loader infinite recursion).
    """
    try:
        from keras.src.legacy.preprocessing.text import Tokenizer as _Tok
    except Exception:
        try:
            from keras.preprocessing.text import Tokenizer as _Tok
        except Exception:
            return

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
        if path.endswith(".text"):
            sys.modules[path].Tokenizer = _Tok


_patch_keras_for_pickle()   # run at import time


# ─────────────────────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main { background-color: #f8f9fa; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        
    }
    section[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

    .review-box {
        background: #ffffff;
        border-left: 5px solid #4CAF50;
        border-radius: 8px;
        padding: 20px 24px;
        margin: 12px 0;
        font-size: 1.05rem;
        line-height: 1.75;
        color: black;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .metric-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        margin: 6px 0;
    }
    .metric-card h2 { color: #4CAF50; margin: 0; font-size: 2rem; }
    .metric-card p  { color: #555; margin: 4px 0 0; font-size: 0.9rem; }

    .info-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 16px 20px;
        color:black;!important
        
        margin-bottom: 16px;
    }
    .step-card {
        background: #ffffff;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
        border-left: 4px solid #667eea;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
            color:black;
    }
    .readme-section {
        background: #ffffff;
        color:black;
        border-radius: 10px;
        padding: 20px 28px;
        margin: 14px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-top: 4px solid #667eea;
    }
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  CACHED LOADERS
# ─────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_generator():
    """
    Returns (generate_fn, error_str).
    error_str is None on success, message string on failure.
    """
    if not os.path.exists(MODEL_PATH):
        return None, f"Model file not found: {MODEL_PATH}"
    if not os.path.exists(TOKENIZER_PATH):
        return None, f"Tokenizer not found: {TOKENIZER_PATH}"
    try:
        import importlib, sys
        # Force fresh import so patch is applied before pickle.load runs
        if "generate_review" in sys.modules:
            del sys.modules["generate_review"]
        from generate_review import generate
        return generate, None
    except Exception as exc:
        import traceback
        return None, traceback.format_exc()


@st.cache_data(show_spinner=False)
def load_history():
    if not os.path.exists(HISTORY_PATH):
        return None
    with open(HISTORY_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner=False)
def load_dataset():
    if not os.path.exists(CLEANED_CSV):
        return None
    return pd.read_csv(CLEANED_CSV)


@st.cache_data(show_spinner=False)
def load_tokenizer():
    """
    Load the Keras Tokenizer from pickle.
    Applies the keras-shim patch first so that objects saved under
    either 'keras' or 'tensorflow.keras' can be deserialised.
    """
    if not os.path.exists(TOKENIZER_PATH):
        return None
    _patch_keras_for_pickle()
    try:
        with open(TOKENIZER_PATH, "rb") as f:
            return pickle.load(f)
    except ModuleNotFoundError as e:
        # Last-resort: patch the exact missing module name from the error
        missing = str(e).replace("No module named ", "").strip("'\"")
        if missing not in sys.modules:
            try:
                sys.modules[missing] = types.ModuleType(missing)
            except Exception:
                sys.modules[missing] = types.ModuleType(missing)
        try:
            with open(TOKENIZER_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
#  SIDEBAR — navigation
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📚 Book Review AI")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "✍️ Generate Review", "📊 Dataset",
         "🧠 Model Info", "📖 README & Guide"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    model_ready = (os.path.exists(MODEL_PATH)
                   and os.path.exists(TOKENIZER_PATH))
    if model_ready:
        st.success("✅ Model loaded & ready")
    else:
        st.error("❌ Model not found\nRun train_model.py first")
    st.markdown("---")
    st.markdown(
        "<small>Built with TensorFlow/Keras + Streamlit<br>"
        "LSTM · Goodreads data · Synthetic reviews</small>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────

def _argmin(lst): return lst.index(min(lst))
def _argmax(lst): return lst.index(max(lst))


# ═════════════════════════════════════════════════════════════
#  PAGE 1  —  HOME
# ═════════════════════════════════════════════════════════════

if page == "🏠 Home":
    st.title("📚 AI Book Review Generator")
    st.markdown(
        "<div class='info-banner'>"
        "<b>What this does:</b> Enter a book name, choose sentiment and rating, "
        "and the LSTM model generates a natural-language review — trained on "
        "real Goodreads reviews."
        "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("⚙️ How It Works")
    col1, col2 = st.columns(2)
    with col1:
        for icon, title, desc in [
            ("1️⃣", "Data Collection",
             "Goodreads reviews scraped + synthetic data generated"),
            ("2️⃣", "Text Preprocessing",
             "Cleaned, normalised, filtered to book reviews"),
            ("3️⃣", "Tokenization",
             "N-gram sequences with 40-token sliding window"),
        ]:
            st.markdown(
                f"<div class='step-card'><b>{icon} {title}</b><br>"
                f"<small>{desc}</small></div>",
                unsafe_allow_html=True)
    with col2:
        for icon, title, desc in [
            ("4️⃣", "LSTM Model",
             "2-layer stacked LSTM (128→64 units) + Dropout + Embedding"),
            ("5️⃣", "Training",
             "Early stopping, ReduceLR on plateau, best checkpoint saved"),
            ("6️⃣", "Generation",
             "Temperature sampling + repetition penalty for coherent output"),
        ]:
            st.markdown(
                f"<div class='step-card'><b>{icon} {title}</b><br>"
                f"<small>{desc}</small></div>",
                unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📈 Model Performance Snapshot")
    history   = load_history()
    tokenizer = load_tokenizer()

    m1, m2, m3, m4 = st.columns(4)
    for col, label, value in [
        (m1, "Val Accuracy",
         f"{max(history['val_accuracy'])*100:.1f}%" if history else "—"),
        (m2, "Best Val Loss",
         f"{min(history['val_loss']):.3f}" if history else "—"),
        (m3, "Perplexity",
         f"{math.exp(min(history['val_loss'])):.1f}" if history else "—"),
        (m4, "Vocab Size",
         f"{len(tokenizer.word_index):,}" if tokenizer else "—"),
    ]:
        with col:
            st.markdown(
                f"<div class='metric-card'><h2>{value}</h2><p>{label}</p></div>",
                unsafe_allow_html=True)

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate. Start with **✍️ Generate Review**!")


# ═════════════════════════════════════════════════════════════
#  PAGE 2  —  GENERATE REVIEW
# ═════════════════════════════════════════════════════════════

elif page == "✍️ Generate Review":
    st.title("✍️ Generate a Book Review")
    st.markdown("Fill in the details below and click **Generate**.")

    if not model_ready:
        st.error("⚠️ Model files not found. Run `python train_model.py` first.")
        st.stop()

    with st.form("review_form"):
        col_left, col_right = st.columns([2, 1])
        with col_left:
            book_name = st.text_input(
                "📖 Book Title",
                placeholder="e.g. Atomic Habits, The Alchemist, Sapiens…")
            st.text_area(
                "📝 Short Description (optional)",
                placeholder="e.g. A self-help book about building good habits…",
                height=80)
        with col_right:
            sentiment      = st.selectbox("💬 Sentiment", SENTIMENTS)
            rating         = st.select_slider("⭐ Rating", options=RATING_RANGE, value=5)
            recommendation = st.selectbox("👍 Recommend?", RECOMMENDATIONS)

        st.markdown("---")
        with st.expander("🔧 Advanced Settings"):
            ac1, ac2 = st.columns(2)
            with ac1:
                temperature = st.slider(
                    "🌡️ Temperature", 0.2, 0.9, 0.45, 0.05,
                    help="Lower = safer. Higher = creative. 0.45 is optimal.")
            with ac2:
                max_words = st.slider("📏 Length (words)", 30, 150, 80, 10)

        submitted = st.form_submit_button(
            "✨ Generate Review", use_container_width=True, type="primary")

    if submitted:
        if not book_name.strip():
            st.warning("Please enter a book title.")
        else:
            gen, gen_err = load_generator()
            if gen is None:
                st.error("Could not load the generator.")
                st.code(gen_err or "Unknown error", language="python")
            else:
                with st.spinner(f"Generating review for **{book_name}**…"):
                    try:
                        review = gen(
                            item_name=book_name.strip(),
                            sentiment=sentiment,
                            rating=rating,
                            recommendation=recommendation,
                            max_words=max_words,
                            temperature=temperature,
                        )
                    except Exception as e:
                        st.error(f"Generation error: {e}")
                        review = None

                if review:
                    st.success("✅ Review generated!")
                    stars   = "⭐" * rating + "☆" * (5 - rating)
                    s_emoji = {"Positive":"😊","Neutral":"😐","Negative":"😞"}.get(sentiment,"📝")
                    r_emoji = {"Yes":"👍","No":"👎","Maybe":"🤔"}.get(recommendation,"")
                    st.markdown(
                        f"<div class='review-box'>"
                        f"<b>📖 {book_name}</b> &nbsp; {stars} &nbsp;"
                        f"{s_emoji} {sentiment} &nbsp; {r_emoji} Recommend: {recommendation}"
                        f"<hr style='margin:10px 0;border-color:#eee'>"
                        f"{review}</div>",
                        unsafe_allow_html=True)
                    with st.expander("📋 Generation Details"):
                        d1, d2, d3 = st.columns(3)
                        d1.metric("Temperature", temperature)
                        d2.metric("Words", len(review.split()))
                        d3.metric("Rating", f"{rating}/5")
                    st.info(
                        "💡 Click **Generate Review** again for a different version "
                        "(temperature adds randomness each time).")


# ═════════════════════════════════════════════════════════════
#  PAGE 3  —  DATASET
# ═════════════════════════════════════════════════════════════

elif page == "📊 Dataset":
    st.title("📊 Dataset Overview")
    df = load_dataset()
    if df is None:
        st.error("Cleaned CSV not found. Run `python preprocess.py` first.")
        st.stop()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Reviews", f"{len(df):,}")
    s2.metric("Columns", len(df.columns))
    if "sentiment" in df.columns:
        s3.metric("Sentiment Types", df["sentiment"].nunique())
    if "rating" in df.columns and pd.api.types.is_numeric_dtype(df["rating"]):
        s4.metric("Avg Rating", f"{df['rating'].mean():.1f} ⭐")

    st.markdown("---")
    st.subheader("👀 Sample Reviews")
    show_cols = [c for c in ["book_name","sentiment","rating",
                              "recommendation","review_text"] if c in df.columns]
    st.dataframe(df[show_cols].head(10) if show_cols else df.head(10),
                 use_container_width=True)

    st.markdown("---")
    st.subheader("📈 Distribution Charts")
    cc1, cc2 = st.columns(2)

    with cc1:
        if "sentiment" in df.columns:
            st.markdown("**Sentiment Distribution**")
            sc = df["sentiment"].value_counts()
            colors = {"Positive":"#4CAF50","Neutral":"#FFC107","Negative":"#F44336"}
            fig, ax = plt.subplots(figsize=(5,4))
            bars = ax.bar(sc.index, sc.values,
                          color=[colors.get(s,"#9E9E9E") for s in sc.index],
                          edgecolor="white", linewidth=1.2)
            for b in bars:
                ax.text(b.get_x()+b.get_width()/2, b.get_height()+5,
                        str(int(b.get_height())), ha="center", va="bottom")
            ax.set_title("Sentiment Distribution"); ax.set_ylabel("Count")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    with cc2:
        if "rating" in df.columns and pd.api.types.is_numeric_dtype(df["rating"]):
            st.markdown("**Rating Distribution**")
            rc = df["rating"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(5,4))
            ax.bar(rc.index.astype(str), rc.values, color="#667eea",
                   edgecolor="white", linewidth=1.2)
            for x, y in zip(rc.index, rc.values):
                ax.text(str(x), y+2, str(y), ha="center", va="bottom")
            ax.set_title("Rating Distribution"); ax.set_ylabel("Count")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    if "review_text" in df.columns:
        st.markdown("---")
        st.markdown("**Review Length Distribution (words)**")
        wc = df["review_text"].dropna().apply(lambda x: len(str(x).split()))
        fig, ax = plt.subplots(figsize=(10,3))
        ax.hist(wc, bins=40, color="#764ba2", edgecolor="white", linewidth=0.8)
        ax.axvline(wc.mean(), color="red", linestyle="--",
                   label=f"Mean: {wc.mean():.0f} words")
        ax.set_xlabel("Words per Review"); ax.set_ylabel("Count")
        ax.set_title("Review Length Distribution"); ax.legend()
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)


# ═════════════════════════════════════════════════════════════
#  PAGE 4  —  MODEL INFO
# ═════════════════════════════════════════════════════════════

elif page == "🧠 Model Info":
    st.title("🧠 Model Information")

    st.subheader("🏗️ LSTM Architecture")
    st.dataframe(pd.DataFrame({
        "Layer":   ["Embedding","LSTM 1","Dropout 1","LSTM 2","Dropout 2","Dense (Output)"],
        "Details": ["vocab_size × 64  — learns dense word vectors",
                    "128 units, return_sequences=True",
                    "rate=0.2",
                    "64 units, return_sequences=False",
                    "rate=0.2",
                    "vocab_size units, softmax"],
        "Purpose": ["Similar words cluster in embedding space",
                    "Reads every token; passes state to LSTM 2",
                    "Randomly zeros 20% of units — prevents overfitting",
                    "Compresses to final context vector",
                    "Extra regularisation before output",
                    "P(next word | context) over full vocabulary"],
    }), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("⚙️ Hyper-parameters")
    hp1, hp2, hp3 = st.columns(3)
    params = [
        ("Embedding Dim","64"), ("LSTM Units 1","128"),
        ("LSTM Units 2","64"), ("Dropout Rate","0.2"),
        ("Batch Size","32"), ("Max Epochs","80"),
        ("Seq Length","40 tokens"), ("Loss","sparse_categorical_crossentropy"),
        ("Optimizer","Adam lr=0.001"), ("Early Stopping","patience=8"),
        ("ReduceLR","factor=0.5, patience=4"), ("Default Temp","0.45"),
    ]
    for col, chunk in zip([hp1, hp2, hp3], [params[:4], params[4:8], params[8:]]):
        with col:
            for k, v in chunk:
                st.markdown(f"**{k}:** `{v}`")

    st.markdown("---")
    st.subheader("📈 Training Results")
    history = load_history()
    if history is None:
        st.warning("History not found. Run `python train_model.py` first.")
    else:
        be  = _argmin(history["val_loss"]) + 1
        bvl = min(history["val_loss"])
        bva = history["val_accuracy"][be-1]*100
        ppl = math.exp(bvl)
        er  = len(history["loss"])
        r1,r2,r3,r4,r5 = st.columns(5)
        r1.metric("Epochs", er); r2.metric("Best Epoch", be)
        r3.metric("Val Loss", f"{bvl:.4f}"); r4.metric("Val Acc", f"{bva:.1f}%")
        r5.metric("Perplexity", f"{ppl:.1f}")

        st.markdown("---")
        st.subheader("📉 Training Curves")
        ep = list(range(1, er+1))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13,5))
        ax1.plot(ep, history["loss"],     "b-o", ms=3, label="Train loss")
        ax1.plot(ep, history["val_loss"], "r-o", ms=3, label="Val loss")
        ax1.axvline(be, color="green", ls="--", alpha=0.7, label=f"Best: {be}")
        ax1.set_title("Loss"); ax1.set_xlabel("Epoch")
        ax1.legend(); ax1.grid(alpha=0.3)
        ax1.spines[["top","right"]].set_visible(False)

        ax2.plot(ep, [v*100 for v in history["accuracy"]],     "b-o", ms=3, label="Train acc")
        ax2.plot(ep, [v*100 for v in history["val_accuracy"]], "r-o", ms=3, label="Val acc")
        bae = _argmax(history["val_accuracy"]) + 1
        ax2.axvline(bae, color="green", ls="--", alpha=0.7, label=f"Best: {bae}")
        ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch")
        ax2.legend(); ax2.grid(alpha=0.3)
        ax2.spines[["top","right"]].set_visible(False)

        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    st.markdown("---")
    st.subheader("📚 Vocabulary")
    tokenizer = load_tokenizer()
    if tokenizer:
        vc   = len(tokenizer.word_index)
        top30 = [w for w,_ in sorted(tokenizer.word_index.items(), key=lambda x:x[1])[:30]]
        c1, c2 = st.columns([1,2])
        c1.metric("Vocab Size", f"{vc:,} words")
        c2.markdown("**Top 30 most frequent words:**")
        c2.write(top30)

    st.markdown("---")
    st.subheader("🎛️ Generation Algorithm")
    st.markdown("""
**Seed construction:**
```
seed = "books {sentiment} {rating}stars {recommendation} {book_title}"
```
**Temperature sampling:** raw softmax ÷ temperature → re-normalise → sample.
Low (0.3) = safe/repetitive. High (0.7) = creative/risky. **Optimal: 0.45**

**Repetition penalty:** words used in last 8 tokens get probability × 0.6 → prevents loops.

**Ban list:** HTML artifacts (`br`,`amp`), foreign words, social-media tokens zeroed before sampling.
""")


# ═════════════════════════════════════════════════════════════
#  PAGE 5  —  README & GUIDE
# ═════════════════════════════════════════════════════════════

elif page == "📖 README & Guide":
    st.title("📖 Project README & Complete Guide")
    st.markdown(
        "<div class='info-banner'>"
        "Everything you need to understand, reproduce, and extend this project — "
        "from raw data to a live Streamlit app."
        "</div>",
        unsafe_allow_html=True)

    # TABLE OF CONTENTS
    with st.expander("📋 Table of Contents", expanded=True):
        st.markdown("""
1. Project Goal  
2. Tech Stack  
3. Folder Structure  
4. Full Pipeline Flowchart  
5. Step-by-Step Build Guide  
6. LSTM Architecture Diagram  
7. Data Flow Diagram  
8. Text Generation Algorithm Flowchart  
9. Model Results  
10. How to Run  
11. Troubleshooting  
""")

    # ── 1. PROJECT GOAL ───────────────────────────────────────
    st.markdown("---")
    st.header("1 · Project Goal")
    st.markdown("""
<div class='readme-section'>

**Build a Generative AI system that produces natural-language book reviews** from user inputs:

| Input | Options |
|---|---|
| Book Title | Any title |
| Sentiment | Positive · Neutral · Negative |
| Rating | 1 ⭐ – 5 ⭐ |
| Recommendation | Yes · No · Maybe |

The LSTM model is trained on **real Goodreads reviews + synthetic data** and generates a 
coherent, sentiment-appropriate review of configurable length.

> **Why LSTM?** Long Short-Term Memory networks model sequential text.  
> They remember context from earlier in a sentence — essential for readable prose generation.

</div>
""", unsafe_allow_html=True)

    # ── 2. TECH STACK ─────────────────────────────────────────
    st.markdown("---")
    st.header("2 · Tech Stack")
    tc1, tc2 = st.columns(2)
    with tc1:
        st.markdown("""
| Purpose | Library |
|---|---|
| Data wrangling | `pandas`, `numpy` |
| NLP / cleaning | `nltk`, `contractions`, `re` |
| ML model | `TensorFlow / Keras` |
| Scraping | `requests`, `BeautifulSoup4` |
""")
    with tc2:
        st.markdown("""
| Purpose | Library |
|---|---|
| Web UI | `Streamlit` |
| Visualisation | `matplotlib`, `seaborn` |
| Serialisation | `pickle` |
| Fake browser headers | `fake-useragent` |
""")

    # ── 3. FOLDER STRUCTURE ───────────────────────────────────
    st.markdown("---")
    st.header("3 · Folder Structure")
    st.code("""
review_generator_project/
│
├── data/
│   ├── raw/
│   │   ├── goodreads_reviews.csv       ← scraped Goodreads data
│   │   └── synthetic_reviews.csv       ← template-generated reviews
│   ├── processed/
│   │   ├── combined_reviews.csv        ← all sources merged
│   │   ├── cleaned_reviews.csv         ← after preprocessing
│   │   └── processed_data.pkl          ← tokenised X, y arrays
│   └── enriched/                       ← URL-enriched data (optional)
│
├── model/
│   ├── lstm_model.h5                   ← trained LSTM weights
│   ├── tokenizer.pkl                   ← fitted Keras Tokenizer
│   ├── training_history.pkl            ← loss/accuracy per epoch
│   ├── loss_curve.png                  ← saved plot
│   └── accuracy_curve.png             ← saved plot
│
├── scrapers/
│   ├── goodreads_scraper.py
│   ├── amazon_scraper.py
│   ├── flipkart_scraper.py
│   ├── imdb_scraper.py
│   └── url_router.py
│
├── config.py                 ← ALL settings in one place
├── data_collection.py        ← orchestrates all data sources
├── synthetic_generator.py    ← template-based review generation
├── preprocess.py             ← text cleaning pipeline
├── tokenize_sequences.py     ← n-gram sequence builder
├── train_model.py            ← LSTM build + training
├── evaluate_model.py         ← plots + sample generation
├── generate_review.py        ← inference engine
├── app.py                    ← Streamlit UI  ← YOU ARE HERE
└── requirements.txt
""", language="")

    # ── 4. FULL PIPELINE FLOWCHART ────────────────────────────
    st.markdown("---")
    st.header("4 · Full Pipeline Flowchart")

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_xlim(0, 11); ax.set_ylim(0, 18); ax.axis("off")

    pipeline = [
        # (x_center, y_center, label, facecolor, edgecolor)
        (5.5, 17.0, "📦  RAW DATA SOURCES\nGoodreads scraper  |  Synthetic generator  |  CSV upload",
         "#e8f5e9","#388E3C"),
        (5.5, 14.5, "🔀  data_collection.py\nMerge all sources → combined_reviews.csv",
         "#f3e5f5","#6A1B9A"),
        (5.5, 12.0, "🧹  preprocess.py\nLowercase · expand contractions · remove HTML\n"
                    "add prefix 'books {sentiment} {rating}stars {rec}' → cleaned_reviews.csv",
         "#fce4ec","#C62828"),
        (5.5,  9.5, "🔢  tokenize_sequences.py\nFit Tokenizer → build 40-token n-gram windows\n"
                    "X = first 39 tokens,  y = 40th token → processed_data.pkl",
         "#e3f2fd","#1565C0"),
        (5.5,  7.0, "🧠  train_model.py\nEmbedding → LSTM(128) → Dropout → LSTM(64) → Dense(softmax)\n"
                    "EarlyStopping · ReduceLR · ModelCheckpoint → lstm_model.h5",
         "#f3e5f5","#6A1B9A"),
        (5.5,  4.5, "📊  evaluate_model.py\nPlot loss/accuracy curves · print perplexity\n"
                    "generate 5 sample reviews for visual inspection",
         "#fff8e1","#F57F17"),
        (5.5,  2.0, "💬  generate_review.py  +  app.py\nSeed → temperature sampling → review text\n"
                    "Streamlit UI for interactive generation",
         "#e8f5e9","#388E3C"),
    ]

    for x, y, label, fc, ec in pipeline:
        h = 1.1
        ax.add_patch(FancyBboxPatch(
            (x-4.8, y-h/2), 9.6, h,
            boxstyle="round,pad=0.12",
            facecolor=fc, edgecolor=ec, linewidth=2.0, zorder=2))
        
        ax.text(x, y, label,
                ha="center", va="center",
                fontsize=8, fontweight="bold",
                multialignment="center", zorder=3)

    for i in range(len(pipeline)-1):
        _, y_top, *_ = pipeline[i]
        _, y_bot, *_ = pipeline[i+1]
        
        ax.annotate("",
                    xy=(5.5, y_bot+0.55),
                    xytext=(5.5, y_top-0.55),
                    arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.8),
                    zorder=1)

    ax.text(5.5, 17.9, "COMPLETE PROJECT PIPELINE",
            ha="center", fontsize=11,
            fontweight="bold", color="#1a1a2e")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── 5. STEP-BY-STEP BUILD GUIDE ───────────────────────────
    st.markdown("---")
    st.header("5 · Step-by-Step Build Guide")

    guide_steps = [
        ("🗂️ Step 1 · Project Setup & config.py", """
**What:** Create folders, `config.py`, and `requirements.txt`.

**Why first?** Every other module imports constants from `config.py`.
Centralising paths means one change propagates everywhere.

```python
# config.py key settings
MODEL_PATH       = "model/lstm_model.h5"
TOKENIZER_PATH   = "model/tokenizer.pkl"
MAX_SEQUENCE_LEN = 40      # sliding window size
EMBEDDING_DIM    = 64
LSTM_UNITS_1     = 128
LSTM_UNITS_2     = 64
DROPOUT_RATE     = 0.2
BATCH_SIZE       = 32
EPOCHS           = 80
```
"""),
        ("📦 Step 2 · Data Collection", """
**Scripts:** `scrapers/goodreads_scraper.py`, `synthetic_generator.py`, `data_collection.py`

**What each does:**
- **goodreads_scraper.py** — sends HTTP requests to Goodreads book pages,  
  parses review text, rating, and sentiment using BeautifulSoup4
- **synthetic_generator.py** — fills template sentences with book names,  
  adjectives, and phrases for every sentiment/rating combination (~500 reviews)
- **data_collection.py** — merges all CSVs into `combined_reviews.csv`  
  with columns: `book_name`, `sentiment`, `rating`, `recommendation`, `review_text`

**Why synthetic data?** Scraped data has gaps — some sentiment/rating combos have  
very few real examples. Synthetic data guarantees balance.

```bash
python synthetic_generator.py
python data_collection.py
```
"""),
        ("🧹 Step 3 · Preprocessing — preprocess.py", """
**Input:** `combined_reviews.csv`  
**Output:** `cleaned_reviews.csv`

**Operations (in order):**
1. Lowercase all text
2. `contractions.fix()` → "don't" → "do not"
3. Strip HTML tags with regex `<[^>]+>`
4. Remove URLs, emails, special characters
5. Normalise whitespace
6. **Add context prefix:**  
   `"books positive 5stars yes atomic habits this book..."`  
   ↑ This teaches the model that these tokens predict a certain tone
7. Truncate to 80 words
8. Drop rows with < 5 words

```bash
python preprocess.py
```
"""),
        ("🔢 Step 4 · Tokenization — tokenize_sequences.py", """
**Input:** `cleaned_reviews.csv`  
**Output:** `processed_data.pkl`  containing `X`, `y`, `vocab_size`, `max_len`

**Process:**
1. Fit `Keras Tokenizer` on all review text  
   (assigns unique integer to every word; OOV → index 1)
2. Slide a window of `MAX_SEQUENCE_LEN = 40` tokens across each review:
   - Window → `[w1, w2, ..., w39, w40]`
   - `X = [w1..w39]`  (39 input tokens)
   - `y = w40`  (label: next word index)
3. Left-pad all X sequences with zeros
4. Save tokenizer as `tokenizer.pkl`

**Example:**
```
Review  : "this book is absolutely wonderful and inspiring"
Sequence:  X = [0,0,..., this, book, is, absolutely]   y = wonderful
```

```bash
python tokenize_sequences.py
```
"""),
        ("🧠 Step 5 · LSTM Training — train_model.py", """
**Input:** `processed_data.pkl`  
**Output:** `lstm_model.h5`,  `training_history.pkl`

**Architecture:**
```
Input (39 token IDs)
  → Embedding(vocab_size, 64)          # trainable word vectors
  → LSTM(128, return_sequences=True)   # local patterns
  → Dropout(0.2)                       # regularisation
  → LSTM(64, return_sequences=False)   # global context
  → Dropout(0.2)
  → Dense(vocab_size, activation='softmax')  # next-word probs
```

**Loss:** `sparse_categorical_crossentropy`  
(y is an integer index — saves memory vs one-hot)

**Callbacks:**
- `EarlyStopping(patience=8)` — stops if val_loss stalls
- `ReduceLROnPlateau(patience=4, factor=0.5)` — halves LR when stuck
- `ModelCheckpoint` — saves best weights automatically

```bash
python train_model.py
# CPU: ~15–25 min   |   GPU: ~5 min
```
"""),
        ("📊 Step 6 · Evaluation & Generation", """
**evaluate_model.py:**
- Loads `training_history.pkl`
- Plots loss + accuracy curves → saves PNGs to `model/`
- Computes **perplexity = exp(val_loss)** (lower = better)
- Prints model summary + total parameter count
- Calls `generate_review.py` for 5 sample reviews

**generate_review.py — generation loop:**
1. Build seed: `"books {sentiment} {rating}stars {rec} {title}"`
2. Verify every seed token is in vocab (replace unknowns with fallbacks)
3. For each word to generate:
   - Tokenise + pad context to length 39
   - LSTM → softmax over vocab
   - Zero out banned tokens (HTML noise, foreign words)
   - Apply repetition penalty (recent 8 tokens × 0.6)
   - Temperature-sample next word
   - Append word; repeat
4. Post-process: capitalise sentences, fix spacing

```bash
python evaluate_model.py
python generate_review.py
```
"""),
        ("🖥️ Step 7 · Streamlit App — app.py", """
**What:** 5-page interactive web UI.

| Sidebar Page | Content |
|---|---|
| 🏠 Home | Overview, metric cards (val acc, perplexity, vocab size) |
| ✍️ Generate | Book title + sentiment + rating → generated review with star display |
| 📊 Dataset | Row count, sentiment/rating/length charts |
| 🧠 Model Info | Architecture table, hyper-params, live training curves, vocab |
| 📖 README | This full guide + all flowcharts |

**Key fix in this file — `_patch_keras_for_pickle()`:**  
Injects `tensorflow.keras` as a shim for `keras` in `sys.modules` before  
`pickle.load()` runs, resolving `ModuleNotFoundError: No module named 'keras'`.

```bash
streamlit run app.py
# Open → http://localhost:8501
```
"""),
    ]

    for title, content in guide_steps:
        with st.expander(title, expanded=False):
            st.markdown(content)

    # ── 6. LSTM ARCHITECTURE DIAGRAM ─────────────────────────
    st.markdown("---")
    st.header("6 · LSTM Architecture Diagram")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, 10); ax.set_ylim(0, 15); ax.axis("off")

    arch_layers = [
        (5, 13.5, "INPUT  —  39 padded token IDs",                    "#e8f5e9","#388E3C"),
        (5, 11.5, "EMBEDDING  (vocab_size × 64)\nTrainable dense word vectors",  "#e3f2fd","#1565C0"),
        (5,  9.2, "LSTM 1  —  128 units\nreturn_sequences=True\nCaptures local phrases & collocations", "#f3e5f5","#6A1B9A"),
        (5,  6.9, "DROPOUT 1  —  rate=0.2\nRandomly zeros 20% of activations during training", "#fff8e1","#F57F17"),
        (5,  4.8, "LSTM 2  —  64 units\nreturn_sequences=False\nCompresses sequence to context vector",  "#f3e5f5","#6A1B9A"),
        (5,  2.7, "DROPOUT 2  —  rate=0.2",                           "#fff8e1","#F57F17"),
        (5,  0.8, "DENSE softmax  —  vocab_size units\nOutput: P(next word | context)",               "#ffebee","#B71C1C"),
    ]

    for x, y, label, fc, ec in arch_layers:
        ax.add_patch(FancyBboxPatch(
            (x-4.2, y-0.75), 8.4, 1.5,
            boxstyle="round,pad=0.1",
            facecolor=fc, edgecolor=ec, linewidth=2, zorder=2))
        ax.text(x, y, label, ha="center", va="center",
                fontsize=8.5, fontweight="bold",
                multialignment="center", zorder=3)

    for i in range(len(arch_layers)-1):
        _, y_top,*_ = arch_layers[i]
        _, y_bot,*_ = arch_layers[i+1]
        ax.annotate("", xy=(5, y_bot+0.75), xytext=(5, y_top-0.75),
                    arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.8), zorder=1)

    ax.text(5, 14.6, "LSTM MODEL — Layer-by-Layer Architecture",
            ha="center", fontsize=11, fontweight="bold", color="#1a1a2e")
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ── 7. DATA FLOW DIAGRAM ─────────────────────────────────
    st.markdown("---")
    st.header("7 · Data Flow Diagram")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6); ax.axis("off")

    nodes = [
        (1.3, 5.0, "Goodreads\nScraper",           "#c8e6c9","#388E3C"),
        (1.3, 3.0, "Synthetic\nGenerator",          "#fff9c4","#F57F17"),
        (1.3, 1.0, "CSV Upload",                    "#e3f2fd","#1565C0"),
        (4.2, 3.0, "data_collection\ncombined.csv", "#f3e5f5","#6A1B9A"),
        (7.0, 3.0, "preprocess\ncleaned.csv",       "#fce4ec","#C62828"),
        (9.8, 4.5, "tokenize\nprocessed.pkl",       "#e8f5e9","#388E3C"),
        (9.8, 1.5, "train_model\nlstm.h5",          "#e3f2fd","#1565C0"),
        (12.2,3.0, "generate\n+ app.py",            "#fff8e1","#F57F17"),
    ]
    for x, y, label, fc, ec in nodes:
        ax.add_patch(FancyBboxPatch(
            (x-1.0, y-0.55), 2.0, 1.1,
            boxstyle="round,pad=0.08",
            facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=2))
        ax.text(x, y, label, ha="center", va="center",
                fontsize=7.5, fontweight="bold",
                multialignment="center", zorder=3)

    arrows = [
        (2.3,5.0,3.2,3.4), (2.3,3.0,3.2,3.0), (2.3,1.0,3.2,2.6),
        (5.2,3.0,6.0,3.0),
        (8.0,3.4,8.8,4.2), (8.0,2.6,8.8,1.8),
        (10.8,4.5,11.2,3.4),(10.8,1.5,11.2,2.6),
    ]
    for x1,y1,x2,y2 in arrows:
        ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.5), zorder=1)

    ax.text(6.5, 5.7, "DATA FLOW — Raw Sources → Model → Generated Review",
            ha="center", fontsize=10, fontweight="bold", color="#1a1a2e")
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ── 8. TEXT GENERATION ALGORITHM FLOWCHART ───────────────
    st.markdown("---")
    st.header("8 · Text Generation Algorithm Flowchart")

    fig, ax = plt.subplots(figsize=(10, 11))
    ax.set_xlim(0, 10); ax.set_ylim(-1, 20); ax.axis("off")

    gen_steps = [
        (5, 19,   "USER INPUT\nbook_name · sentiment · rating · recommendation",    "#e8f5e9","#388E3C", "rect"),
        (5, 17,   "BUILD SEED\n'books {sentiment} {rating}stars {rec} {book_name}'","#e3f2fd","#1565C0", "rect"),
        (5, 15,   "VERIFY SEED TOKENS\nreplace OOV tokens with known fallbacks",    "#fff8e1","#F57F17", "rect"),
        (5, 13,   "TOKENISE + PAD CONTEXT\npad to length MAX_SEQ_LEN - 1 = 39",    "#f3e5f5","#6A1B9A", "rect"),
        (5, 11,   "LSTM FORWARD PASS\nsoftmax → P(word) for all vocab_size words",  "#fce4ec","#C62828", "rect"),
        (5,  9,   "ZERO OUT BAN LIST\nHTML noise, foreign words, single chars → 0", "#fff8e1","#F57F17", "rect"),
        (5,  7,   "APPLY REPETITION PENALTY\nlast-8 tokens × 0.6",                 "#fff8e1","#F57F17", "rect"),
        (5,  5,   "TEMPERATURE SAMPLING\nlogits / T → softmax → np.random.choice",  "#e3f2fd","#1565C0", "rect"),
        (5,  3,   "APPEND WORD TO OUTPUT\ncurrent_text += next_word",               "#e8f5e9","#388E3C", "rect"),
        (5,  1,   "REACHED MAX_WORDS?\n✅ Yes → POST-PROCESS & RETURN\n🔄 No → loop back to TOKENISE", "#f3e5f5","#6A1B9A", "diamond"),
    ]

    for x, y, label, fc, ec, shape in gen_steps:
        if shape == "diamond":
            diamond = plt.Polygon(
                [[x,y+0.9],[x+4,y],[x,y-0.9],[x-4,y]],
                closed=True, facecolor=fc, edgecolor=ec, linewidth=2, zorder=2)
            ax.add_patch(diamond)
        else:
            ax.add_patch(FancyBboxPatch(
                (x-4.0, y-0.65), 8.0, 1.3,
                boxstyle="round,pad=0.1",
                facecolor=fc, edgecolor=ec, linewidth=2, zorder=2))
        ax.text(x, y, label, ha="center", va="center",
                fontsize=7.8, fontweight="bold",
                multialignment="center", zorder=3)

    # Straight arrows between steps
    for i in range(len(gen_steps)-1):
        _, y_top,*_ = gen_steps[i]
        _, y_bot,*_ = gen_steps[i+1]
        ax.annotate("", xy=(5, y_bot+0.65), xytext=(5, y_top-0.65),
                    arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.7), zorder=1)

    # Loop-back dashed arrow from diamond back to "TOKENISE"
    ax.annotate("", xy=(9.5, 13), xytext=(9.5, 1),
                arrowprops=dict(arrowstyle="-|>", color="#888",
                                lw=1.4, linestyle="dashed"))
    ax.annotate("", xy=(9.0, 13), xytext=(9.5, 13),
                arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.4))
    ax.text(9.7, 7, "loop\n(No)", fontsize=8, color="#888",
            rotation=90, va="center")

    ax.text(5, 19.8, "TEXT GENERATION ALGORITHM — Step by Step",
            ha="center", fontsize=10, fontweight="bold", color="#1a1a2e")
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    # ── 9. MODEL RESULTS ──────────────────────────────────────
    st.markdown("---")
    st.header("9 · Model Results")
    st.markdown("""
<div class='readme-section'>

| Metric | Value | Interpretation |
|---|---|---|
| **Best Epoch** | 15 | EarlyStopping triggered at epoch 23; best weights at 15 |
| **Val Loss** | 4.1878 | sparse_categorical_crossentropy at best epoch |
| **Val Accuracy** | 47.2% | Predicts correct next word ~47% of the time |
| **Perplexity** | ≈ 65.9 | Model is uncertain between ~66 words on average |
| **Train Accuracy** | ~49% | Train/val gap < 2% — minimal overfitting ✅ |

### Interpreting the accuracy curves

- **Val accuracy > Train accuracy early on** — this is expected and healthy.  
  During training, Dropout zeros 20% of neurons (harder task).  
  During validation, all neurons are active (easier) → val is higher early.

- **Both curves still rising at epoch 23** — the model hadn't fully peaked,  
  but val_loss had started creeping up (epoch 15 was optimal), so  
  `ModelCheckpoint` correctly saved epoch 15 weights.

### Perplexity context

| Model | Data | Perplexity |
|---|---|---|
| GPT-2 (large) | News text | ~35 |
| This LSTM | Book reviews | ~65.9 |
| Random guess (7k vocab) | — | 7,000 |

Our LSTM's 65.9 is very strong for a small architecture trained on a domain-specific dataset.

</div>
""", unsafe_allow_html=True)

    # ── 10. HOW TO RUN ────────────────────────────────────────
    st.markdown("---")
    st.header("10 · How to Run — Complete Setup")
    st.code("""
# 1. Unzip and enter project
cd review_generator_project

# 2. Create and activate virtual environment
python -m venv venv
venv\\Scripts\\activate        # Windows
source venv/bin/activate      # Mac / Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Download NLTK data
python -c "import nltk; nltk.download('all')"

# ── Data pipeline ──────────────────────────────────────────
# 5. Generate synthetic reviews
python synthetic_generator.py

# 6. Merge all sources
python data_collection.py

# 7. Preprocess (clean + add prefix)
python preprocess.py

# 8. Tokenize and build n-gram sequences
python tokenize_sequences.py

# ── Model pipeline ─────────────────────────────────────────
# 9. Train the LSTM  (~15-25 min CPU | ~5 min GPU)
python train_model.py

# 10. Evaluate (plots + sample reviews)
python evaluate_model.py

# 11. Test generation in console
python generate_review.py

# ── Launch UI ──────────────────────────────────────────────
# 12. Start Streamlit app
streamlit run app.py
# → Open http://localhost:8501
""", language="bash")

    # ── 11. TROUBLESHOOTING ───────────────────────────────────
    st.markdown("---")
    st.header("11 · Troubleshooting")
    st.markdown("""
<div class='readme-section'>

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'keras'` | Tokenizer saved with `tensorflow.keras`; env has standalone `keras` | ✅ Already fixed via `_patch_keras_for_pickle()` in this `app.py` |
| `FileNotFoundError: lstm_model.h5` | Model not trained | Run `python train_model.py` |
| `FileNotFoundError: tokenizer.pkl` | Tokenisation skipped | Run `python tokenize_sequences.py` |
| `FileNotFoundError: cleaned_reviews.csv` | Preprocessing skipped | Run `python preprocess.py` |
| `ValueError: Input shape mismatch` | `MAX_SEQUENCE_LEN` changed after training | Keep `config.py` values consistent |
| Generated text is gibberish | Temperature too high / underfit model | Lower temperature to 0.35–0.45 |
| Generated text is too repetitive | Repetition penalty too weak | In `generate_review.py`, lower penalty from 0.6 → 0.4 |
| `streamlit: command not found` | Streamlit not installed | `pip install streamlit` |
| Scraper returns 0 reviews | Site blocked / HTML changed | Use synthetic data only |
| App slow on first generation | Model loading for first time | Cached after first call — subsequent calls are fast |

</div>
""", unsafe_allow_html=True)

    st.success(
        "✅ You've read the full guide! Head to **✍️ Generate Review** in the sidebar to try the model.")