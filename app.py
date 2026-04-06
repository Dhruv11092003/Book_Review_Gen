"""
app.py - AI Book Review Generator (v3.0)
Enhanced with Transformer Model and Hugging Face API support

Features:
  - Three review engines: LSTM, Transformer, Hugging Face API
  - Professional color scheme
  - No emoji usage
  - Comprehensive error handling
  - Side-by-side comparison mode
  - Clean, modern UI

Pages:
  Home        - Project overview and capabilities
  Generate    - Create reviews with engine selection
  Dataset     - Dataset statistics and visualizations
  Model Info  - Architecture details and training metrics
  README      - Complete documentation

Run:
    streamlit run app.py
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
matplotlib.use("Agg")

# Page configuration
st.set_page_config(
    page_title="AI Book Review Generator",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import (
    MODEL_PATH, TOKENIZER_PATH, HISTORY_PATH,
    CLEANED_CSV, MODEL_DIR,
    SENTIMENTS, RECOMMENDATIONS, RATING_RANGE,
)


# Keras compatibility patch
def _patch_keras_for_pickle():
    try:
        from keras.src.legacy.preprocessing.text import Tokenizer as _Tok
    except Exception:
        try:
            from keras.preprocessing.text import Tokenizer as _Tok
        except Exception:
            return
    paths = [
        "keras.preprocessing", "keras.preprocessing.text",
        "keras.src.preprocessing", "keras.src.preprocessing.text",
        "keras.src.legacy", "keras.src.legacy.preprocessing",
        "keras.src.legacy.preprocessing.text",
        "tensorflow.keras.preprocessing", "tensorflow.keras.preprocessing.text",
    ]
    for path in paths:
        if path not in sys.modules:
            sys.modules[path] = types.ModuleType(path)
        if path.endswith(".text"):
            sys.modules[path].Tokenizer = _Tok

_patch_keras_for_pickle()


# Custom CSS with professional color scheme
st.markdown("""
<style>
    .main { background-color: #f5f7fa; }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2c3e50 0%, #34495e 100%);
    }
    section[data-testid="stSidebar"] * { color: #ecf0f1 !important; }
    section[data-testid="stSidebar"] .stRadio > label { color: #ecf0f1 !important; }
    
    /* LSTM review box - green accent */
    .review-box-lstm {
        background: #ffffff;
        border-left: 5px solid #27ae60;
        border-radius: 8px;
        padding: 24px 28px;
        margin: 16px 0;
        font-size: 1.05rem;
        line-height: 1.8;
        color: #2c3e50;
        box-shadow: 0 3px 10px rgba(0,0,0,0.08);
    }
    
    /* Transformer review box - purple accent */
    .review-box-transformer {
        background: #ffffff;
        border-left: 5px solid #8e44ad;
        border-radius: 8px;
        padding: 24px 28px;
        margin: 16px 0;
        font-size: 1.05rem;
        line-height: 1.8;
        color: #2c3e50;
        box-shadow: 0 3px 10px rgba(142,68,173,0.12);
    }
    
    /* Hugging Face review box - blue accent */
    .review-box-hf {
        background: #ffffff;
        border-left: 5px solid #3498db;
        border-radius: 8px;
        padding: 24px 28px;
        margin: 16px 0;
        font-size: 1.05rem;
        line-height: 1.8;
        color: #2c3e50;
        box-shadow: 0 3px 10px rgba(52,152,219,0.12);
    }
    
    /* Engine badges */
    .engine-badge-lstm {
        display: inline-block;
        background: #d5f4e6;
        color: #27ae60;
        border: 1px solid #27ae60;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    
    .engine-badge-transformer {
        display: inline-block;
        background: #e8daef;
        color: #8e44ad;
        border: 1px solid #8e44ad;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    
    .engine-badge-hf {
        display: inline-block;
        background: #d6eaf8;
        color: #3498db;
        border: 1px solid #3498db;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-bottom: 10px;
    }
    
    /* Metric cards */
    .metric-card {
        background: #ffffff;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 8px 0;
        border-top: 4px solid #3498db;
    }
    .metric-card h2 { 
        color: #3498db; 
        margin: 0; 
        font-size: 2.2rem;
        font-weight: 700;
    }
    .metric-card p { 
        color: #7f8c8d; 
        margin: 6px 0 0; 
        font-size: 0.95rem;
        font-weight: 500;
    }

    /* Info banner */
    .info-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 18px 24px;
        color: white !important;
        margin-bottom: 20px;
    }
    
    /* Step cards */
    .step-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 10px 0;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
        color: #2c3e50;
    }
    
    /* README sections */
    .readme-section {
        background: #ffffff;
        color: #2c3e50;
        border-radius: 12px;
        padding: 24px 32px;
        margin: 16px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-top: 4px solid #667eea;
    }
    
    /* Status messages */
    .status-success {
        background: #d5f4e6;
        color: #27ae60;
        border-left: 4px solid #27ae60;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 12px 0;
    }
    
    .status-error {
        background: #fadbd8;
        color: #e74c3c;
        border-left: 4px solid #e74c3c;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 12px 0;
    }
    
    .status-warning {
        background: #fcf3cf;
        color: #f39c12;
        border-left: 4px solid #f39c12;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 12px 0;
    }
    
    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    
    /* Headers */
    h1 { color: #2c3e50; font-weight: 700; }
    h2 { color: #34495e; font-weight: 600; }
    h3 { color: #7f8c8d; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# Cached loaders
@st.cache_data
def load_dataset():
    """Load the cleaned dataset"""
    if not os.path.exists(CLEANED_CSV):
        return None
    return pd.read_csv(CLEANED_CSV)


@st.cache_data
def load_training_history():
    """Load LSTM training history"""
    if not os.path.exists(HISTORY_PATH):
        return None
    with open(HISTORY_PATH, "rb") as f:
        return pickle.load(f)


# Review generation functions
def generate_lstm_review(book_name, sentiment, rating, recommendation, max_words, temperature):
    """Generate review using LSTM model"""
    try:
        from generate_review import generate
        review = generate(
            item_name=book_name,
            sentiment=sentiment,
            rating=rating,
            recommendation=recommendation,
            max_words=max_words,
            temperature=temperature
        )
        return review, None
    except Exception as e:
        return "", f"LSTM generation error: {str(e)}"


def generate_transformer_review(book_name, sentiment, rating, recommendation, max_words, temperature):
    """Generate review using Transformer model"""
    try:
        from generate_transformer_review import generate
        review = generate(
            book_name=book_name,
            sentiment=sentiment,
            rating=rating,
            recommendation=recommendation,
            max_words=max_words,
            temperature=temperature
        )
        return review, None
    except FileNotFoundError:
        return "", "Transformer model not found. Please train the model first using: python train_transformer.py"
    except Exception as e:
        return "", f"Transformer generation error: {str(e)}"


def generate_hf_review(book_name, sentiment, rating, recommendation, max_words, api_key):
    """Generate review using Hugging Face API"""
    try:
        from huggingface_review import hf_generate
        review, error = hf_generate(
            book_name=book_name,
            sentiment=sentiment,
            rating=rating,
            recommendation=recommendation,
            max_words=max_words,
            api_key=api_key
        )
        return review, error
    except ImportError:
        return "", "huggingface_review.py not found. Please ensure the file exists."
    except Exception as e:
        return "", f"Hugging Face API error: {str(e)}"


# Sidebar
with st.sidebar:
    st.title("AI Book Review Generator")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["Home", "Generate Review", "Dataset Analysis", "Model Information", "Documentation"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("### Settings")
    
    # API Key inputs
    with st.expander("API Configuration", expanded=False):
        st.markdown("**Hugging Face API Token**")
        hf_token = st.text_input(
            "HF Token",
            type="password",
            value=os.environ.get("HF_API_TOKEN", ""),
            help="Get free token at https://huggingface.co/settings/tokens",
            label_visibility="collapsed"
        )
        if hf_token:
            os.environ["HF_API_TOKEN"] = hf_token
    
    st.markdown("---")
    st.caption("v3.0 - Enhanced Edition")


# Page routing
if page == "Home":
    # HOME PAGE
    st.title("AI Book Review Generator")
    st.markdown("### Intelligent Review Generation with Multiple AI Engines")
    
    # Overview
    st.markdown("""
    <div class='info-banner'>
    <h3 style='margin-top:0; color:white;'>Project Overview</h3>
    <p style='color:white; margin-bottom:0;'>
    An advanced AI system that generates natural, coherent book reviews using three 
    different neural network architectures. Choose from LSTM for speed, Transformer 
    for quality, or Hugging Face API for production-grade results.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key features
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class='step-card'>
        <h4>LSTM Model (Local)</h4>
        <ul>
            <li>Fast generation (1-2 seconds)</li>
            <li>Works offline</li>
            <li>Lightweight and efficient</li>
            <li>Good for basic reviews</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='step-card'>
        <h4>Transformer Model (Local)</h4>
        <ul>
            <li>High-quality coherent text</li>
            <li>Fine-tuned DistilGPT-2</li>
            <li>Excellent grammar and flow</li>
            <li>Works offline</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='step-card'>
        <h4>Hugging Face API</h4>
        <ul>
            <li>Production-grade quality</li>
            <li>Access to latest models</li>
            <li>100k characters/month free</li>
            <li>No local resources needed</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='step-card'>
        <h4>Comparison Mode</h4>
        <ul>
            <li>Generate with all engines</li>
            <li>Side-by-side comparison</li>
            <li>Evaluate quality differences</li>
            <li>Choose best output</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Dataset info
    df = load_dataset()
    if df is not None:
        st.markdown("### Dataset Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{len(df):,}</h2>
                <p>Total Reviews</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{df['item_name'].nunique():,}</h2>
                <p>Unique Books</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_rating = df['rating'].mean()
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{avg_rating:.1f}</h2>
                <p>Average Rating</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            avg_length = df['cleaned_review'].str.split().str.len().mean()
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{avg_length:.0f}</h2>
                <p>Avg Words/Review</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Quick start
    st.markdown("### Quick Start Guide")
    
    st.markdown("""
    <div class='step-card'>
    <h4>Step 1: Choose Your Engine</h4>
    Navigate to <b>Generate Review</b> and select from LSTM, Transformer, Hugging Face, or Compare All modes.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class='step-card'>
    <h4>Step 2: Configure Parameters</h4>
    Enter book details (name, sentiment, rating, recommendation) and adjust generation settings.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class='step-card'>
    <h4>Step 3: Generate & Compare</h4>
    Click generate to create your review. Use comparison mode to evaluate different engines.
    </div>
    """, unsafe_allow_html=True)


elif page == "Generate Review":
    # GENERATE REVIEW PAGE
    st.title("Generate Book Review")
    
    # Engine selection
    st.markdown("### Select Generation Engine")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("LSTM Model", use_container_width=True, type="secondary"):
            st.session_state.engine = "LSTM"
    
    with col2:
        if st.button("Transformer Model", use_container_width=True, type="secondary"):
            st.session_state.engine = "Transformer"
    
    with col3:
        if st.button("Hugging Face API", use_container_width=True, type="secondary"):
            st.session_state.engine = "HuggingFace"
    
    with col4:
        if st.button("Compare All", use_container_width=True, type="primary"):
            st.session_state.engine = "Compare"
    
    if 'engine' not in st.session_state:
        st.session_state.engine = "Transformer"
    
    selected_engine = st.session_state.engine
    
    # Display current engine
    engine_badges = {
        "LSTM": "<span class='engine-badge-lstm'>LSTM Model (Fast)</span>",
        "Transformer": "<span class='engine-badge-transformer'>Transformer Model (High Quality)</span>",
        "HuggingFace": "<span class='engine-badge-hf'>Hugging Face API (Production Grade)</span>",
        "Compare": "<span class='engine-badge-transformer'>Compare All Engines</span>"
    }
    
    st.markdown(f"**Current Selection:** {engine_badges[selected_engine]}", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Input form
    st.markdown("### Book Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        book_name = st.text_input(
            "Book Title",
            value="Atomic Habits",
            help="Enter the book title"
        )
        
        sentiment = st.selectbox(
            "Sentiment",
            options=SENTIMENTS,
            index=0,
            help="Overall tone of the review"
        )
        
        rating = st.select_slider(
            "Rating",
            options=RATING_RANGE,
            value=5,
            help="Star rating (1-5)"
        )
    
    with col2:
        recommendation = st.selectbox(
            "Recommendation",
            options=RECOMMENDATIONS,
            index=0,
            help="Would you recommend this book?"
        )
        
        max_words = st.slider(
            "Review Length (words)",
            min_value=50,
            max_value=200,
            value=100,
            step=10,
            help="Approximate number of words to generate"
        )
        
        if selected_engine in ["LSTM", "Transformer"]:
            temperature = st.slider(
                "Creativity (Temperature)",
                min_value=0.3,
                max_value=1.2,
                value=0.8,
                step=0.05,
                help="Higher = more creative, Lower = more predictable"
            )
        else:
            temperature = 0.8
    
    st.markdown("---")
    
    # Generate button
    if st.button("Generate Review", type="primary", use_container_width=True):
        
        if selected_engine == "Compare":
            # Compare all engines
            st.markdown("### Generated Reviews - Comparison")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("<span class='engine-badge-lstm'>LSTM Model</span>", unsafe_allow_html=True)
                with st.spinner("Generating with LSTM..."):
                    lstm_review, lstm_error = generate_lstm_review(
                        book_name, sentiment, rating, recommendation, max_words, temperature
                    )
                
                if lstm_error:
                    st.markdown(f"<div class='status-error'>{lstm_error}</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='review-box-lstm'>{lstm_review}</div>", unsafe_allow_html=True)
                    st.caption(f"{len(lstm_review.split())} words")
            
            with col2:
                st.markdown("<span class='engine-badge-transformer'>Transformer Model</span>", unsafe_allow_html=True)
                with st.spinner("Generating with Transformer..."):
                    trans_review, trans_error = generate_transformer_review(
                        book_name, sentiment, rating, recommendation, max_words, temperature
                    )
                
                if trans_error:
                    st.markdown(f"<div class='status-error'>{trans_error}</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='review-box-transformer'>{trans_review}</div>", unsafe_allow_html=True)
                    st.caption(f"{len(trans_review.split())} words")
            
            with col3:
                st.markdown("<span class='engine-badge-hf'>Hugging Face API</span>", unsafe_allow_html=True)
                hf_token = os.environ.get("HF_API_TOKEN", "")
                
                if not hf_token:
                    st.markdown("<div class='status-warning'>No API token configured. Please add token in sidebar settings.</div>", unsafe_allow_html=True)
                else:
                    with st.spinner("Generating with Hugging Face..."):
                        hf_review, hf_error = generate_hf_review(
                            book_name, sentiment, rating, recommendation, max_words, hf_token
                        )
                    
                    if hf_error:
                        st.markdown(f"<div class='status-error'>{hf_error}</div>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='review-box-hf'>{hf_review}</div>", unsafe_allow_html=True)
                        st.caption(f"{len(hf_review.split())} words")
        
        else:
            # Single engine generation
            st.markdown("### Generated Review")
            
            if selected_engine == "LSTM":
                st.markdown("<span class='engine-badge-lstm'>LSTM Model</span>", unsafe_allow_html=True)
                with st.spinner("Generating review..."):
                    review, error = generate_lstm_review(
                        book_name, sentiment, rating, recommendation, max_words, temperature
                    )
                box_class = "review-box-lstm"
            
            elif selected_engine == "Transformer":
                st.markdown("<span class='engine-badge-transformer'>Transformer Model</span>", unsafe_allow_html=True)
                with st.spinner("Generating review..."):
                    review, error = generate_transformer_review(
                        book_name, sentiment, rating, recommendation, max_words, temperature
                    )
                box_class = "review-box-transformer"
            
            else:  # HuggingFace
                st.markdown("<span class='engine-badge-hf'>Hugging Face API</span>", unsafe_allow_html=True)
                hf_token = os.environ.get("HF_API_TOKEN", "")
                
                if not hf_token:
                    st.error("Hugging Face API token not configured. Please add token in sidebar settings.")
                    review, error = "", "No API token"
                else:
                    with st.spinner("Generating review..."):
                        review, error = generate_hf_review(
                            book_name, sentiment, rating, recommendation, max_words, hf_token
                        )
                box_class = "review-box-hf"
            
            if error:
                st.markdown(f"<div class='status-error'><b>Error:</b> {error}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='{box_class}'>{review}</div>", unsafe_allow_html=True)
                
                # Stats
                word_count = len(review.split())
                char_count = len(review)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Word Count", word_count)
                with col2:
                    st.metric("Character Count", char_count)
                with col3:
                    st.metric("Sentences", review.count('.') + review.count('!') + review.count('?'))


elif page == "Dataset Analysis":
    # DATASET PAGE
    st.title("Dataset Analysis")
    
    df = load_dataset()
    
    if df is None:
        st.error("Dataset not found. Please ensure cleaned_reviews.csv exists.")
    else:
        # Summary statistics
        st.markdown("### Summary Statistics")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{len(df):,}</h2>
                <p>Total Reviews</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{df['item_name'].nunique():,}</h2>
                <p>Unique Books</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_rating = df['rating'].mean()
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{avg_rating:.1f}</h2>
                <p>Avg Rating</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            avg_words = df['cleaned_review'].str.split().str.len().mean()
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{avg_words:.0f}</h2>
                <p>Avg Words</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col5:
            total_words = df['cleaned_review'].str.split().str.len().sum()
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{total_words/1000:.1f}K</h2>
                <p>Total Words</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Distribution charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Rating Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            rating_counts = df['rating'].value_counts().sort_index()
            colors = ['#e74c3c', '#e67e22', '#f39c12', '#27ae60', '#2ecc71']
            ax.bar(rating_counts.index, rating_counts.values, color=colors, edgecolor='#2c3e50', linewidth=1.5)
            ax.set_xlabel('Rating', fontsize=11, fontweight='bold')
            ax.set_ylabel('Count', fontsize=11, fontweight='bold')
            ax.set_xticks([1, 2, 3, 4, 5])
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.markdown("### Sentiment Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            sentiment_counts = df['sentiment'].value_counts()
            colors_sent = {'Positive': '#27ae60', 'Neutral': '#f39c12', 'Negative': '#e74c3c'}
            colors_list = [colors_sent.get(s, '#95a5a6') for s in sentiment_counts.index]
            ax.bar(sentiment_counts.index, sentiment_counts.values, color=colors_list, edgecolor='#2c3e50', linewidth=1.5)
            ax.set_xlabel('Sentiment', fontsize=11, fontweight='bold')
            ax.set_ylabel('Count', fontsize=11, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        st.markdown("---")
        
        # Word length distribution
        st.markdown("### Review Length Distribution")
        fig, ax = plt.subplots(figsize=(12, 5))
        word_lengths = df['cleaned_review'].str.split().str.len()
        ax.hist(word_lengths, bins=50, color='#3498db', edgecolor='#2c3e50', alpha=0.7)
        ax.axvline(word_lengths.mean(), color='#e74c3c', linestyle='--', linewidth=2, label=f'Mean: {word_lengths.mean():.0f} words')
        ax.axvline(word_lengths.median(), color='#27ae60', linestyle='--', linewidth=2, label=f'Median: {word_lengths.median():.0f} words')
        ax.set_xlabel('Review Length (words)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        st.markdown("---")
        
        # Sample reviews
        st.markdown("### Sample Reviews")
        
        sample_size = st.slider("Number of samples", 3, 10, 5)
        samples = df.sample(n=sample_size)
        
        for idx, row in samples.iterrows():
            sentiment_colors = {
                'Positive': 'review-box-transformer',
                'Neutral': 'review-box-hf',
                'Negative': 'review-box-lstm'
            }
            box_class = sentiment_colors.get(row['sentiment'], 'review-box-transformer')
            
            st.markdown(f"""
            <div class='{box_class}'>
                <b>{row['item_name']}</b> - {row['rating']}/5 stars - {row['sentiment']} - {row['recommendation']}<br>
                <br>
                {row['cleaned_review'][:300]}{'...' if len(row['cleaned_review']) > 300 else ''}
            </div>
            """, unsafe_allow_html=True)


elif page == "Model Information":
    # MODEL INFO PAGE
    st.title("Model Information")
    
    # Model comparison
    st.markdown("### Model Comparison")
    
    comparison_data = {
        "Feature": [
            "Architecture",
            "Parameters",
            "Training Time",
            "Inference Speed",
            "Quality Score",
            "Works Offline",
            "Memory Usage",
            "Best Use Case"
        ],
        "LSTM": [
            "2-layer LSTM",
            "~500K",
            "15-25 min (CPU)",
            "1-2 sec",
            "6/10",
            "Yes",
            "Low (50MB)",
            "Fast basic reviews"
        ],
        "Transformer": [
            "DistilGPT-2",
            "82M",
            "30-60 min (CPU)",
            "2-5 sec",
            "9/10",
            "Yes",
            "Medium (350MB)",
            "High-quality local generation"
        ],
        "Hugging Face": [
            "Llama-3.2 / Mistral",
            "3B - 7B",
            "N/A (API)",
            "3-8 sec",
            "9.5/10",
            "No",
            "None (API)",
            "Production-grade quality"
        ]
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Training history
    history = load_training_history()
    
    if history:
        st.markdown("### LSTM Training Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Training Loss")
            fig, ax = plt.subplots(figsize=(8, 5))
            epochs = range(1, len(history['loss']) + 1)
            ax.plot(epochs, history['loss'], 'o-', color='#3498db', linewidth=2, markersize=4, label='Training Loss')
            ax.plot(epochs, history['val_loss'], 's-', color='#e74c3c', linewidth=2, markersize=4, label='Validation Loss')
            ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
            ax.set_ylabel('Loss', fontsize=11, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.markdown("#### Training Accuracy")
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(epochs, [a*100 for a in history['accuracy']], 'o-', color='#27ae60', linewidth=2, markersize=4, label='Training Accuracy')
            ax.plot(epochs, [a*100 for a in history['val_accuracy']], 's-', color='#f39c12', linewidth=2, markersize=4, label='Validation Accuracy')
            ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
            ax.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        
        # Best metrics
        st.markdown("---")
        st.markdown("### Best Performance Metrics")
        
        best_epoch = int(min(range(len(history['val_loss'])), key=lambda i: history['val_loss'][i])) + 1
        best_val_loss = min(history['val_loss'])
        best_val_acc = history['val_accuracy'][best_epoch - 1]
        final_train_acc = history['accuracy'][-1]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{best_epoch}</h2>
                <p>Best Epoch</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{best_val_loss:.3f}</h2>
                <p>Val Loss</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{best_val_acc*100:.1f}%</h2>
                <p>Val Accuracy</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            perplexity = math.exp(best_val_loss)
            st.markdown(f"""
            <div class='metric-card'>
                <h2>{perplexity:.1f}</h2>
                <p>Perplexity</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Architecture diagrams
    st.markdown("### LSTM Architecture")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15)
    ax.axis("off")
    
    layers = [
        (5, 13.5, "INPUT\n39 token IDs", "#d5f4e6", "#27ae60"),
        (5, 11.5, "EMBEDDING\nvocab_size x 64", "#d6eaf8", "#3498db"),
        (5, 9.2, "LSTM Layer 1\n128 units", "#e8daef", "#8e44ad"),
        (5, 6.9, "DROPOUT\nrate=0.2", "#fcf3cf", "#f39c12"),
        (5, 4.8, "LSTM Layer 2\n64 units", "#e8daef", "#8e44ad"),
        (5, 2.7, "DROPOUT\nrate=0.2", "#fcf3cf", "#f39c12"),
        (5, 0.8, "DENSE + SOFTMAX\nvocab_size output", "#fadbd8", "#e74c3c"),
    ]
    
    for x, y, label, fc, ec in layers:
        ax.add_patch(FancyBboxPatch(
            (x-4.2, y-0.75), 8.4, 1.5,
            boxstyle="round,pad=0.1",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2,
            zorder=2
        ))
        ax.text(
            x, y, label,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            multialignment="center",
            zorder=3
        )
    
    for i in range(len(layers) - 1):
        ax.annotate(
            "",
            xy=(5, layers[i+1][1] + 0.75),
            xytext=(5, layers[i][1] - 0.75),
            arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=2),
            zorder=1
        )
    
    ax.text(
        5, 14.6,
        "LSTM Architecture - Layer by Layer",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color="#2c3e50"
    )
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


else:  # Documentation
    # DOCUMENTATION PAGE
    st.title("Documentation")
    
    st.markdown("""
    <div class='info-banner'>
    <h3 style='margin-top:0; color:white;'>Complete Project Documentation</h3>
    <p style='color:white; margin-bottom:0;'>
    Comprehensive guide covering installation, usage, and development of the 
    AI Book Review Generator system.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Table of contents
    st.markdown("### Table of Contents")
    st.markdown("""
    1. [Installation](#installation)
    2. [Quick Start](#quick-start)
    3. [Model Training](#model-training)
    4. [API Configuration](#api-configuration)
    5. [Generation Parameters](#generation-parameters)
    6. [Troubleshooting](#troubleshooting)
    7. [Technical Details](#technical-details)
    """)
    
    st.markdown("---")
    
    # Installation
    st.markdown("### 1. Installation")
    st.markdown("""
    <div class='readme-section'>
    
    **Requirements:**
    - Python 3.8+
    - pip package manager
    - (Optional) CUDA for GPU acceleration
    
    **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    
    **Additional Packages for Transformers:**
    ```bash
    pip install transformers torch accelerate datasets
    ```
    
    </div>
    """, unsafe_allow_html=True)
    
    # Quick Start
    st.markdown("### 2. Quick Start")
    st.markdown("""
    <div class='readme-section'>
    
    **Using Pre-trained Models:**
    ```bash
    # Launch the application
    streamlit run app.py
    ```
    
    **Training from Scratch:**
    ```bash
    # 1. Prepare data
    python data_collection.py
    python preprocess.py
    
    # 2. Train LSTM
    python tokenize_sequences.py
    python train_model.py
    
    # 3. Train Transformer (optional)
    python train_transformer.py
    
    # 4. Launch app
    streamlit run app.py
    ```
    
    </div>
    """, unsafe_allow_html=True)
    
    # Model Training
    st.markdown("### 3. Model Training")
    st.markdown("""
    <div class='readme-section'>
    
    **LSTM Training:**
    - Duration: 15-25 minutes on CPU
    - Model size: ~13MB
    - Configuration: `config.py`
    
    **Transformer Training:**
    - Duration: 30-60 minutes on CPU, 5-10 minutes on GPU
    - Model: DistilGPT-2 (82M parameters)
    - Model size: ~350MB
    - Fine-tuned on your review dataset
    
    **Training Commands:**
    ```bash
    # LSTM
    python train_model.py
    
    # Transformer
    python train_transformer.py
    ```
    
    </div>
    """, unsafe_allow_html=True)
    
    # API Configuration
    st.markdown("### 4. API Configuration")
    st.markdown("""
    <div class='readme-section'>
    
    **Hugging Face API:**
    
    1. Create account at [huggingface.co](https://huggingface.co)
    2. Generate API token at [Settings > Access Tokens](https://huggingface.co/settings/tokens)
    3. Configure in app:
       - Option 1: Enter in sidebar settings
       - Option 2: Set environment variable `HF_API_TOKEN`
    
    **Free Tier Limits:**
    - 100,000 characters per month
    - 60 requests per minute
    - Multiple model access
    - No credit card required
    
    **Pro Tier ($9/month):**
    - 2M monthly credits (20x increase)
    - Higher rate limits
    - Priority access
    
    </div>
    """, unsafe_allow_html=True)
    
    # Generation Parameters
    st.markdown("### 5. Generation Parameters")
    st.markdown("""
    <div class='readme-section'>
    
    **Common Parameters:**
    - **Book Name**: Title of the book
    - **Sentiment**: Positive, Neutral, or Negative
    - **Rating**: 1-5 stars
    - **Recommendation**: Yes, No, or Maybe
    - **Max Words**: Target review length (50-200)
    
    **Model-Specific:**
    - **Temperature** (LSTM/Transformer): 0.3-1.2
      - Lower: More predictable, conservative
      - Higher: More creative, diverse
    
    **Quality Tips:**
    - Use Transformer for best local quality
    - Use HF API for production requirements
    - Use LSTM for fast prototyping
    - Enable Compare mode to evaluate outputs
    
    </div>
    """, unsafe_allow_html=True)
    
    # Troubleshooting
    st.markdown("### 6. Troubleshooting")
    st.markdown("""
    <div class='readme-section'>
    
    **Common Issues:**
    
    | Error | Solution |
    |-------|----------|
    | "Transformer model not found" | Run `python train_transformer.py` |
    | "LSTM model not found" | Run `python train_model.py` |
    | "HF API token not configured" | Add token in sidebar settings |
    | "Rate limit exceeded" | Wait 60 seconds or upgrade to Pro |
    | "Model loading (503 error)" | Wait 20 seconds and retry |
    | Out of memory during training | Reduce batch size in config.py |
    | Poor quality output | Adjust temperature or try different engine |
    
    **Performance Tips:**
    - Use GPU for faster transformer training
    - Close other applications during training
    - Use batch processing for multiple reviews
    - Cache models in session state
    
    </div>
    """, unsafe_allow_html=True)
    
    # Technical Details
    st.markdown("### 7. Technical Details")
    st.markdown("""
    <div class='readme-section'>
    
    **LSTM Architecture:**
    - Embedding layer: vocab_size x 64
    - LSTM 1: 128 units, return_sequences=True
    - Dropout: 0.2
    - LSTM 2: 64 units
    - Dropout: 0.2
    - Dense: vocab_size, softmax activation
    
    **Transformer Architecture:**
    - Base: DistilGPT-2
    - Fine-tuned on review dataset
    - Sequence length: 256 tokens
    - Learning rate: 5e-5
    - Epochs: 3-5
    
    **Hugging Face Models:**
    - Primary: meta-llama/Llama-3.2-3B-Instruct
    - Fallback 1: mistralai/Mistral-7B-Instruct-v0.2
    - Fallback 2: HuggingFaceH4/zephyr-7b-beta
    
    **Data Pipeline:**
    1. Raw data collection (Goodreads, synthetic)
    2. Preprocessing (cleaning, filtering)
    3. Tokenization (vocabulary building)
    4. Training (LSTM/Transformer)
    5. Generation (API integration)
    
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.success("Documentation complete! For support, check GitHub issues or contact the development team.")