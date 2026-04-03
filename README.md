# ✍️ AI Review Generator

A Generative AI system that produces natural-language product/movie/book
reviews using an LSTM model trained on real + synthetic review data.

---

## Project Structure

```
review_generator_project/
├── data/
│   ├── raw/              ← Scraped + synthetic CSVs
│   ├── processed/        ← Cleaned + tokenised data
│   └── enriched/         ← URL-enriched live data
├── model/                ← Saved model + tokenizer
├── scrapers/             ← One scraper per platform
├── config.py             ← All settings in one place
├── data_collection.py    ← Orchestrates data pipeline
├── synthetic_generator.py← Template-based data gen
├── preprocess.py         ← Text cleaning pipeline
├── tokenize_sequences.py ← N-gram sequence builder
├── train_model.py        ← LSTM model + training
├── evaluate_model.py     ← Loss curves + sample output
├── generate_review.py    ← Inference engine
├── url_autofill.py       ← Auto-fill form from URL
└── app.py                ← Streamlit UI
```

---

## Setup

```bash
# 1. Clone / unzip the project
cd review_generator_project

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate      # Mac / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data
python -c "import nltk; nltk.download('all')"
```

---

## Build Steps (run in order)

| Step | Command | Output |
|------|---------|--------|
| 2A | Already done via `init_project.py` | `config.py` |
| 2B | Implement scrapers | `data/raw/*.csv` |
| 2C | `python synthetic_generator.py` | `data/raw/synthetic_reviews.csv` |
| 2D | `python data_collection.py` | `data/processed/combined_reviews.csv` |
| 3  | `python preprocess.py` | `data/processed/cleaned_reviews.csv` |
| 4  | `python tokenize_sequences.py` | `data/processed/processed_data.pkl` |
| 5  | `python train_model.py` | `model/lstm_model.h5` |
| 6  | `python evaluate_model.py` | loss/accuracy plots |
| 7  | `python generate_review.py` | sample reviews in console |
| 8  | `streamlit run app.py` | web UI at localhost:8501 |

---

## Supported Categories
- Electronics
- Movies
- Books
- Household Products
- Fashion & Clothing
- Food & Beverages
- Beauty & Skincare
- Sports & Fitness
- Others

## Supported Sources
- Amazon
- Flipkart
- IMDb
- Goodreads

---

## Tech Stack
| Purpose | Library |
|---------|---------|
| Data | pandas, numpy |
| NLP | nltk, contractions |
| ML | TensorFlow / Keras |
| Scraping | requests, BeautifulSoup4, fake-useragent |
| UI | Streamlit |
| Visualisation | matplotlib, seaborn |
