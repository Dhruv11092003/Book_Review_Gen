"""
scrapers/imdb_scraper.py
─────────────────────────────────────────────────────────────
Scrapes movie info and user reviews from IMDb.

Public API:
    scrape_imdb(url, max_reviews) -> dict
─────────────────────────────────────────────────────────────
"""
"""
scrapers/imdb_scraper.py
─────────────────────────────────────────────────────────────
Scrapes movie info and user reviews from IMDb.

Handles:
  - IMDb title pages   (imdb.com/title/ttXXXXXXX/)
  - IMDb review pages  (imdb.com/title/ttXXXXXXX/reviews)

Extracts:
  - Movie/show title
  - Genre (mapped to our category = "Movies")
  - Plot summary as description
  - Overall IMDb rating
  - User reviews with individual star ratings

Public API:
    scrape_imdb(url, max_reviews=100) -> dict
─────────────────────────────────────────────────────────────
"""

import re
import time
import requests
from bs4 import BeautifulSoup

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SCRAPER_HEADERS, SCRAPER_TIMEOUT, SCRAPE_DELAY_SECONDS


# ── Helpers ───────────────────────────────────────────────────

def _get_page(url: str) -> BeautifulSoup | None:
    """Fetch URL → BeautifulSoup. Returns None on failure."""
    try:
        resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=SCRAPER_TIMEOUT)
        if resp.status_code == 200:
            return BeautifulSoup(resp.content, "lxml")
        print(f"  [IMDb] HTTP {resp.status_code}")
        return None
    except requests.RequestException as e:
        print(f"  [IMDb] Request error: {e}")
        return None


def _extract_title_id(url: str) -> str | None:
    """
    Extract IMDb title ID (e.g. tt0111161) from any IMDb URL.
    """
    match = re.search(r"/title/(tt\d+)", url)
    return match.group(1) if match else None


def _build_review_url(title_id: str, pagination_key: str = "") -> str:
    """
    Build IMDb review page URL.
    IMDb uses a 'paginationKey' query param for loading more reviews.
    """
    base = f"https://www.imdb.com/title/{title_id}/reviews"
    if pagination_key:
        return f"{base}?paginationKey={pagination_key}"
    return base


def _rating_to_sentiment(rating: float) -> tuple[str, str]:
    """Convert IMDb-style rating (1-10) or normalised (1-5) to labels."""
    # Normalise IMDb 1-10 scale to 1-5
    if rating > 5:
        normalised = round(rating / 2)
    else:
        normalised = round(rating)

    if normalised >= 4:
        return "Positive", "Yes"
    elif normalised == 3:
        return "Neutral", "Maybe"
    else:
        return "Negative", "No"


# ── Product Info Extractor ────────────────────────────────────

def _extract_movie_info(soup: BeautifulSoup) -> dict:
    """
    Extract title, description, and rating from IMDb title page.
    """
    # Movie title  — IMDb uses <h1> with data-testid="hero__pageTitle"
    title_tag = (
        soup.find("h1", {"data-testid": "hero__pageTitle"}) or
        soup.find("h1", {"class": re.compile("TitleHeader")}) or
        soup.find("h1")
    )
    item_name = title_tag.get_text(strip=True) if title_tag else "Unknown Movie"

    # Plot summary
    plot_tag = (
        soup.find("span", {"data-testid": "plot-l"}) or
        soup.find("span", {"data-testid": "plot-xl"}) or
        soup.find("div",  {"class": re.compile("summary_text")})
    )
    description = plot_tag.get_text(strip=True) if plot_tag else ""

    # IMDb rating  (e.g. "8.7")
    rating_tag = (
        soup.find("span", {"class": re.compile("AggregateRatingButton__RatingScore")}) or
        soup.find("div",  {"data-testid": "hero-rating-bar__aggregate-rating__score"})
    )
    rating = 7.0  # default
    if rating_tag:
        try:
            rating = float(rating_tag.get_text(strip=True).split("/")[0])
        except ValueError:
            pass

    # Convert IMDb 1-10 → 1-5 scale
    rating_1_5 = max(1, min(5, round(rating / 2)))

    return {
        "item_name"  : item_name,
        "category"   : "Movies",          # IMDb is always Movies
        "description": description[:300],
        "rating"     : rating_1_5,
    }


# ── Review Extractor ─────────────────────────────────────────

def _extract_reviews_from_page(soup: BeautifulSoup) -> tuple[list[dict], str]:
    """
    Extract reviews from one IMDb review page.

    Returns:
        (list of review dicts, next_pagination_key or "")
    """
    reviews = []

    # Each review is in <div class="review-container">
    containers = soup.find_all("div", {"class": "review-container"})

    for container in containers:
        # Individual star rating  (e.g. "8/10")
        star_tag = container.find("span", {"class": "rating-other-user-rating"})
        star_rating = 3
        if star_tag:
            spans = star_tag.find_all("span")
            if spans:
                try:
                    raw = float(spans[0].get_text(strip=True))
                    # IMDb user ratings are 1-10 → normalise to 1-5
                    star_rating = max(1, min(5, round(raw / 2)))
                except ValueError:
                    pass

        # Review title
        title_tag = container.find("a", {"class": "title"})
        title = title_tag.get_text(strip=True) if title_tag else ""

        # Review body
        body_tag = container.find("div", {"class": "text show-more__control"})
        if not body_tag:
            body_tag = container.find("div", {"class": "content"})
        body = body_tag.get_text(strip=True) if body_tag else ""

        full_text = f"{title}. {body}".strip(". ").strip()
        if len(full_text) > 20:
            reviews.append({
                "rating": star_rating,
                "text"  : full_text,
            })

    # Next page key  (IMDb uses a load-more button with data-key)
    load_more = soup.find("div", {"class": "load-more-data"})
    next_key  = load_more.get("data-key", "") if load_more else ""

    return reviews, next_key


# ── Public API ────────────────────────────────────────────────

def scrape_imdb(url: str, max_reviews: int = 100) -> dict:
    """
    Main function — scrapes an IMDb title page.

    Parameters
    ----------
    url         : IMDb title URL  (e.g. https://www.imdb.com/title/tt0111161/)
    max_reviews : Maximum reviews to collect

    Returns
    -------
    dict with keys:
        item_name, category, description, rating,
        sentiment, recommendation, reviews (list), source
    """
    print(f"\n[IMDb Scraper] Starting → {url[:80]}...")

    # ── Step 1: Movie info page ──────────────────────────────
    soup = _get_page(url)
    if soup is None:
        print("  [IMDb] Failed to fetch title page.")
        return {}

    movie_info = _extract_movie_info(soup)
    print(f"  [IMDb] Title    : {movie_info['item_name'][:60]}")
    print(f"  [IMDb] Rating   : {movie_info['rating']}/5")

    # ── Step 2: Extract title ID for review URL ──────────────
    title_id = _extract_title_id(url)
    if not title_id:
        print("  [IMDb] Could not extract title ID. No reviews.")
        return {**movie_info, "reviews": [], "source": "imdb"}

    # ── Step 3: Scrape review pages ──────────────────────────
    all_reviews  = []
    pagination_key = ""

    while len(all_reviews) < max_reviews:
        review_url = _build_review_url(title_id, pagination_key)
        print(f"  [IMDb] Fetching reviews → {len(all_reviews)} so far")

        time.sleep(SCRAPE_DELAY_SECONDS)
        review_soup = _get_page(review_url)

        if review_soup is None:
            break

        page_reviews, pagination_key = _extract_reviews_from_page(review_soup)

        if not page_reviews:
            print("  [IMDb] No more reviews found.")
            break

        all_reviews.extend(page_reviews)

        if not pagination_key:          # no more pages
            break

    all_reviews = all_reviews[:max_reviews]
    sentiment, recommendation = _rating_to_sentiment(movie_info["rating"])

    print(f"  [IMDb] ✔ Collected {len(all_reviews)} reviews.")

    return {
        "item_name"      : movie_info["item_name"],
        "category"       : "Movies",
        "description"    : movie_info["description"],
        "rating"         : movie_info["rating"],
        "sentiment"      : sentiment,
        "recommendation" : recommendation,
        "reviews"        : all_reviews,
        "source"         : "imdb",
    }


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    # The Shawshank Redemption
    test_url = "https://www.imdb.com/title/tt0111161/"
    result = scrape_imdb(test_url, max_reviews=10)
    print("\n── Result ──")
    print(f"  Title   : {result.get('item_name')}")
    print(f"  Reviews : {len(result.get('reviews', []))}")
    if result.get("reviews"):
        print(f"  Sample  : {result['reviews'][0]['text'][:120]}...")