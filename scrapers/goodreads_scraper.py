"""
scrapers/goodreads_scraper.py
─────────────────────────────────────────────────────────────
Scrapes book info and reader reviews from Goodreads.

Public API:
    scrape_goodreads(url, max_reviews) -> dict
─────────────────────────────────────────────────────────────
"""

"""
scrapers/goodreads_scraper.py
─────────────────────────────────────────────────────────────
Scrapes book info and reader reviews from Goodreads.

Handles:
  - goodreads.com/book/show/XXXXX pages
  - Extracts book title, author, description, avg rating
  - Collects individual reader reviews with star ratings

Note:
  Goodreads blocks heavy scraping — we use polite delays
  and scrape only the first few review pages.

Public API:
    scrape_goodreads(url, max_reviews=100) -> dict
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
        print(f"  [Goodreads] HTTP {resp.status_code}")
        return None
    except requests.RequestException as e:
        print(f"  [Goodreads] Request error: {e}")
        return None


def _extract_book_id(url: str) -> str | None:
    """
    Extract Goodreads book ID from URL.
    Example: goodreads.com/book/show/12345.Book_Title → '12345'
    """
    match = re.search(r"/book/show/(\d+)", url)
    return match.group(1) if match else None


def _build_review_url(book_id: str, page: int) -> str:
    """Build Goodreads review page URL."""
    return (
        f"https://www.goodreads.com/book/reviews/{book_id}"
        f"?page={page}&sort=newest"
    )


def _rating_to_sentiment(rating: float) -> tuple[str, str]:
    """Convert 1-5 rating to (sentiment, recommendation)."""
    if rating >= 4:
        return "Positive", "Yes"
    elif rating == 3:
        return "Neutral", "Maybe"
    else:
        return "Negative", "No"


# ── Book Info Extractor ───────────────────────────────────────

def _extract_book_info(soup: BeautifulSoup) -> dict:
    """
    Extract title, description, and rating from a Goodreads book page.
    Goodreads updated their site layout in 2023 — we handle both old + new.
    """
    # ── Title ─────────────────────────────────────────────
    # New layout: <h1 data-testid="bookTitle">
    # Old layout: <h1 id="bookTitle">
    title_tag = (
        soup.find("h1", {"data-testid": "bookTitle"}) or
        soup.find("h1", {"id": "bookTitle"}) or
        soup.find("h1")
    )
    item_name = title_tag.get_text(strip=True) if title_tag else "Unknown Book"

    # ── Description ───────────────────────────────────────
    # New layout: <div data-testid="description">
    # Old layout: <div id="description">
    desc_tag = (
        soup.find("div", {"data-testid": "description"}) or
        soup.find("div", {"id": "description"})
    )
    description = ""
    if desc_tag:
        # Get text from first <span> (usually the visible portion)
        span = desc_tag.find("span")
        description = span.get_text(strip=True) if span else desc_tag.get_text(strip=True)
    description = description[:300]

    # ── Average rating ────────────────────────────────────
    # New layout: <div data-testid="ratingsCount"> sibling has the score
    # Old layout: <span class="value rating">
    rating_tag = (
        soup.find("div", {"class": re.compile("RatingStatistics__rating")}) or
        soup.find("span", {"class": "value rating"}) or
        soup.find("span", {"itemprop": "ratingValue"})
    )
    rating = 3.0
    if rating_tag:
        try:
            rating = float(rating_tag.get_text(strip=True))
        except ValueError:
            pass

    return {
        "item_name"  : item_name,
        "category"   : "Books",        # Goodreads is always Books
        "description": description,
        "rating"     : max(1, min(5, round(rating))),   # already 1-5 scale
    }


# ── Review Extractor ─────────────────────────────────────────

def _extract_reviews_from_page(soup: BeautifulSoup) -> list[dict]:
    """
    Extract reader reviews from a Goodreads page.

    Goodreads review containers: <article class="ReviewCard">  (new)
    or <div class="review">  (old)
    """
    reviews = []

    # ── New layout (2023+) ────────────────────────────────
    new_cards = soup.find_all("article", {"class": re.compile("ReviewCard")})
    if new_cards:
        for card in new_cards:
            # Star rating  — count filled star SVGs or read aria-label
            star_div = card.find("div", {"class": re.compile("ShelfStatus|RatingStars")})
            star_rating = 3
            if star_div:
                aria = star_div.get("aria-label", "")
                match = re.search(r"(\d)", aria)
                if match:
                    star_rating = int(match.group(1))

            # Review body
            body_tag = card.find("div", {"class": re.compile("ReviewText|TruncatedContent")})
            if not body_tag:
                body_tag = card.find("section", {"class": re.compile("ReviewText")})
            body = body_tag.get_text(strip=True) if body_tag else ""

            if len(body) > 20:
                reviews.append({"rating": star_rating, "text": body})
        return reviews

    # ── Old layout (fallback) ─────────────────────────────
    old_cards = soup.find_all("div", {"class": "review"})
    for card in old_cards:
        # Star rating via <span title="X of 5 stars">
        star_tag = card.find("span", {"class": re.compile("staticStars")})
        star_rating = 3
        if star_tag:
            title_text = star_tag.get("title", "")
            match = re.search(r"(\d)", title_text)
            if match:
                star_rating = int(match.group(1))

        # Body
        body_tag = card.find("div", {"class": "reviewText"})
        body = body_tag.get_text(strip=True) if body_tag else ""

        if len(body) > 20:
            reviews.append({"rating": star_rating, "text": body})

    return reviews


# ── Public API ────────────────────────────────────────────────

def scrape_goodreads(url: str, max_reviews: int = 100) -> dict:
    """
    Main function — scrapes a Goodreads book page.

    Parameters
    ----------
    url         : Goodreads book URL
    max_reviews : Maximum reviews to collect

    Returns
    -------
    dict with keys:
        item_name, category, description, rating,
        sentiment, recommendation, reviews (list), source
    """
    print(f"\n[Goodreads Scraper] Starting → {url[:80]}...")

    # ── Step 1: Book info page ───────────────────────────────
    soup = _get_page(url)
    if soup is None:
        print("  [Goodreads] Failed to fetch book page.")
        return {}

    book_info = _extract_book_info(soup)
    print(f"  [Goodreads] Title  : {book_info['item_name'][:60]}")
    print(f"  [Goodreads] Rating : {book_info['rating']}/5")

    # Also try scraping reviews from main page (they're embedded)
    all_reviews = _extract_reviews_from_page(soup)
    print(f"  [Goodreads] Found {len(all_reviews)} reviews on main page")

    # ── Step 2: Paginate if we need more ─────────────────────
    book_id = _extract_book_id(url)
    page    = 2

    while book_id and len(all_reviews) < max_reviews:
        review_url = _build_review_url(book_id, page)
        print(f"  [Goodreads] Review page {page} → {len(all_reviews)} so far")

        time.sleep(SCRAPE_DELAY_SECONDS + 1)    # extra polite on Goodreads
        review_soup = _get_page(review_url)

        if review_soup is None:
            break

        page_reviews = _extract_reviews_from_page(review_soup)

        if not page_reviews:
            print("  [Goodreads] No more reviews.")
            break

        all_reviews.extend(page_reviews)
        page += 1

        if page > 10:      # Goodreads blocks heavy scraping — cap at 10 pages
            break

    all_reviews = all_reviews[:max_reviews]
    sentiment, recommendation = _rating_to_sentiment(book_info["rating"])

    print(f"  [Goodreads] ✔ Collected {len(all_reviews)} reviews.")

    return {
        "item_name"      : book_info["item_name"],
        "category"       : "Books",
        "description"    : book_info["description"],
        "rating"         : book_info["rating"],
        "sentiment"      : sentiment,
        "recommendation" : recommendation,
        "reviews"        : all_reviews,
        "source"         : "goodreads",
    }


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    # Atomic Habits
    test_url = "https://www.goodreads.com/book/show/40121378-atomic-habits"
    result = scrape_goodreads(test_url, max_reviews=10)
    print("\n── Result ──")
    print(f"  Title   : {result.get('item_name')}")
    print(f"  Reviews : {len(result.get('reviews', []))}")
    if result.get("reviews"):
        print(f"  Sample  : {result['reviews'][0]['text'][:120]}...")