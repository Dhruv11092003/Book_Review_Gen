"""
scrapers/amazon_scraper.py
─────────────────────────────────────────────────────────────
Scrapes product info and customer reviews from Amazon.

Public API:
    scrape_amazon(url, max_reviews) -> dict
        {
          "item_name"   : str,
          "category"    : str,
          "description" : str,
          "rating"      : float,
          "reviews"     : [ {"rating": int, "text": str}, ... ]
        }
─────────────────────────────────────────────────────────────
"""

"""
scrapers/amazon_scraper.py
─────────────────────────────────────────────────────────────
Scrapes product info and customer reviews from Amazon.

Handles:
  - amazon.com  (US)
  - amazon.in   (India)
  - amazon.co.uk (UK)

Strategy:
  1. Fetch product page → extract name, category, description, rating
  2. Navigate to review pages → extract review text + star rating
  3. Rotate User-Agent headers to avoid blocks
  4. Polite delay between requests

Public API:
    scrape_amazon(url, max_reviews=100) -> dict
─────────────────────────────────────────────────────────────
"""

import re
import time
import requests
from bs4 import BeautifulSoup

# Import settings from config
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SCRAPER_HEADERS, SCRAPER_TIMEOUT, SCRAPE_DELAY_SECONDS


# ── Helpers ───────────────────────────────────────────────────

def _get_page(url: str) -> BeautifulSoup | None:
    """
    Fetch a URL and return a BeautifulSoup object.
    Returns None if the request fails.
    """
    try:
        response = requests.get(
            url,
            headers=SCRAPER_HEADERS,
            timeout=SCRAPER_TIMEOUT
        )
        if response.status_code == 200:
            return BeautifulSoup(response.content, "lxml")
        else:
            print(f"  [Amazon] HTTP {response.status_code} for {url}")
            return None
    except requests.RequestException as e:
        print(f"  [Amazon] Request error: {e}")
        return None


def _extract_asin(url: str) -> str | None:
    """
    Extract the Amazon ASIN (product ID) from any Amazon URL.
    Example: https://amazon.in/dp/B09XYZ123  → 'B09XYZ123'
    """
    # Pattern covers /dp/ASIN and /gp/product/ASIN formats
    match = re.search(r"/(?:dp|gp/product)/([A-Z0-9]{10})", url)
    return match.group(1) if match else None


def _build_review_url(base_url: str, asin: str, page: int = 1) -> str:
    """
    Build the Amazon review page URL for a given ASIN.
    Example: https://www.amazon.in/product-reviews/B09XYZ123?pageNumber=1
    """
    # Extract domain  (amazon.com / amazon.in / amazon.co.uk)
    domain_match = re.search(r"(https?://(?:www\.)?amazon\.[a-z.]+)", base_url)
    domain = domain_match.group(1) if domain_match else "https://www.amazon.com"
    return f"{domain}/product-reviews/{asin}?pageNumber={page}&sortBy=recent"


def _infer_category(soup: BeautifulSoup) -> str:
    """
    Try to infer category from Amazon breadcrumb navigation.
    Falls back to 'Electronics' if not found.
    """
    # Amazon breadcrumb is in <div id="wayfinding-breadcrumbs_feature_div">
    breadcrumb_div = soup.find("div", {"id": "wayfinding-breadcrumbs_feature_div"})
    if breadcrumb_div:
        crumbs = breadcrumb_div.find_all("a")
        if crumbs:
            top_level = crumbs[0].get_text(strip=True)
            # Map Amazon top-level categories to our categories
            mapping = {
                "electronics"       : "Electronics",
                "computers"         : "Electronics",
                "mobiles"           : "Electronics",
                "movies"            : "Movies",
                "music"             : "Movies",
                "books"             : "Books",
                "home"              : "Household Products",
                "kitchen"           : "Household Products",
                "clothing"          : "Fashion & Clothing",
                "fashion"           : "Fashion & Clothing",
                "grocery"           : "Food & Beverages",
                "food"              : "Food & Beverages",
                "beauty"            : "Beauty & Skincare",
                "health"            : "Beauty & Skincare",
                "sports"            : "Sports & Fitness",
                "fitness"           : "Sports & Fitness",
            }
            for key, cat in mapping.items():
                if key in top_level.lower():
                    return cat
    return "Others"


def _rating_to_sentiment(rating: float) -> tuple[str, str]:
    """
    Convert numeric rating to (sentiment, recommendation) labels.
    rating 4-5 → Positive, Yes
    rating 3   → Neutral, Maybe
    rating 1-2 → Negative, No
    """
    if rating >= 4:
        return "Positive", "Yes"
    elif rating == 3:
        return "Neutral", "Maybe"
    else:
        return "Negative", "No"


# ── Product Info Extractor ────────────────────────────────────

def _extract_product_info(soup: BeautifulSoup, url: str) -> dict:
    """
    Extract product name, overall rating, and description
    from the main Amazon product page.
    """
    # Product title
    title_tag = (
        soup.find("span", {"id": "productTitle"}) or
        soup.find("h1", {"id": "title"})
    )
    item_name = title_tag.get_text(strip=True) if title_tag else "Unknown Product"

    # Overall star rating  (e.g. "4.3 out of 5 stars")
    rating_tag = soup.find("span", {"class": "a-icon-alt"})
    rating = 0.0
    if rating_tag:
        rating_text = rating_tag.get_text(strip=True)
        match = re.search(r"([\d.]+)", rating_text)
        if match:
            rating = float(match.group(1))

    # Feature bullets as description
    bullets_div = soup.find("div", {"id": "feature-bullets"})
    description = ""
    if bullets_div:
        bullets = bullets_div.find_all("span", {"class": "a-list-item"})
        description = " ".join(b.get_text(strip=True) for b in bullets[:3])
    if not description:
        # fallback: product description section
        desc_div = soup.find("div", {"id": "productDescription"})
        if desc_div:
            description = desc_div.get_text(strip=True)[:300]

    category = _infer_category(soup)

    return {
        "item_name"   : item_name,
        "category"    : category,
        "description" : description[:300],   # cap at 300 chars
        "rating"      : round(rating),        # rounded to int 1-5
    }


# ── Review Extractor ─────────────────────────────────────────

def _extract_reviews_from_page(soup: BeautifulSoup) -> list[dict]:
    """
    Extract all reviews from a single Amazon review page.
    Returns list of {"rating": int, "text": str}
    """
    reviews = []

    # Each review is in a <div data-hook="review">
    review_divs = soup.find_all("div", {"data-hook": "review"})

    for div in review_divs:
        # Star rating  e.g. "4.0 out of 5 stars"
        star_tag = div.find("i", {"data-hook": "review-star-rating"})
        if not star_tag:
            star_tag = div.find("span", {"class": "a-icon-alt"})
        star_rating = 3  # default neutral
        if star_tag:
            match = re.search(r"([\d.]+)", star_tag.get_text())
            if match:
                star_rating = round(float(match.group(1)))

        # Review body text
        body_tag = div.find("span", {"data-hook": "review-body"})
        if body_tag:
            text = body_tag.get_text(strip=True)
            if len(text) > 20:   # skip very short / empty reviews
                reviews.append({
                    "rating": star_rating,
                    "text"  : text
                })

    return reviews


# ── Public API ────────────────────────────────────────────────

def scrape_amazon(url: str, max_reviews: int = 100) -> dict:
    """
    Main function — scrapes an Amazon product page.

    Parameters
    ----------
    url         : Full Amazon product URL
    max_reviews : Maximum number of reviews to collect

    Returns
    -------
    dict with keys:
        item_name, category, description, rating,
        sentiment, recommendation, reviews (list of dicts),
        source
    """
    print(f"\n[Amazon Scraper] Starting → {url[:80]}...")

    # ── Step 1: Fetch product page ───────────────────────────
    soup = _get_page(url)
    if soup is None:
        print("  [Amazon] Failed to fetch product page.")
        return {}

    product_info = _extract_product_info(soup, url)
    print(f"  [Amazon] Product : {product_info['item_name'][:60]}")
    print(f"  [Amazon] Category: {product_info['category']}")
    print(f"  [Amazon] Rating  : {product_info['rating']}")

    # ── Step 2: Extract ASIN for review pages ────────────────
    asin = _extract_asin(url)
    if not asin:
        print("  [Amazon] Could not extract ASIN — no reviews collected.")
        return {**product_info, "reviews": [], "source": "amazon"}

    # ── Step 3: Paginate through review pages ────────────────
    all_reviews = []
    page = 1

    while len(all_reviews) < max_reviews:
        review_url = _build_review_url(url, asin, page)
        print(f"  [Amazon] Fetching review page {page} → {len(all_reviews)} so far")

        time.sleep(SCRAPE_DELAY_SECONDS)           # polite delay
        review_soup = _get_page(review_url)

        if review_soup is None:
            break

        page_reviews = _extract_reviews_from_page(review_soup)

        if not page_reviews:
            print(f"  [Amazon] No more reviews found at page {page}.")
            break

        all_reviews.extend(page_reviews)
        page += 1

        # Safety cap
        if page > 20:
            break

    # Trim to max
    all_reviews = all_reviews[:max_reviews]

    # ── Step 4: Derive sentiment + recommendation ─────────────
    sentiment, recommendation = _rating_to_sentiment(product_info["rating"])

    print(f"  [Amazon] ✔ Collected {len(all_reviews)} reviews.")

    return {
        "item_name"      : product_info["item_name"],
        "category"       : product_info["category"],
        "description"    : product_info["description"],
        "rating"         : product_info["rating"],
        "sentiment"      : sentiment,
        "recommendation" : recommendation,
        "reviews"        : all_reviews,
        "source"         : "amazon",
    }


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    # Replace with any real Amazon URL to test
    test_url = "https://www.amazon.in/dp/B0CHX3QMBP"
    result = scrape_amazon(test_url, max_reviews=10)
    print("\n── Result ──")
    print(f"  Name     : {result.get('item_name')}")
    print(f"  Category : {result.get('category')}")
    print(f"  Rating   : {result.get('rating')}")
    print(f"  Reviews  : {len(result.get('reviews', []))}")
    if result.get("reviews"):
        print(f"  Sample   : {result['reviews'][0]['text'][:100]}...")