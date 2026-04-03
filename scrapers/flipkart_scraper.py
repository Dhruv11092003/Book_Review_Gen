"""
scrapers/flipkart_scraper.py
─────────────────────────────────────────────────────────────
Scrapes product info and customer reviews from Flipkart.

Public API:
    scrape_flipkart(url, max_reviews) -> dict
─────────────────────────────────────────────────────────────
"""

"""
scrapers/flipkart_scraper.py
─────────────────────────────────────────────────────────────
Scrapes product info and customer reviews from Flipkart.

Handles:
  - flipkart.com product pages
  - Extracts product name, category, description,
    overall rating, individual reviews

Public API:
    scrape_flipkart(url, max_reviews=100) -> dict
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
    """Fetch a URL and return BeautifulSoup. Returns None on failure."""
    try:
        resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=SCRAPER_TIMEOUT)
        if resp.status_code == 200:
            return BeautifulSoup(resp.content, "lxml")
        print(f"  [Flipkart] HTTP {resp.status_code}")
        return None
    except requests.RequestException as e:
        print(f"  [Flipkart] Request error: {e}")
        return None


def _infer_category(soup: BeautifulSoup, url: str) -> str:
    """
    Infer category from Flipkart breadcrumb or URL path.
    """
    # Try breadcrumb first
    breadcrumb = soup.find("div", {"class": re.compile("_1MR4o5")})
    if breadcrumb:
        crumb_text = breadcrumb.get_text(strip=True).lower()
    else:
        crumb_text = url.lower()

    mapping = {
        "mobile"     : "Electronics",
        "laptop"     : "Electronics",
        "electronic" : "Electronics",
        "tv"         : "Electronics",
        "camera"     : "Electronics",
        "movie"      : "Movies",
        "book"       : "Books",
        "home"       : "Household Products",
        "kitchen"    : "Household Products",
        "furniture"  : "Household Products",
        "clothing"   : "Fashion & Clothing",
        "fashion"    : "Fashion & Clothing",
        "shoe"       : "Fashion & Clothing",
        "grocery"    : "Food & Beverages",
        "food"       : "Food & Beverages",
        "beauty"     : "Beauty & Skincare",
        "skincare"   : "Beauty & Skincare",
        "sport"      : "Sports & Fitness",
        "fitness"    : "Sports & Fitness",
    }
    for key, cat in mapping.items():
        if key in crumb_text:
            return cat
    return "Others"


def _rating_to_sentiment(rating: float) -> tuple[str, str]:
    """Convert numeric rating to (sentiment, recommendation)."""
    if rating >= 4:
        return "Positive", "Yes"
    elif rating == 3:
        return "Neutral", "Maybe"
    else:
        return "Negative", "No"


# ── Product Info Extractor ────────────────────────────────────

def _extract_product_info(soup: BeautifulSoup, url: str) -> dict:
    """
    Extract product name, rating, and description from Flipkart
    product page HTML.

    Flipkart's CSS class names change occasionally — we try
    multiple selectors as fallbacks.
    """
    # Product title  (Flipkart uses class patterns like _35KyD6 or G6XhRU)
    title_tag = (
        soup.find("span", {"class": re.compile("B_NuCI|_35KyD6|G6XhRU")}) or
        soup.find("h1") or
        soup.find("title")
    )
    item_name = title_tag.get_text(strip=True) if title_tag else "Unknown Product"
    # Remove site name suffix if present
    item_name = item_name.replace("- Buy", "").split("|")[0].strip()

    # Overall star rating  (div with class _3LWZlK or _1lRcqv)
    rating_tag = soup.find("div", {"class": re.compile("_3LWZlK|_1lRcqv|_2d4LTz")})
    rating = 3.0
    if rating_tag:
        try:
            rating = float(rating_tag.get_text(strip=True))
        except ValueError:
            pass

    # Description from highlights section
    highlights = soup.find("div", {"class": re.compile("_2418kt|_1AtVbE|_3Djpdu")})
    description = ""
    if highlights:
        items = highlights.find_all("li")
        description = " ".join(li.get_text(strip=True) for li in items[:3])
    if not description:
        # Fallback: meta description tag
        meta = soup.find("meta", {"name": "description"})
        if meta:
            description = meta.get("content", "")[:300]

    category = _infer_category(soup, url)

    return {
        "item_name"  : item_name[:200],
        "category"   : category,
        "description": description[:300],
        "rating"     : round(rating),
    }


# ── Review Extractor ─────────────────────────────────────────

def _build_review_url(url: str, page: int) -> str:
    """
    Build Flipkart review URL.
    Flipkart review pages use ?page=N appended to the product URL.
    """
    # Strip existing query params and append review section
    base = url.split("?")[0]
    return f"{base}?sortOrder=MOST_HELPFUL&page={page}#productReviewsSection"


def _extract_reviews_from_page(soup: BeautifulSoup) -> list[dict]:
    """
    Extract reviews from a single Flipkart review page.

    Flipkart review containers typically use class _16PBlm or t-ZTKy.
    Each review has a star rating (._3LWZlK) and body text (._6K-7Co or .t-ZTKy).
    """
    reviews = []

    # Review containers
    review_containers = soup.find_all("div", {"class": re.compile("_16PBlm|col|_2wzgFH")})

    for container in review_containers:
        # Star rating
        star_tag = container.find("div", {"class": re.compile("_3LWZlK|_1BLPMq")})
        star_rating = 3
        if star_tag:
            try:
                star_rating = int(float(star_tag.get_text(strip=True)))
            except ValueError:
                pass

        # Review title
        title_tag = container.find("p", {"class": re.compile("_2-N8zT|_2Qbouz")})
        title_text = title_tag.get_text(strip=True) if title_tag else ""

        # Review body
        body_tag = container.find("div", {"class": re.compile("_6K-7Co|t-ZTKy|qwjRop")})
        if not body_tag:
            body_tag = container.find("p", {"class": re.compile("_6K-7Co|t-ZTKy")})

        body_text = ""
        if body_tag:
            body_text = body_tag.get_text(strip=True)

        # Combine title + body for richer review text
        full_text = f"{title_text}. {body_text}".strip(". ").strip()

        if len(full_text) > 20:
            reviews.append({
                "rating": star_rating,
                "text"  : full_text,
            })

    return reviews


# ── Public API ────────────────────────────────────────────────

def scrape_flipkart(url: str, max_reviews: int = 100) -> dict:
    """
    Main function — scrapes a Flipkart product page.

    Parameters
    ----------
    url         : Full Flipkart product URL
    max_reviews : Maximum number of reviews to collect

    Returns
    -------
    dict with keys:
        item_name, category, description, rating,
        sentiment, recommendation, reviews (list), source
    """
    print(f"\n[Flipkart Scraper] Starting → {url[:80]}...")

    # ── Step 1: Product page ─────────────────────────────────
    soup = _get_page(url)
    if soup is None:
        print("  [Flipkart] Failed to fetch product page.")
        return {}

    product_info = _extract_product_info(soup, url)
    print(f"  [Flipkart] Product : {product_info['item_name'][:60]}")
    print(f"  [Flipkart] Category: {product_info['category']}")
    print(f"  [Flipkart] Rating  : {product_info['rating']}")

    # ── Step 2: Paginate review pages ────────────────────────
    all_reviews = []
    page = 1

    while len(all_reviews) < max_reviews:
        review_url = _build_review_url(url, page)
        print(f"  [Flipkart] Review page {page} → {len(all_reviews)} so far")

        time.sleep(SCRAPE_DELAY_SECONDS)
        review_soup = _get_page(review_url)

        if review_soup is None:
            break

        page_reviews = _extract_reviews_from_page(review_soup)

        if not page_reviews:
            print(f"  [Flipkart] No reviews on page {page}. Stopping.")
            break

        all_reviews.extend(page_reviews)
        page += 1

        if page > 20:
            break

    all_reviews = all_reviews[:max_reviews]
    sentiment, recommendation = _rating_to_sentiment(product_info["rating"])

    print(f"  [Flipkart] ✔ Collected {len(all_reviews)} reviews.")

    return {
        "item_name"      : product_info["item_name"],
        "category"       : product_info["category"],
        "description"    : product_info["description"],
        "rating"         : product_info["rating"],
        "sentiment"      : sentiment,
        "recommendation" : recommendation,
        "reviews"        : all_reviews,
        "source"         : "flipkart",
    }


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    test_url = "https://www.flipkart.com/samsung-galaxy-s24/p/itm123"
    result = scrape_flipkart(test_url, max_reviews=10)
    print("\n── Result ──")
    print(f"  Name    : {result.get('item_name')}")
    print(f"  Reviews : {len(result.get('reviews', []))}")