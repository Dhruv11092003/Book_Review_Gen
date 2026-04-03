"""
scrapers/url_router.py
─────────────────────────────────────────────────────────────
Smart URL dispatcher.

Given any product / movie / book URL it:
  1. Detects the domain (amazon, flipkart, imdb, goodreads)
  2. Calls the appropriate scraper
  3. Returns a unified dictionary

Usage:
    from scrapers.url_router import route_url
    result = route_url("https://www.amazon.in/dp/B09XYZ")
─────────────────────────────────────────────────────────────
"""

"""
scrapers/url_router.py
─────────────────────────────────────────────────────────────
Smart URL dispatcher — detects the platform from any URL
and routes it to the correct scraper automatically.

Supported platforms:
  amazon.com / amazon.in / amazon.co.uk  → amazon_scraper
  flipkart.com                           → flipkart_scraper
  imdb.com                               → imdb_scraper
  goodreads.com                          → goodreads_scraper

Public API:
    route_url(url, max_reviews=100) -> dict | None
─────────────────────────────────────────────────────────────
"""

import re

from scrapers.amazon_scraper    import scrape_amazon
from scrapers.flipkart_scraper  import scrape_flipkart
from scrapers.imdb_scraper      import scrape_imdb
from scrapers.goodreads_scraper import scrape_goodreads


# ── Platform detection ────────────────────────────────────────

PLATFORM_PATTERNS = {
    "amazon"    : re.compile(r"amazon\.(com|in|co\.uk|ca|de|fr|es|it|com\.au)", re.I),
    "flipkart"  : re.compile(r"flipkart\.com", re.I),
    "imdb"      : re.compile(r"imdb\.com", re.I),
    "goodreads" : re.compile(r"goodreads\.com", re.I),
}


def detect_platform(url: str) -> str | None:
    """
    Detect which platform a URL belongs to.

    Returns one of: 'amazon', 'flipkart', 'imdb', 'goodreads', or None.

    Examples
    --------
    >>> detect_platform("https://www.amazon.in/dp/B09X")
    'amazon'
    >>> detect_platform("https://www.imdb.com/title/tt0111161/")
    'imdb'
    >>> detect_platform("https://www.google.com")
    None
    """
    for platform, pattern in PLATFORM_PATTERNS.items():
        if pattern.search(url):
            return platform
    return None


# ── Router ────────────────────────────────────────────────────

def route_url(url: str, max_reviews: int = 100) -> dict | None:
    """
    Given any supported URL, detect the platform and call the
    appropriate scraper. Returns a unified result dict.

    Parameters
    ----------
    url         : Product / movie / book URL (any supported platform)
    max_reviews : Max reviews to collect

    Returns
    -------
    Unified dict:
    {
        "item_name"      : str,
        "category"       : str,
        "description"    : str,
        "rating"         : int,     # 1-5
        "sentiment"      : str,     # Positive / Neutral / Negative
        "recommendation" : str,     # Yes / No / Maybe
        "reviews"        : list,    # [{"rating": int, "text": str}, ...]
        "source"         : str,     # amazon / flipkart / imdb / goodreads
        "url"            : str,     # original URL (added by router)
    }
    Returns None if URL is not supported or scraping fails.

    Examples
    --------
    >>> result = route_url("https://www.amazon.in/dp/B09XYZ123")
    >>> print(result["item_name"])
    'Samsung Galaxy S24 Ultra'
    """
    # ── Validate URL format ───────────────────────────────────
    if not url or not url.startswith(("http://", "https://")):
        print(f"[Router] Invalid URL: '{url}'")
        print("  → Make sure the URL starts with http:// or https://")
        return None

    # ── Detect platform ───────────────────────────────────────
    platform = detect_platform(url)

    if platform is None:
        print(f"[Router] Unsupported platform for URL: {url[:80]}")
        print("  → Supported: amazon, flipkart, imdb, goodreads")
        return None

    print(f"[Router] Detected platform: {platform.upper()}")

    # ── Dispatch to correct scraper ───────────────────────────
    scraper_map = {
        "amazon"    : scrape_amazon,
        "flipkart"  : scrape_flipkart,
        "imdb"      : scrape_imdb,
        "goodreads" : scrape_goodreads,
    }

    scraper_fn = scraper_map[platform]

    result = scraper_fn(url, max_reviews=max_reviews)

    if not result:
        print(f"[Router] Scraper returned empty result for {url[:80]}")
        return None

    # Add original URL to result for traceability
    result["url"] = url

    return result


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        test_url = sys.argv[1]
    else:
        # Default test URLs — replace with real ones
        test_url = "https://www.imdb.com/title/tt0111161/"

    print(f"\n Testing URL Router")
    print(f"  URL: {test_url}")
    print("─" * 60)

    result = route_url(test_url, max_reviews=5)

    if result:
        print("\n── Routed Result ──")
        print(f"  Platform    : {result.get('source')}")
        print(f"  Item Name   : {result.get('item_name')}")
        print(f"  Category    : {result.get('category')}")
        print(f"  Description : {result.get('description', '')[:80]}...")
        print(f"  Rating      : {result.get('rating')}/5")
        print(f"  Sentiment   : {result.get('sentiment')}")
        print(f"  Recommend   : {result.get('recommendation')}")
        print(f"  Reviews     : {len(result.get('reviews', []))}")
        if result.get("reviews"):
            print(f"  Sample      : {result['reviews'][0]['text'][:100]}...")
    else:
        print("\n  No result returned.")