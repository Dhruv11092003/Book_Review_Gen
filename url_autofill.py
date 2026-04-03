"""
url_autofill.py
─────────────────────────────────────────────────────────────
Smart form-filler — given any product/movie/book URL,
extracts metadata and returns a pre-filled form dictionary.

Also appends newly scraped reviews to:
    data/enriched/url_enriched_reviews.csv
(so every URL lookup grows the training dataset)

Public API:
    autofill(url: str) -> dict
        {
          "item_name"      : str,
          "category"       : str,
          "description"    : str,
          "rating"         : float,
          "recommendation" : str,   # derived from rating
          "sentiment"      : str,   # derived from rating
          "sample_reviews" : list,
        }

Run directly:
    python url_autofill.py <url>
─────────────────────────────────────────────────────────────
"""

# TODO (Step 7): implement using scrapers/url_router.py
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python url_autofill.py <url>")
    else:
        raise NotImplementedError("Implement in Step 7")
