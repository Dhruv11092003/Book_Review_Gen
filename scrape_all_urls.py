"""
scrape_all_urls.py
─────────────────────────────────────────────────────────────
MASTER BULK SCRAPER — Run this ONE file to scrape everything.

Place this file at:
    review_generator_project/scrape_all_urls.py

Run from CMD inside review_generator_project/:
    python scrape_all_urls.py

What it does:
  1. Loops through ALL URLs below (120+ real URLs)
  2. Routes each to the correct scraper automatically
  3. Flattens reviews into rows with all metadata
  4. Saves per-source CSVs to data/raw/
  5. Saves one combined master CSV to data/processed/combined_reviews.csv
  6. Prints a live progress summary

Estimated time: 20-40 mins (polite delays between requests)
─────────────────────────────────────────────────────────────
"""

import os
import sys
import time
import pandas as pd
from tqdm import tqdm

# ── Path setup ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from scrapers.url_router import route_url
from config import (
    RAW_DIR, PROCESSED_DIR,
    AMAZON_CSV, FLIPKART_CSV, IMDB_CSV, GOODREADS_CSV,
    COMBINED_CSV, DATASET_COLUMNS
)

# ── Ensure output directories exist ──────────────────────────
os.makedirs(RAW_DIR,       exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
#  MASTER URL LIST
#  Format: { "platform": [ (url, category_hint), ... ] }
#
#  category_hint is used ONLY if the scraper cannot auto-detect
#  the category (rare fallback). The scrapers try to detect it
#  automatically from the page itself first.
# ══════════════════════════════════════════════════════════════

URLS = {

    # ──────────────────────────────────────────────────────────
    # AMAZON  (Electronics)
    # ──────────────────────────────────────────────────────────
    "amazon": [

        # ── Smartphones ───────────────────────────────────────
        ("https://www.amazon.in/Samsung-Storage-Display-Camera-Titanium/dp/B0CMDRNXZP",   "Electronics"),
        ("https://www.amazon.in/Apple-iPhone-15-128GB-Black/dp/B0CHX3QMBP",               "Electronics"),
        ("https://www.amazon.in/OnePlus-Emerald-128GB-Storage-Charging/dp/B0CW1KXNXP",    "Electronics"),
        ("https://www.amazon.in/Xiaomi-Storage-Camera-Snapdragon-Charger/dp/B0CS7BWGSP",  "Electronics"),
        ("https://www.amazon.in/POCO-X6-Pro-5G-Smartphone/dp/B0CS2T9KTL",                 "Electronics"),
        ("https://www.amazon.com/Samsung-Smartphone-Unlocked-Android-Titanium/dp/B0CMDRNXZP", "Electronics"),
        ("https://www.amazon.com/Apple-iPhone-15-Pro-Titanium/dp/B0CHX2F5QT",             "Electronics"),
        ("https://www.amazon.com/Google-Pixel-8-Pro-Smartphone/dp/B0CGTJ12Z4",            "Electronics"),

        # ── Laptops ───────────────────────────────────────────
        ("https://www.amazon.in/Apple-MacBook-Laptop-8-core-10-core/dp/B0CQXNTH65",       "Electronics"),
        ("https://www.amazon.in/ASUS-VivoBook-i5-12500H-Windows-M1502IA-EJ741WS/dp/B0BVYBCKG5", "Electronics"),
        ("https://www.amazon.in/HP-Pavilion-i5-1235U-Backlit-fb1049TU/dp/B0BTYRPZ8S",     "Electronics"),
        ("https://www.amazon.in/Lenovo-IdeaPad-82XD003MIN-82XD003MIN/dp/B0BVBK9MBY",      "Electronics"),
        ("https://www.amazon.com/Apple-MacBook-Laptop-chip-32GB/dp/B0CM5JV268",            "Electronics"),
        ("https://www.amazon.com/Dell-XPS-15-9530-Laptop/dp/B0BVMTGVKB",                  "Electronics"),

        # ── Earphones & Audio ─────────────────────────────────
        ("https://www.amazon.in/Sony-WH-1000XM5-Cancelling-Headphones-Multipoint/dp/B09XS7JWHH", "Electronics"),
        ("https://www.amazon.in/boAt-Airdopes-141-Bluetooth-Headset/dp/B09THQHJ2S",        "Electronics"),
        ("https://www.amazon.in/OnePlus-Cancellation-Transparency-Lightning-Earphones/dp/B0CKR57F3D", "Electronics"),
        ("https://www.amazon.com/Apple-AirPods-Pro-2nd-Generation/dp/B0BDHWDR12",          "Electronics"),
        ("https://www.amazon.com/Sony-WF-1000XM5-Wireless-Canceling-Headphones/dp/B0C33XXS56", "Electronics"),

        # ── Smart Watches ─────────────────────────────────────
        ("https://www.amazon.in/Apple-Watch-GPS-Midnight-Aluminium/dp/B0CHX8CXVM",         "Electronics"),
        ("https://www.amazon.in/Samsung-Smartwatch-Bluetooth-Exercise-Tracking/dp/B0C6LHZGCJ", "Electronics"),
        ("https://www.amazon.in/boAt-Smartwatch-Bluetooth-Resistance-Activity/dp/B0CG6TK1P7", "Electronics"),
        ("https://www.amazon.com/Apple-Watch-Series-Smartwatch-Always/dp/B0CHX8CXVM",      "Electronics"),

        # ── Smart TVs ─────────────────────────────────────────
        ("https://www.amazon.in/Samsung-inches-Ultra-Smart-UA55CU7700KLXL/dp/B0C7BWZKG7",  "Electronics"),
        ("https://www.amazon.in/LG-inches-WebOS-ThinQ-55UR7500PSC/dp/B0BZZ1WQHP",          "Electronics"),
        ("https://www.amazon.in/Sony-Bravia-inches-Google-K-55S25B/dp/B09V1M98DL",          "Electronics"),

        # ── Household Products ────────────────────────────────
        ("https://www.amazon.in/Instant-Pot-Duo-Multi-Cooker/dp/B07BNSVNKF",               "Household Products"),
        ("https://www.amazon.in/Philips-HD9252-90-Airfryer-XXL/dp/B07TFQ2VD7",             "Household Products"),
        ("https://www.amazon.in/Pigeon-Favourite-Electric-Kettle/dp/B07VD4MFGV",            "Household Products"),
        ("https://www.amazon.in/Prestige-Nakshatra-Aluminium-Pressure-Cooker/dp/B07B8J9LHF", "Household Products"),
        ("https://www.amazon.in/Dyson-V8-Absolute-Vacuum-Cleaner/dp/B09NTNFPKM",            "Household Products"),
        ("https://www.amazon.com/Instant-Pot-Pro-Programmable/dp/B08HD2PVRK",               "Household Products"),
        ("https://www.amazon.com/Roomba-i7-Wi-Fi-Connected-Self-Emptying/dp/B07GNFZSNR",    "Household Products"),
        ("https://www.amazon.com/Cuisinart-DCC-3200P1-Perfectemp-Programmable/dp/B01N6T5KLM", "Household Products"),

        # ── Fashion & Clothing ────────────────────────────────
        ("https://www.amazon.in/Levi-Mens-Skinny-Jeans-28W/dp/B09NQS7D86",                 "Fashion & Clothing"),
        ("https://www.amazon.in/Allen-Solly-Regular-Men-Shirt/dp/B09M8CXCGS",              "Fashion & Clothing"),
        ("https://www.amazon.in/Nike-Running-Shoes-White-Black/dp/B09TR4V5PG",              "Fashion & Clothing"),
        ("https://www.amazon.com/Levi-501-Original-Fit-Jean/dp/B0759H5VBJ",                 "Fashion & Clothing"),
        ("https://www.amazon.com/Nike-React-Infinity-Running-Shoes/dp/B083QLPNXK",          "Fashion & Clothing"),

        # ── Food & Beverages ──────────────────────────────────
        ("https://www.amazon.in/Sleepwell-Neem-Fresche-Technology-Mattress/dp/B07B5MPYJB",  "Food & Beverages"),
        ("https://www.amazon.com/Orgain-Organic-Protein-Powder-Chocolate/dp/B00J074W7Q",    "Food & Beverages"),
        ("https://www.amazon.com/KIND-Bars-Dark-Chocolate-Nuts/dp/B003XJGOT4",              "Food & Beverages"),
        ("https://www.amazon.com/Quaker-Instant-Oatmeal-Variety-Pack/dp/B0019WKCSU",        "Food & Beverages"),
        ("https://www.amazon.in/Yoga-Bar-Oats-Dark-Chocolate/dp/B07DKQNC4V",               "Food & Beverages"),

        # ── Beauty & Skincare ─────────────────────────────────
        ("https://www.amazon.in/Mamaearth-Onion-Hair-Oil-250ml/dp/B07MSHP3QW",             "Beauty & Skincare"),
        ("https://www.amazon.in/Minimalist-Hyaluronic-Acid-2-Percent/dp/B09P9VGJNS",       "Beauty & Skincare"),
        ("https://www.amazon.in/Cetaphil-Gentle-Skin-Cleanser-500ml/dp/B07NLWF2X3",        "Beauty & Skincare"),
        ("https://www.amazon.com/CeraVe-Moisturizing-Cream-Daily-Moisturizer/dp/B00TTD9BRC", "Beauty & Skincare"),
        ("https://www.amazon.com/Neutrogena-Hydro-Boost-Hyaluronic-Acid/dp/B00NR1YTQO",    "Beauty & Skincare"),
        ("https://www.amazon.com/The-Ordinary-Niacinamide-10-Zinc/dp/B07DM9Q4CS",          "Beauty & Skincare"),

        # ── Sports & Fitness ──────────────────────────────────
        ("https://www.amazon.in/Boldfit-Resistance-Bands-Workout-Exercise/dp/B087L7FGPG",  "Sports & Fitness"),
        ("https://www.amazon.in/Nivia-Storm-Football-Size/dp/B00BKVMHF0",                  "Sports & Fitness"),
        ("https://www.amazon.in/Cosco-CB-150-Badminton-Racket/dp/B01AEFYNBI",              "Sports & Fitness"),
        ("https://www.amazon.com/Bowflex-SelectTech-552-Adjustable-Dumbbells/dp/B001ARYU58", "Sports & Fitness"),
        ("https://www.amazon.com/TRX-Training-Suspension-Trainer-Full-Body/dp/B01MY9UY0H",  "Sports & Fitness"),
    ],

    # ──────────────────────────────────────────────────────────
    # FLIPKART  (Electronics + Household + Fashion)
    # ──────────────────────────────────────────────────────────
    "flipkart": [

        # ── Smartphones ───────────────────────────────────────
        ("https://www.flipkart.com/samsung-galaxy-s24-ultra-5g-titanium-black-256-gb/p/itm7f3f9b6daae78", "Electronics"),
        ("https://www.flipkart.com/apple-iphone-15-black-128-gb/p/itmbf703f1813f13",                       "Electronics"),
        ("https://www.flipkart.com/oneplus-12-flowy-emerald-256-gb/p/itmf0c4c7da98b0b",                   "Electronics"),
        ("https://www.flipkart.com/redmi-note-13-pro-5g-fusion-white-256-gb/p/itmbc0060a5dccd9",           "Electronics"),
        ("https://www.flipkart.com/vivo-v30-aqua-blue-256-gb/p/itm10a74428e5ab2",                         "Electronics"),
        ("https://www.flipkart.com/realme-12-pro-navigator-beige-256-gb/p/itmabf54e23de2a5",               "Electronics"),

        # ── Laptops ───────────────────────────────────────────
        ("https://www.flipkart.com/asus-vivobook-16-intel-core-i5-12th-gen/p/itm60c22b2e62823",            "Electronics"),
        ("https://www.flipkart.com/hp-15s-intel-core-i5-12th-gen-15-6-inch/p/itm60f8d3eb16b20",            "Electronics"),
        ("https://www.flipkart.com/lenovo-ideapad-slim-3-intel-core-i5-12th/p/itm6a1a0dbe4e027",           "Electronics"),
        ("https://www.flipkart.com/apple-macbook-air-apple-m2-8-gb-256-gb-ssd/p/itm6e3b9fcc3b61e",         "Electronics"),

        # ── Audio ─────────────────────────────────────────────
        ("https://www.flipkart.com/sony-wh-1000xm5-bluetooth-headset/p/itm19b96f80c7ba2",                  "Electronics"),
        ("https://www.flipkart.com/boat-airdopes-141-bluetooth-headset/p/itmf0b0cc0ba9d10",                 "Electronics"),

        # ── Household Products ────────────────────────────────
        ("https://www.flipkart.com/philips-hd9252-90-2-65-l-air-fryer/p/itm46d5a8e17a3b0",                 "Household Products"),
        ("https://www.flipkart.com/prestige-iris-plus-3-electric-kettle/p/itm21c7bc77c9296",                "Household Products"),
        ("https://www.flipkart.com/bajaj-rex-600w-mixer-grinder/p/itmczyhvzunhbbwq",                       "Household Products"),
        ("https://www.flipkart.com/lg-8-kg-5-star-inverter-fully-automatic/p/itm6fd36a0bb37b3",             "Household Products"),
        ("https://www.flipkart.com/whirlpool-1-5-ton-3-star-split-ac/p/itmd12ad7fc8cda6",                  "Household Products"),

        # ── Fashion ───────────────────────────────────────────
        ("https://www.flipkart.com/levi-s-men-slim-jeans/p/itm27ecb2e24cb1a",                              "Fashion & Clothing"),
        ("https://www.flipkart.com/nike-men-training-shoes/p/itm2a8c1c73c4b78",                            "Fashion & Clothing"),
        ("https://www.flipkart.com/allen-solly-men-regular-shirt/p/itmefb696459ce02",                       "Fashion & Clothing"),

        # ── Sports ────────────────────────────────────────────
        ("https://www.flipkart.com/cosco-hurricane-pu-football/p/itmez6bvzpd6nf5y",                        "Sports & Fitness"),
        ("https://www.flipkart.com/yonex-gr-303-strung-badminton-racket/p/itmf3e8a1ad52f17",               "Sports & Fitness"),

        # ── Beauty ────────────────────────────────────────────
        ("https://www.flipkart.com/mamaearth-onion-hair-oil-hair-growth/p/itmf38b1bde285bc",               "Beauty & Skincare"),
        ("https://www.flipkart.com/minimalist-hyaluronic-acid-2-b5/p/itm1d91af46c9c3c",                    "Beauty & Skincare"),
    ],

    # ──────────────────────────────────────────────────────────
    # IMDB  (Movies)
    # ──────────────────────────────────────────────────────────
    "imdb": [

        # ── Hollywood Classics ────────────────────────────────
        ("https://www.imdb.com/title/tt0111161/", "Movies"),   # Shawshank Redemption
        ("https://www.imdb.com/title/tt0068646/", "Movies"),   # The Godfather
        ("https://www.imdb.com/title/tt0071562/", "Movies"),   # The Godfather Part II
        ("https://www.imdb.com/title/tt0468569/", "Movies"),   # The Dark Knight
        ("https://www.imdb.com/title/tt0050083/", "Movies"),   # 12 Angry Men
        ("https://www.imdb.com/title/tt0108052/", "Movies"),   # Schindler's List
        ("https://www.imdb.com/title/tt0167260/", "Movies"),   # Return of the King
        ("https://www.imdb.com/title/tt0137523/", "Movies"),   # Fight Club
        ("https://www.imdb.com/title/tt0133093/", "Movies"),   # The Matrix
        ("https://www.imdb.com/title/tt0109830/", "Movies"),   # Forrest Gump

        # ── Recent Blockbusters ───────────────────────────────
        ("https://www.imdb.com/title/tt1517268/", "Movies"),   # Barbie (2023)
        ("https://www.imdb.com/title/tt15398776/", "Movies"),  # Oppenheimer (2023)
        ("https://www.imdb.com/title/tt9362722/", "Movies"),   # Spider-Man No Way Home
        ("https://www.imdb.com/title/tt1745960/", "Movies"),   # Top Gun Maverick
        ("https://www.imdb.com/title/tt3480822/", "Movies"),   # Black Panther
        ("https://www.imdb.com/title/tt4154756/", "Movies"),   # Avengers Infinity War
        ("https://www.imdb.com/title/tt4154796/", "Movies"),   # Avengers Endgame
        ("https://www.imdb.com/title/tt0816692/", "Movies"),   # Interstellar
        ("https://www.imdb.com/title/tt1375666/", "Movies"),   # Inception
        ("https://www.imdb.com/title/tt2582802/", "Movies"),   # Whiplash

        # ── Indian Cinema ─────────────────────────────────────
        ("https://www.imdb.com/title/tt8108198/", "Movies"),   # RRR (2022)
        ("https://www.imdb.com/title/tt6811978/", "Movies"),   # KGF Chapter 2
        ("https://www.imdb.com/title/tt10272386/", "Movies"),  # Pushpa The Rise
        ("https://www.imdb.com/title/tt0154506/", "Movies"),   # Dilwale Dulhania Le Jayenge
        ("https://www.imdb.com/title/tt0816175/", "Movies"),   # 3 Idiots

        # ── Animated / Family ─────────────────────────────────
        ("https://www.imdb.com/title/tt0120737/", "Movies"),   # Fellowship of the Ring
        ("https://www.imdb.com/title/tt0317219/", "Movies"),   # Cars
        ("https://www.imdb.com/title/tt0266543/", "Movies"),   # Finding Nemo
        ("https://www.imdb.com/title/tt0435761/", "Movies"),   # Toy Story 3
        ("https://www.imdb.com/title/tt2380307/", "Movies"),   # Coco

        # ── Thrillers & Drama ────────────────────────────────
        ("https://www.imdb.com/title/tt0114369/", "Movies"),   # Se7en
        ("https://www.imdb.com/title/tt0172495/", "Movies"),   # Gladiator
        ("https://www.imdb.com/title/tt0407887/", "Movies"),   # The Departed
        ("https://www.imdb.com/title/tt1853728/", "Movies"),   # Django Unchained
        ("https://www.imdb.com/title/tt0118799/", "Movies"),   # Life is Beautiful
    ],

    # ──────────────────────────────────────────────────────────
    # GOODREADS  (Books)
    # ──────────────────────────────────────────────────────────
    "goodreads": [

        # ── Self Help & Productivity ──────────────────────────
        ("https://www.goodreads.com/book/show/40121378-atomic-habits",           "Books"),
        ("https://www.goodreads.com/book/show/36072.The_7_Habits_of_Highly_Effective_People", "Books"),
        ("https://www.goodreads.com/book/show/25744928-deep-work",               "Books"),
        ("https://www.goodreads.com/book/show/18077875-the-power-of-habit",      "Books"),
        ("https://www.goodreads.com/book/show/10127019-the-lean-startup",        "Books"),
        ("https://www.goodreads.com/book/show/23692271-sapiens",                 "Books"),
        ("https://www.goodreads.com/book/show/37903770-ikigai",                  "Books"),
        ("https://www.goodreads.com/book/show/56769128-think-again",             "Books"),

        # ── Fiction / Novels ──────────────────────────────────
        ("https://www.goodreads.com/book/show/5907.The_Alchemist",               "Books"),
        ("https://www.goodreads.com/book/show/2.Harry_Potter_and_the_Sorcerer_s_Stone", "Books"),
        ("https://www.goodreads.com/book/show/7624.The_Da_Vinci_Code",           "Books"),
        ("https://www.goodreads.com/book/show/4671.The_Great_Gatsby",            "Books"),
        ("https://www.goodreads.com/book/show/1885.Pride_and_Prejudice",         "Books"),
        ("https://www.goodreads.com/book/show/77203.The_Kite_Runner",            "Books"),
        ("https://www.goodreads.com/book/show/1162740.The_Road",                 "Books"),
        ("https://www.goodreads.com/book/show/18144590-the-fault-in-our-stars",  "Books"),
        ("https://www.goodreads.com/book/show/10818853-gone-girl",               "Books"),
        ("https://www.goodreads.com/book/show/17143.Nineteen_Eighty_Four",       "Books"),

        # ── Business & Finance ────────────────────────────────
        ("https://www.goodreads.com/book/show/44936.Rich_Dad_Poor_Dad",          "Books"),
        ("https://www.goodreads.com/book/show/10483171-the-personal-mba",        "Books"),
        ("https://www.goodreads.com/book/show/4069.Man_s_Search_for_Meaning",    "Books"),
        ("https://www.goodreads.com/book/show/168983.The_Intelligent_Investor",  "Books"),

        # ── Science & Technology ──────────────────────────────
        ("https://www.goodreads.com/book/show/11468377-steve-jobs",              "Books"),
        ("https://www.goodreads.com/book/show/22822858-elon-musk",               "Books"),
        ("https://www.goodreads.com/book/show/29780253-the-innovators",          "Books"),
        ("https://www.goodreads.com/book/show/17255186-the-everything-store",    "Books"),

        # ── Indian Authors ────────────────────────────────────
        ("https://www.goodreads.com/book/show/6969361-2-states",                 "Books"),
        ("https://www.goodreads.com/book/show/5674533-the-3-mistakes-of-my-life", "Books"),
        ("https://www.goodreads.com/book/show/3451174-the-white-tiger",          "Books"),
        ("https://www.goodreads.com/book/show/35133922-the-palace-of-illusions", "Books"),
    ],
}


# ══════════════════════════════════════════════════════════════
#  FLATTEN FUNCTION
#  Converts scraper result dict → list of CSV-ready row dicts
# ══════════════════════════════════════════════════════════════

def flatten_result(result: dict) -> list[dict]:
    """
    Takes a scraper result (which contains a list of reviews)
    and flattens it into individual rows for the CSV dataset.

    Each row = one review with full metadata.

    Example:
        result = {
            "item_name": "iPhone 15",
            "category": "Electronics",
            "rating": 5,
            "reviews": [
                {"rating": 5, "text": "Amazing phone!"},
                {"rating": 4, "text": "Good but expensive"},
            ]
        }
    Becomes 2 rows in the dataset.
    """
    rows = []

    item_name      = result.get("item_name", "")
    category       = result.get("category", "Others")
    description    = result.get("description", "")
    source         = result.get("source", "unknown")

    for review in result.get("reviews", []):
        r = review.get("rating", 3)

        # Derive sentiment and recommendation from individual review rating
        if r >= 4:
            sentiment      = "Positive"
            recommendation = "Yes"
        elif r == 3:
            sentiment      = "Neutral"
            recommendation = "Maybe"
        else:
            sentiment      = "Negative"
            recommendation = "No"

        # Build context prefix (same format preprocess.py expects)
        context_prefix = (
            f"{category.lower()} {sentiment.lower()} "
            f"{r} {recommendation.lower()} "
            f"{item_name.lower()} {description.lower()[:80]}"
        )

        rows.append({
            "source"        : source,
            "category"      : category,
            "item_name"     : item_name,
            "description"   : description,
            "rating"        : r,
            "recommendation": recommendation,
            "sentiment"     : sentiment,
            "review_text"   : review.get("text", ""),
            "context_prefix": context_prefix,
        })

    return rows


# ══════════════════════════════════════════════════════════════
#  MAIN RUNNER
# ══════════════════════════════════════════════════════════════

def run_all_scrapes(urls_dict: dict, max_reviews_per_url: int = 50):
    """
    Loop through every URL, scrape it, flatten results,
    save per-platform CSVs and one combined master CSV.

    Parameters
    ----------
    urls_dict           : Dict of {platform: [(url, category), ...]}
    max_reviews_per_url : How many reviews to collect per URL (default 50)
    """
    print("\n" + "═"*60)
    print("   REVIEW GENERATOR — BULK SCRAPER")
    print("═"*60)

    # Count total URLs
    total_urls = sum(len(v) for v in urls_dict.values())
    print(f"\n  Total URLs to scrape : {total_urls}")
    print(f"  Max reviews per URL  : {max_reviews_per_url}")
    print(f"  Estimated time       : {total_urls * 1.5:.0f}–{total_urls * 3:.0f} mins\n")

    # Per-platform collectors
    platform_rows = {
        "amazon"   : [],
        "flipkart" : [],
        "imdb"     : [],
        "goodreads": [],
    }
    all_rows = []

    # ── Scrape loop ───────────────────────────────────────────
    url_count = 0
    fail_count = 0

    for platform, url_list in urls_dict.items():
        print(f"\n{'─'*60}")
        print(f"  Platform: {platform.upper()}  ({len(url_list)} URLs)")
        print(f"{'─'*60}")

        for url, category_hint in tqdm(url_list, desc=f"  {platform}", ncols=70):
            url_count += 1
            try:
                result = route_url(url, max_reviews=max_reviews_per_url)

                if result and result.get("reviews"):
                    # Override category if scraper returned 'Others' but we have a hint
                    if result.get("category") == "Others" and category_hint:
                        result["category"] = category_hint

                    rows = flatten_result(result)
                    platform_rows[platform].extend(rows)
                    all_rows.extend(rows)

                    print(f"    ✔ [{url_count:03d}] {result.get('item_name','')[:45]:<45} "
                          f"→ {len(rows)} reviews")
                else:
                    fail_count += 1
                    print(f"    ✘ [{url_count:03d}] FAILED or 0 reviews: {url[:60]}")

            except Exception as e:
                fail_count += 1
                print(f"    ✘ [{url_count:03d}] ERROR: {e} | URL: {url[:60]}")

            time.sleep(0.5)   # small buffer between URLs

    # ── Save per-platform CSVs ────────────────────────────────
    print(f"\n{'═'*60}")
    print("  Saving CSVs …")

    platform_csv_map = {
        "amazon"   : AMAZON_CSV,
        "flipkart" : FLIPKART_CSV,
        "imdb"     : IMDB_CSV,
        "goodreads": GOODREADS_CSV,
    }

    for platform, rows in platform_rows.items():
        if rows:
            df = pd.DataFrame(rows)
            df = df.reindex(columns=DATASET_COLUMNS)
            csv_path = platform_csv_map[platform]
            df.to_csv(csv_path, index=False, encoding="utf-8")
            print(f"    ✔ {platform:<12} → {len(df):>5} rows → {csv_path}")
        else:
            print(f"    ⚠ {platform:<12} → 0 rows (all failed)")

    # ── Save combined master CSV ──────────────────────────────
    if all_rows:
        master_df = pd.DataFrame(all_rows)
        master_df = master_df.reindex(columns=DATASET_COLUMNS)
        master_df.drop_duplicates(subset=["review_text"], inplace=True)
        master_df.to_csv(COMBINED_CSV, index=False, encoding="utf-8")
        print(f"\n    ✔ MASTER CSV → {len(master_df):>5} rows → {COMBINED_CSV}")
    else:
        print("\n    ✘ No rows collected — check your internet connection.")

    # ── Final summary ─────────────────────────────────────────
    print(f"\n{'═'*60}")
    print("  SCRAPING COMPLETE")
    print(f"{'═'*60}")
    print(f"  URLs attempted   : {url_count}")
    print(f"  URLs succeeded   : {url_count - fail_count}")
    print(f"  URLs failed      : {fail_count}")
    print(f"  Total rows saved : {len(all_rows)}")
    print(f"\n  Category breakdown:")

    if all_rows:
        master_df = pd.DataFrame(all_rows)
        for cat, count in master_df["category"].value_counts().items():
            bar = "█" * (count // 10)
            print(f"    {cat:<25} {count:>4} rows  {bar}")

    print(f"\n  Next step → run:  python synthetic_generator.py")
    print("═"*60 + "\n")


# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Bulk Review Scraper")
    parser.add_argument(
        "--max",
        type=int,
        default=50,
        help="Max reviews per URL (default: 50)"
    )
    parser.add_argument(
        "--platform",
        type=str,
        default="all",
        choices=["all", "amazon", "flipkart", "imdb", "goodreads"],
        help="Scrape only one platform (default: all)"
    )
    args = parser.parse_args()

    # Build filtered dict WITHOUT mutating global URLS
    if args.platform != "all":
        urls_to_run = {args.platform: URLS[args.platform]}
    else:
        urls_to_run = dict(URLS)   # shallow copy — global never touched

    run_all_scrapes(urls_dict=urls_to_run, max_reviews_per_url=args.max)