"""
data_collection.py
─────────────────────────────────────────────────────────────
Orchestrator — runs all data collection steps in order:

  Step 1 → scrape_all()        : calls all 4 scrapers,
                                  saves to data/raw/*.csv
  Step 2 → generate_synthetic(): calls synthetic_generator,
                                  saves to data/raw/synthetic_reviews.csv
  Step 3 → combine()           : merges all CSVs,
                                  saves to data/processed/combined_reviews.csv

Run directly:
    python data_collection.py
─────────────────────────────────────────────────────────────
"""

# TODO (Step 2D): implement after scrapers + synthetic_generator are ready
if __name__ == "__main__":
    raise NotImplementedError("Implement in Step 2D")
