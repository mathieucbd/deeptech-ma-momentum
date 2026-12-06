"""Paths and the sector-to-ETF map shared by notebooks and scripts."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Licensed Capital IQ export and its deal-level derivatives (git-ignored).
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
CLASSIFIED_DEALS = PROCESSED_DIR / "2.2_classified_deals.parquet"

# Aggregated monthly series, committed so the tests rerun without the licensed data.
PUBLIC_DIR = REPO_ROOT / "data" / "public"
SECTOR_VALUE_1MO = PUBLIC_DIR / "3.1_sector_value_1mo.csv"
SECTOR_COUNT_1MO = PUBLIC_DIR / "3.1_sector_count_1mo.csv"
ETF_RETURNS = PUBLIC_DIR / "3.2_etf_returns_1mo.csv"
FEATURES_MASTER = PUBLIC_DIR / "3.2_aligned_features_MASTER.csv"
# Features of the first version (calendar 3mo/6mo buckets, look-ahead). Kept only to
# run test A in granger_rerun.py on the first-version features.
FEATURES_MASTER_V1 = PUBLIC_DIR / "3.2_aligned_features_MASTER_v1_lookahead.csv"

RESULTS_DIR = REPO_ROOT / "results"

BENCHMARK_TICKER = "^GSPC"

# Deeptech sector (LLM label) -> thematic ETF. XLB proxies two sectors.
SECTOR_TICKER = {
    "Green Hydrogen Infrastructure": "HYDR",
    "Communications and Networks, including 5G": "IYZ",
    "Energy Transition Metals": "TMET",
    "Robotics": "BOTZ",
    "Aerospace Defense Systems Integration": "ITA",
    "Internet of Things, W3C, Semantic Web": "SNSR",
    "Artificial Intelligence and Machine Learning, including Big Data": "AIQ",
    "Semiconductors (microchips)": "SOXX",
    "Advanced Battery Chemistry / Storage": "LIT",
    "Additive Manufacturing / 3D Printing": "PRNT",
    "Solar Grid Optimization / Smart Grid": "GRID",
    "Gene Therapy / CRISPR": "ARKG",
    "Carbon Capture & Storage (CCS) / Geoengineering": "KRBN",
    "High-Performance Composites & Ceramics": "XLB",
    "Functional Surfaces & Coatings": "XLB",
    "Precision Machining and Metrology": "IYJ",
    "Offshore Wind Farm Development": "FAN",
}
