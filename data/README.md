# Data

## Not in the repo (licensed)

The deal data is a Capital IQ M&A export provided by a client through a student trading club. It is licensed and stays local: `data/raw/` and `data/processed/` are git-ignored.

| File | Produced by | Content |
|---|---|---|
| `raw/ma_transactions.csv` | Capital IQ export | 38,655 deals with total transaction value of at least $50m, announced 2018-01-01 to 2025-07-04 |
| `processed/1.1_cleaned_data.csv` | 1.0 | Same deals, standardized columns |
| `processed/2.1_embeddings_vectors.npy` | 2.1 | One 1536-d text embedding per deal |
| `processed/2.2_classified_deals.parquet` | 2.1 | Deals + embedding, UMAP coordinates, HDBSCAN cluster, sector label |

Raw columns used (Capital IQ names):

| Capital IQ column | Renamed to | Type |
|---|---|---|
| All Transactions Announced Date (Including Bids and Letters of Intent) | `announced_date` | date, DD/MM/YYYY |
| Total Transaction Value ($USDmm, Historical rate) | `deal_value_mm` -> `deal_value_usd` | float, USD millions -> USD |
| Target/Issuer | `target_name` | str |
| Buyers/Investors | `buyer_name` | str |
| Transaction Comments | `comments` | str, free-text deal description |
| Transaction Status | `status` | Closed / Announced / Effective, as of the export date |
| CIQ Transaction ID | `transaction_id` | str |

The export has no withdrawn or terminated deals and gives each deal's status at export time, not at announcement.

## In the repo: `public/` (aggregated, monthly)

Everything from notebook 3.2 onward, and `src/granger_rerun.py`, runs from these files alone.

| File | Rows | Content |
|---|---|---|
| `3.1_sector_value_1mo.csv` | 91 months, 2018-01 to 2025-07 | Total deal value (USD) per deeptech sector, one column per sector. July 2025 is a partial month. |
| `3.1_sector_count_1mo.csv` | same | Number of deals per sector |
| `3.2_etf_returns_1mo.csv` | 965 (Date, Ticker) | Returns over 1, 3 and 6 months ending at the row's month, from Yahoo Finance monthly adjusted closes, downloaded once and frozen. 15 sector ETFs plus `^GSPC`, 2018-07 to 2023-12. |
| `3.2_aligned_features_MASTER.csv` | 965 | Returns + deal-value features (trailing 1, 3 and 6-month sums, differenced, per-ETF z-score) |
| `3.2_aligned_features_MASTER_v1_lookahead.csv` | 965 | Features of the first version, where the 3- and 6-month windows look ahead. Kept only for test A in `src/granger_rerun.py`. Do not use. |

Dates are the first day of the month. A row dated 2020-03-01 holds deals announced in March 2020, or the return over March 2020 (close of February to close of March).
