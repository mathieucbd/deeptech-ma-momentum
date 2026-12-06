# Deeptech M&A deal flow vs thematic ETF returns

**Status: closed. Dropped on measured results.** After correcting two bugs in the first version, no test finds predictive content: no p-value survives a multiple-testing correction, and the cross-sectional signal is indistinguishable from zero.

## 1. Question

Does M&A deal flow in deeptech, grouped into sectors, lead the returns of the thematic ETFs that track those sectors? Example: does a rise in robotics deal value in month t predict BOTZ returns in month t+1 or later?

## 2. Data

- **Deals.** Capital IQ M&A export provided by a client: 38,655 deals with a total transaction value of at least $50m, announced from January 2018 to July 2025. Licensed, not included. Schema and expected files are in [`data/README.md`](data/README.md).
- **ETFs.** 17 sectors map to 16 thematic ETFs: SOXX, BOTZ, ITA, LIT, ARKG, AIQ, SNSR, IYZ, PRNT, GRID, KRBN, HYDR, FAN, IYJ, XLB, TMET. Monthly adjusted closes from Yahoo Finance, 2018 to 2023.
  - **TMET** has no price data in the window and drops out, so 15 ETFs are tested.
  - **KRBN** starts trading in 2020-07 and **HYDR** in 2021-07, so they have shorter histories.
  - **XLB** (broad materials) proxies two sectors.
- **Public aggregates.** Monthly deal value and deal count per sector, ETF returns and the aligned features are in [`data/public/`](data/public/). The tests rerun from these files without the licensed data.

## 3. Pipeline

```mermaid
flowchart LR
    A["38,655 deals<br/>Capital IQ"] --> B["Text embeddings<br/>target + buyer + description<br/>1536-d"]
    B --> C["UMAP<br/>50-d, cosine"]
    C --> D["HDBSCAN<br/>45 clusters<br/>12,536 noise"]
    D --> E["LLM zero-shot<br/>cluster labels"]
    E --> F["17 deeptech sectors<br/>7,278 deals"]
    F --> G["Monthly deal value<br/>and count per ETF"]
    G --> H["Granger and<br/>cross-sectional tests"]
```

| Step | Notebook / module | Detail |
|---|---|---|
| Cleaning | `1.0` | Column renaming, types, USD values. Drops rows missing date, value, target or buyer. |
| Embeddings, clustering, labels | `2.1` | One text per deal (target, buyer, Capital IQ description) embedded with OpenAI `text-embedding-3-small` (1536 dimensions). Standardized, UMAP to 50 dimensions, HDBSCAN (`min_cluster_size=100`): 45 clusters and 12,536 noise deals. Gemini 2.5 Flash labels each cluster from 50 sampled deals. |
| Taxonomy | `2.1`, `2.2` | 17 clusters get a deeptech sector (7,278 deals, 18.8% of the sample). 27 clusters are labelled non-deeptech (18,664 deals). One cluster of 177 deals came back unlabelled and counts as noise. |
| Monthly series | `3.1` | Deal value and count per sector and month |
| Features | `3.2`, `src/features.py` | Deal value over trailing 1, 3 and 6-month windows ending at month t, differenced, per-ETF z-score |
| Tests | `3.3`, `4.0`, `src/granger_rerun.py` | See below |

Data handling is in Polars. Statistical tests use statsmodels and scipy.

![Sector map](results/figures/sector_map.png)

Each sector is a single HDBSCAN cluster, so the tight blobs above follow from how the taxonomy was built. They show where the sectors sit in embedding space. They are not independent evidence that the labels are right.

## 4. Results

**Verdict: no evidence of predictive content after correction.**

Granger tests (ssr F-test, lags 1 to 6). Under the null, 5% of tests fall below p = 0.05 by chance.

| Test | Tests | p < 0.05 | Expected by chance | Survive BH (FDR 5%) | Survive Holm (5%) | Min p |
|---|---:|---:|---:|---:|---:|---:|
| A. Original grid, call fixed, first-version features | 810 | 19 | 40.5 | 0 | 0 | 0.0068 |
| A. Original grid, call fixed, trailing-window features | 810 | 20 | 40.5 | 0 | 0 | 0.0059 |
| B. Clean test, 3 signals pooled | 270 | 17 | 13.5 | 0 | 0 | 0.0018 |
| B. `logvalue_3m_vs_12m` | 90 | 9 | 4.5 | 0 | 0 | 0.0018 |
| B. `dlogvalue_1m` | 90 | 8 | 4.5 | 0 | 0 | 0.0100 |
| B. `count_3m_vs_12m` | 90 | 0 | 4.5 | 0 | 0 | 0.0516 |

- **A** reruns the grid of the first version: 3 feature windows x 3 return horizons (1, 3, 6 months) x 6 lags x 15 ETFs. The 3- and 6-month return targets overlap month to month, which makes their p-values unreliable. The first-version row reproduces the October 2026 rerun. The trailing-window row uses the corrected features.
- **B** is the clean test. Each signal is known at the end of month t, and the target is the 1-month ETF return, so targets do not overlap. Signals:
  - `dlogvalue_1m`: monthly change in log deal value;
  - `logvalue_3m_vs_12m`: 3-month minus 12-month mean of log deal value;
  - `count_3m_vs_12m`: the same on deal counts.

  16 of the 17 raw hits are in two ETFs, FAN and BOTZ, on neighbouring lags of the same series, so they are not independent. The best result is `logvalue_3m_vs_12m` → FAN at lag 2, p = 0.0018. That is above the smallest Holm threshold of 0.05 / 270 = 0.00019.

Cross-section: each month, rank the 15 ETFs on the signal and compare with the next month's return.

| Signal | Months | Mean IC | IC t-stat | Tercile long/short gross Sharpe |
|---|---:|---:|---:|---:|
| `logvalue_3m_vs_12m` | 60 | 0.025 | 0.78 | 0.38 |
| `dlogvalue_1m` | 65 | 0.025 | 0.73 | 0.22 |
| `count_3m_vs_12m` | 60 | -0.003 | -0.07 | -0.32 |

The Sharpe ratios are before costs, over five years. A Sharpe ratio estimated from five years of data has a standard error of about 0.45, so none of these differ from zero.

How strong are these claims?
- **Strong:** no result survives multiple-testing correction, and raw hit counts are at or near chance.
- **Weak:** "deal flow has no effect". With about 65 monthly observations per ETF, the tests can only detect large effects. A small lead would go unnoticed.

## 5. What went wrong in the first version

1. **The Granger step never produced a p-value.** `statsmodels.tsa.stattools.grangercausalitytests` expects a two-column array `[y, x]` and builds the lags itself. The code passed `y` plus six pre-lagged copies of `x`. All 144 runs failed: 126 with "wrong shape for coefs" and 18 with "insufficient observations". The results file was empty.
2. **The 3- and 6-month features leaked future deals.** They were built from calendar buckets labelled at the start of each period, then left-joined onto monthly rows with missing values filled with 0. The October row therefore held October to December deal value, and the next two rows held 0. With one lag, the November row saw December deals. The look-ahead was up to 2 months for the 3-month feature and 5 months for the 6-month feature. The fix uses trailing sums ending at month t. `tests/test_features.py` checks that the feature at month t changes only with deals dated t or earlier.
3. **The XGBoost step never ran.** A direction classifier on the pooled monthly rows crashed at the train/test split, a Polars date compared with a string, and never produced an accuracy number. It was dropped and is not in the repo. The data could not support it: 809 pooled, cross-correlated rows and a 2022 to 2023 test window covering a single market regime.

The first version's working notes called the Granger results "inconclusive due to sparse data". No test had run, so that conclusion came from a broken test, not from the data. The corrected tests above are the first real result.

## 6. Design limits

These limits apply even after the fixes:

- **Look-ahead in the taxonomy.** Embeddings, UMAP, HDBSCAN and the LLM labels were fit on the full 2018 to 2025 sample. The sector a 2019 deal belongs to was decided with knowledge of 2024 deals.
- **Deal status as of the export date.** The export has no withdrawn or terminated deals, so the sample is conditioned on outcomes that were not known at announcement.
- **Too many tests for the sample.** About 65 monthly observations per ETF, against hundreds of tests.
- **Mapping mismatch.** M&A targets are mostly private companies or small caps that the ETFs do not hold. A sector-level deal count says little about the ETF's holdings.
- **Mega-deals dominate deal value.** The mean deal is $598m against a median of $150m, so a single large deal moves a sector-month.
- **Unvalidated sector labels.** Each sector is one cluster labelled by one LLM call. Nobody checked the labels by hand.
- **Full-sample z-score.** The feature z-score uses the full-sample mean and standard deviation. This does not change a Granger F-test (an affine transform of x), but it would leak into any pooled ML model.
- **Frozen prices.** ETF returns come from one Yahoo Finance download (November 2025). Adjusted prices are revised over time, so a new download gives slightly different numbers.

## 7. What a proper test would need

1. A firm-level event study: acquirer and listed-target returns around announcement, in place of a sector-to-ETF mapping.
2. A point-in-time taxonomy: clusters and labels fit only on deals known at each date.
3. One pre-registered primary test (signal, horizon, lag) before looking at results.
4. A multiple-testing correction on every secondary test.
5. Only if that screen passes: a backtest net of transaction costs, with walk-forward validation.

## 8. Status

Closed. The project was dropped because the corrected tests found no predictive content. No further work is planned.

## 9. Reproduce

```bash
uv sync
uv run python src/granger_rerun.py      # tests A, B, C from data/public/, writes results/*.csv
uv run python tests/test_features.py    # no look-ahead in the trailing-window features
```

Notebooks, from the repo root:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/3_time_series_signal/3.2_feature_engineering.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/3_time_series_signal/3.3_optimal_lag_determination.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/4_validation/4.0_corrected_tests.ipynb
```

| Notebook | Runs from the repo alone? |
|---|---|
| `1.0`, `3.1`, `2.2` | No. They need the licensed export in `data/raw/` or `data/processed/` (see `data/README.md`). |
| `2.1` | Not re-executed. It needs the licensed data and API keys, and re-running changes the LLM labels. Outputs are from the original run. |
| `3.2`, `3.3`, `4.0` | Yes |
