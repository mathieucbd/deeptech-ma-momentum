# Predicting deeptech sector returns from M&A deal flow

When acquirers pile into a technology (robotics, batteries, offshore wind), do listed companies in that sector outperform afterwards? This project builds a deeptech sector taxonomy from 38,655 M&A deals with text embeddings and an LLM, then tests whether a sector's deal flow predicts its future returns, using thematic ETFs as the tradable proxy for each sector.

**Short answer: no.** Once two bugs in the first version were fixed, no test survives a multiple-testing correction, and the cross-sectional signal is indistinguishable from zero. The project is closed.

| | |
|---|---|
| **Data** | 38,655 Capital IQ deals ≥ $50m, 2018 to mid-2025 (licensed, not included) · sector returns proxied by 15 thematic ETFs, monthly, 2018 to 2023 |
| **Taxonomy** | OpenAI embeddings → UMAP → HDBSCAN → Gemini cluster labels → 17 deeptech sectors, 7,278 deals |
| **Tests** | Granger causality per ETF, monthly cross-sectional IC and long/short |
| **Result** | 0 of 1,890 Granger tests survive correction · best cross-sectional IC 0.025 (t = 0.78) |
| **Stack** | Python, Polars, statsmodels, scipy, umap-learn, hdbscan, uv |

---

## From deal descriptions to sectors

Each deal has a free-text description in Capital IQ. Combined with the target and buyer names, it becomes one embedding per deal. Clustering those embeddings groups deals by what the companies actually do, and an LLM names each cluster.

```mermaid
flowchart LR
    A["38,655 deals"] --> B["Embeddings<br/>1536-d"]
    B --> C["UMAP<br/>50-d"]
    C --> D["HDBSCAN<br/>45 clusters"]
    D --> E["LLM labels"]
    E --> F["17 deeptech sectors<br/>7,278 deals"]
    F --> G["Monthly deal flow<br/>per ETF"]
    G --> H["Tests"]
```

Of the 45 clusters, 17 are deeptech sectors. Each sector's returns are proxied by the closest thematic ETF (robotics by BOTZ, semiconductors by SOXX, offshore wind by FAN, and so on). 27 clusters are other industries, and about a third of deals are too diffuse to cluster.

![17 deeptech sectors in embedding space](results/figures/sector_map.png)

*Each panel highlights one sector's deals against all others. The blobs are tight by construction (each sector is one cluster), so the map shows where sectors sit, not that the labels are right.*

## Results

The signal is the change in a sector's deal value (or deal count), known at the end of month t. The target is the sector's return, through its ETF, in the following months.

**Granger tests.** If deal flow has no predictive content, about 5% of tests still come out below p = 0.05 by chance. That is roughly what happens, and nothing survives a correction for the number of tests run.

| Test | Tests | p < 0.05 | Expected by chance | Survive correction |
|---|---:|---:|---:|---:|
| Clean test: 3 signals, 1-month returns, lags 1 to 6 | 270 | 17 | 13.5 | 0 |
| Original grid, corrected features | 810 | 20 | 40.5 | 0 |
| Original grid, first-version features | 810 | 19 | 40.5 | 0 |

![p-values of the clean test](results/figures/test_b_pvalues.png)

*Under no effect, p-values are uniform. There is no pile-up near zero.*

The few low p-values cluster in two ETFs (FAN and BOTZ) on neighbouring lags of the same series, so they are one or two weak leads, not 16 pieces of evidence. The best one (p = 0.0018) is about ten times above the Holm threshold for 270 tests.

**Cross-section.** Each month, rank the 15 ETFs on the signal and compare with next month's return.

| Signal | Mean IC | t-stat | Long/short Sharpe (gross) |
|---|---:|---:|---:|
| 3-month vs 12-month deal value | 0.025 | 0.78 | 0.38 |
| Monthly change in deal value | 0.025 | 0.73 | 0.22 |
| 3-month vs 12-month deal count | −0.003 | −0.07 | −0.32 |

With five years of data, a Sharpe ratio has a standard error of about 0.45, so none of these differ from zero, and they are before costs.

**How far the conclusion goes.** The strong claim is that there is no detectable signal: nothing survives correction and hit counts sit at chance. The weak claim would be that deal flow has no effect at all. With about 65 monthly observations per ETF, these tests only catch large effects.

## What went wrong in the first version

The first version never produced a test result. Rebuilding it showed why:

1. **The Granger tests never ran.** `grangercausalitytests` expects a two-column `[y, x]` array and builds the lags itself. The code passed pre-lagged copies of `x`, and all 144 runs failed: 126 with "wrong shape for coefs", 18 with "insufficient observations". The results file was empty.
2. **The 3- and 6-month features saw the future.** They came from calendar buckets labelled at the start of each period and joined onto monthly rows. The October row held October to December deals, so with one lag the November row already knew December. The fix uses trailing windows ending at month t, and [`tests/test_features.py`](tests/test_features.py) checks that changing future deals never moves a past feature.
3. **The machine-learning step crashed** at the train/test split and was dropped. With 809 pooled, correlated rows and a two-year test window, it could not have shown much anyway.

## Why it would not work as built

Even with the bugs fixed, the design has limits:

- **ETFs are a loose proxy for the sectors.** M&A targets are mostly private or small companies, while thematic ETFs hold large listed names, and two sectors share a broad materials fund (XLB).
- **The taxonomy uses hindsight.** Clusters and labels were fit on the full 2018 to 2025 sample.
- **The sample is small for the question.** About 65 months per ETF against hundreds of tests, and a few mega-deals dominate deal value (mean $598m, median $150m).
- **Survivorship in the deal data.** The export has no withdrawn deals, and statuses are as of the export date.
- **Labels are unchecked.** Each sector is one cluster named by one LLM call.

A test worth running would be a firm-level event study around announcements (acquirer and listed target), with a point-in-time taxonomy and one primary hypothesis fixed in advance. A backtest net of costs comes only after that passes.

## Run it

The tests run from the aggregated monthly data in [`data/public/`](data/public/), without the licensed deal file.

```bash
uv sync
uv run python src/granger_rerun.py     # all tests, writes results/*.csv
uv run python tests/test_features.py   # look-ahead check on the features
```

| Path | What it is | Runs without licensed data |
|---|---|:---:|
| `notebooks/1_data_understanding/1.0` | Cleaning the Capital IQ export | |
| `notebooks/2_llm_taxonomy/2.1` | Embeddings, clustering, LLM labels (paid APIs, not re-executed) | |
| `notebooks/2_llm_taxonomy/2.2` | Sector map | |
| `notebooks/3_time_series_signal/3.1` | Monthly deal flow per sector | |
| `notebooks/3_time_series_signal/3.2` | Features aligned with ETF returns | ✓ |
| `notebooks/3_time_series_signal/3.3` | Granger tests on the original grid | ✓ |
| `notebooks/4_validation/4.0` | All corrected tests, with tables and figures | ✓ |
| `src/` | Features, Granger helper, rerun script (✓), LLM and market-data tools | |
| `data/README.md` | Schema of the licensed export and of the public files | |
