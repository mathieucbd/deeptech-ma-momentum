"""Corrected tests of deeptech M&A deal flow against thematic ETF returns.

A.  Original grid of the first version (3 feature windows x 3 return horizons x lags
    1-6), Granger call fixed. A_v1 runs on the first-version features (calendar
    buckets with look-ahead); A_fixed runs the same grid on the trailing-window
    features.
B.  Clean test: signals known at the end of month t, 1-month ETF return, lags 1-6.
    One-month returns do not overlap, unlike the 3m and 6m targets of grid A.
C.  Cross-section: each month, rank ETFs on the signal at t and compare with the
    return in t+1 (Spearman IC, tercile long/short before costs).

Every family is summarised with the raw count at p < 0.05, the count expected under
the null, Benjamini-Hochberg (FDR 5%) and Holm (FWER 5%) rejections.

Run: uv run python src/granger_rerun.py   (paths default to data/public, see --help)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import config
from granger import granger_pvalues

MAXLAG = 6
GRID_X = ["Volume_MNA_Scaled_1mo", "Volume_MNA_Scaled_3mo", "Volume_MNA_Scaled_6mo"]
GRID_Y = ["Returns_Target_1m", "Returns_Target_3m", "Returns_Target_6m"]
LAST_FULL_DEAL_MONTH = "2025-06-01"  # July 2025 is a partial month in the export
MIN_ETFS_PER_MONTH = 8
# Decimals in the CSV outputs. Float noise between machines (~1e-15) then does not
# change the files, so a rerun leaves git clean.
CSV_DECIMALS = 6


def summarise(name: str, df: pd.DataFrame) -> dict:
    p = df["p"].to_numpy()
    n = len(p)
    hits = int((p < 0.05).sum())
    return dict(
        test=name,
        n_tests=n,
        raw_p05=hits,
        expected_null=round(0.05 * n, 1),
        # one-sided binomial test: more raw hits than chance would give?
        binom_p_excess=round(stats.binomtest(hits, n, 0.05, alternative="greater").pvalue, 3),
        bh_fdr05=int(multipletests(p, alpha=0.05, method="fdr_bh")[0].sum()),
        holm05=int(multipletests(p, alpha=0.05, method="holm")[0].sum()),
        min_p=round(p.min(), 4),
    )


def original_grid(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tk in sorted(master.Ticker.unique()):
        if tk == config.BENCHMARK_TICKER:
            continue
        sub = master[master.Ticker == tk].set_index("Date").sort_index()
        for xcol in GRID_X:
            for ycol in GRID_Y:
                for lag, p in granger_pvalues(sub[ycol], sub[xcol], MAXLAG).items():
                    rows.append(dict(Ticker=tk, x=xcol, y=ycol, lag=lag, p=p))
    return pd.DataFrame(rows)


def build_signals(value_wide: pd.DataFrame, count_wide: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Monthly signals per ETF, each known at the end of month t."""

    def by_ticker(wide: pd.DataFrame) -> pd.DataFrame:
        wide = wide.set_index("Date").loc[:LAST_FULL_DEAL_MONTH]
        return wide.T.groupby(lambda s: config.SECTOR_TICKER[s]).sum().T  # XLB sums two sectors

    logv = np.log1p(by_ticker(value_wide) / 1e6)
    logc = np.log1p(by_ticker(count_wide))
    return {
        "dlogvalue_1m": logv.diff(),
        "logvalue_3m_vs_12m": logv.rolling(3).mean() - logv.rolling(12).mean(),
        "count_3m_vs_12m": logc.rolling(3).mean() - logc.rolling(12).mean(),
    }


def clean_granger(rets: pd.DataFrame, signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for sname, sig in signals.items():
        for tk in rets.columns:
            if tk not in sig.columns:
                continue
            y = rets[tk]
            x = sig[tk].reindex(y.index)
            for lag, p in granger_pvalues(y, x, MAXLAG).items():
                rows.append(dict(signal=sname, Ticker=tk, lag=lag, p=p))
    return pd.DataFrame(rows)


def cross_section(
    rets: pd.DataFrame, signals: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    fwd = rets.shift(-1)  # return of month t+1 on the row of month t
    for sname, sig in signals.items():
        s = sig.reindex(rets.index)[rets.columns]
        for d in rets.index:
            a, b = s.loc[d], fwd.loc[d]
            ok = a.notna() & b.notna()
            if ok.sum() < MIN_ETFS_PER_MONTH:
                continue
            q = a[ok].rank(pct=True)
            rows.append(
                dict(
                    signal=sname,
                    date=d,
                    ic=stats.spearmanr(a[ok], b[ok]).statistic,
                    n=int(ok.sum()),
                    ls=b[ok][q > 2 / 3].mean() - b[ok][q <= 1 / 3].mean(),
                )
            )
    monthly = pd.DataFrame(rows)

    summary = []
    for sname, g in monthly.groupby("signal"):
        ic, ls = g.ic, g.ls
        summary.append(
            dict(
                signal=sname,
                months=len(g),
                mean_ic=round(ic.mean(), 4),
                ic_t=round(ic.mean() / ic.std() * np.sqrt(len(ic)), 2),
                ic_hit=round((ic > 0).mean(), 2),
                ls_ann_ret=round(ls.mean() * 12, 4),
                ls_ann_vol=round(ls.std() * np.sqrt(12), 4),
                ls_sharpe_gross=round(ls.mean() / ls.std() * np.sqrt(12), 2),
            )
        )
    return monthly, pd.DataFrame(summary)


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    master_v1 = pd.read_csv(args.master_v1, parse_dates=["Date"])
    master = pd.read_csv(args.master, parse_dates=["Date"])
    returns = pd.read_csv(args.returns, parse_dates=["Date"])
    value_wide = pd.read_csv(args.value, parse_dates=["Date"])
    count_wide = pd.read_csv(args.count, parse_dates=["Date"])

    rets = returns.pivot(index="Date", columns="Ticker", values="Returns_Target_1m").sort_index()
    rets = rets.drop(columns=config.BENCHMARK_TICKER)
    signals = build_signals(value_wide, count_wide)

    grid_v1 = original_grid(master_v1)
    grid_fixed = original_grid(master)
    clean = clean_granger(rets, signals)
    cs_monthly, cs_summary = cross_section(rets, signals)

    summary = [
        summarise("A_v1: original grid, v1 features, call fixed", grid_v1),
        summarise("A_fixed: original grid, trailing-window features", grid_fixed),
    ]
    for sname, g in clean.groupby("signal"):
        summary.append(summarise(f"B: {sname} -> 1m return", g))
    summary.append(summarise("B: all signals pooled", clean))

    return dict(
        A_v1_original_grid=grid_v1,
        A_fixed_original_grid=grid_fixed,
        B_clean_granger=clean,
        C_cross_section_monthly=cs_monthly,
        summary_granger=pd.DataFrame(summary),
        summary_cross_section=cs_summary,
    )


def write_results(results: dict[str, pd.DataFrame], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in results.items():
        df.round(CSV_DECIMALS).to_csv(out / f"{name}.csv", index=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Corrected deal-flow vs ETF return tests.")
    ap.add_argument("--master-v1", type=Path, default=config.FEATURES_MASTER_V1)
    ap.add_argument("--master", type=Path, default=config.FEATURES_MASTER)
    ap.add_argument("--returns", type=Path, default=config.ETF_RETURNS)
    ap.add_argument("--value", type=Path, default=config.SECTOR_VALUE_1MO)
    ap.add_argument("--count", type=Path, default=config.SECTOR_COUNT_1MO)
    ap.add_argument("--out", type=Path, default=config.RESULTS_DIR)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    results = run(args)
    write_results(results, args.out)

    pd.set_option("display.width", 200)
    print(results["summary_granger"].to_string(index=False))
    print()
    print(results["summary_cross_section"].to_string(index=False))
    print()
    print("Lowest p-values, clean test B:")
    print(results["B_clean_granger"].nsmallest(8, "p").to_string(index=False))
    print(f"\nCSV files written to {args.out}")


if __name__ == "__main__":
    main()
