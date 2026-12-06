"""No look-ahead in the trailing deal-flow features.

Run: uv run python tests/test_features.py
"""

import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import add_trailing_sums  # noqa: E402

MONTHS = pl.date_range(date(2020, 1, 1), date(2021, 12, 1), "1mo", eager=True)


def panel(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame({"Date": MONTHS, "Ticker": "ABC", "value": values})


def test_single_deal_enters_only_from_its_month():
    # One deal of 5 in June 2020: the 3m sum must be 5 for Jun, Jul, Aug 2020 only.
    values = [0.0] * len(MONTHS)
    deal_month = 5  # index of 2020-06
    values[deal_month] = 5.0
    out = add_trailing_sums(panel(values), "value", [3, 6])
    s3 = out["value_3mo"].to_list()
    assert s3[:2] == [None, None]  # incomplete window
    assert all(v == 0.0 for v in s3[2:deal_month]), "deal visible before its month"
    assert s3[deal_month : deal_month + 3] == [5.0, 5.0, 5.0]
    assert all(v == 0.0 for v in s3[deal_month + 3 :])


def test_changing_future_deals_leaves_past_features_unchanged():
    base = [float(i % 7) for i in range(len(MONTHS))]
    for t in range(len(MONTHS) - 1):
        future_changed = base[: t + 1] + [v + 100.0 for v in base[t + 1 :]]
        a = add_trailing_sums(panel(base), "value", [3, 6]).head(t + 1)
        b = add_trailing_sums(panel(future_changed), "value", [3, 6]).head(t + 1)
        assert a.equals(b), f"feature at month {MONTHS[t]} depends on later deals"


def test_gap_in_monthly_panel_is_rejected():
    df = panel([1.0] * len(MONTHS)).filter(pl.col("Date") != date(2020, 3, 1))
    try:
        add_trailing_sums(df, "value", [3])
    except ValueError:
        return
    raise AssertionError("a missing month should raise")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
