"""Granger causality p-values with the input layout statsmodels expects.

`grangercausalitytests(data, maxlag)` takes a two-column array [y, x] and builds the
lags of both columns itself. It tests whether lags 1..k of the second column improve
an autoregression of the first column on its own lags 1..k, for each k up to maxlag.

The first version passed y followed by six pre-lagged copies of x. statsmodels then
treated that as a multi-column input and every run failed ("wrong shape for coefs" or
"insufficient observations"), so no p-value was ever produced.
"""

import warnings

import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests


def granger_pvalues(y: pd.Series, x: pd.Series, maxlag: int) -> dict[int, float]:
    """ssr F-test p-value for each lag 1..maxlag: does x Granger-cause y?

    Rows with a missing y or x are dropped. maxlag is capped so that the unrestricted
    regression (constant + k lags of y + k lags of x) keeps residual degrees of
    freedom. Returns {} if no lag is testable or x is constant.
    """
    df = pd.concat([y, x], axis=1).dropna()
    maxlag = min(maxlag, (len(df) - 2) // 3 - 1)
    if maxlag < 1 or df.iloc[:, 1].std() == 0:
        return {}
    # statsmodels 0.14 prints every test unless verbose=False, and passing it raises a
    # FutureWarning announcing the argument's removal. Silence only that warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="verbose is deprecated", category=FutureWarning)
        res = grangercausalitytests(df.values, maxlag=maxlag, verbose=False)
    return {lag: res[lag][0]["ssr_ftest"][1] for lag in res}
