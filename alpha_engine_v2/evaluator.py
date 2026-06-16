
import numpy as np
import pandas as pd


def compute_ic(factor, ret):
    return factor.corr(ret)


def compute_ic_series(factor, ret):
    return factor.groupby(level=0).corr(ret)


def compute_metrics(ic_series):
    ic = ic_series.mean()
    ir = ic_series.mean() / (ic_series.std() + 1e-6)
    pos = (ic_series > 0).mean()
    return ic, ir, pos


def compute_regime_ic(ic_series):
    n = len(ic_series)
    split = n // 3
    return [
        ic_series[:split].mean(),
        ic_series[split:2*split].mean(),
        ic_series[2*split:].mean()
    ]
