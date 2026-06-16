
import numpy as np
import pandas as pd


def cs_rank(df):
    return df.groupby(level=0).rank(pct=True)


def zscore(df):
    return df.groupby(level=0).transform(lambda x: (x - x.mean()) / (x.std() + 1e-6))


def ts_diff(df, n=1):
    return df.groupby(level=1).diff(n)


def ts_decay(df, halflife=3):
    return df.groupby(level=1).apply(
        lambda x: x.ewm(halflife=halflife).mean()
    ).droplevel(0)


def rolling_std(df, win=10):
    return df.groupby(level=1).rolling(win).std().droplevel(0)


def rolling_mean(df, win=10):
    return df.groupby(level=1).rolling(win).mean().droplevel(0)
