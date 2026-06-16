#!/usr/bin/env python3
"""
布林带因子组
"""
import polars as pl
import numpy as np


def compute_bollinger_single(close_arr, window=20, std_mult=2):
    """计算单只股票的布林带因子"""
    n = len(close_arr)
    mid = np.zeros(n)
    ub = np.zeros(n)
    lb = np.zeros(n)
    mid[:] = np.nan
    ub[:] = np.nan
    lb[:] = np.nan

    for i in range(window - 1, n):
        sum_val = 0.0
        count = 0
        for j in range(window):
            idx = i - window + 1 + j
            val = close_arr[idx]
            if not np.isnan(val):
                sum_val += val
                count += 1
        if count < window:
            continue
        mean_val = sum_val / count

        sum_sq = 0.0
        for j in range(window):
            idx = i - window + 1 + j
            val = close_arr[idx]
            if not np.isnan(val):
                diff = val - mean_val
                sum_sq += diff * diff

        var_val = sum_sq / (count - 1) if count > 1 else 0
        std_val = np.sqrt(var_val)

        mid[i] = mean_val
        ub[i] = mean_val + std_mult * std_val
        lb[i] = mean_val - std_mult * std_val

    bb = np.where((ub - lb) != 0, (close_arr - lb) / (ub - lb), np.nan)
    band_width = np.where(mid != 0, (ub - lb) / mid * 100, np.nan)

    return mid, ub, lb, bb, band_width


def compute_boll(df, window=20, std_mult=2):
    """计算布林带因子 - 按symbol分组计算"""
    result = df.clone()

    mid_arr = np.zeros(len(df))
    mid_arr[:] = np.nan
    ub_arr = np.zeros(len(df))
    ub_arr[:] = np.nan
    lb_arr = np.zeros(len(df))
    lb_arr[:] = np.nan
    bb_arr = np.zeros(len(df))
    bb_arr[:] = np.nan
    band_width_arr = np.zeros(len(df))
    band_width_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        close_arr = symbol_df['close'].to_numpy()

        mid, ub, lb, bb, band_width = compute_bollinger_single(close_arr, window, std_mult)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        mid_arr[symbol_indices] = mid
        ub_arr[symbol_indices] = ub
        lb_arr[symbol_indices] = lb
        bb_arr[symbol_indices] = bb
        band_width_arr[symbol_indices] = band_width

    return result.with_columns([
        pl.Series("mb", mid_arr),
        pl.Series("ub", ub_arr),
        pl.Series("lb", lb_arr),
        pl.Series("bb", bb_arr),
        pl.Series("band_width", band_width_arr),
    ])

# 保留别名以向后兼容
compute_bollinger = compute_boll
