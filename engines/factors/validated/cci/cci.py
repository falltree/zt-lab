#!/usr/bin/env python3
"""
CCI因子组 - 使用NumPy向量化优化
"""
import polars as pl
import numpy as np
from core.tdx_recursive import tdx_sum


def compute_cci_vectorized(close_arr, high_arr, low_arr, n=14):
    """
    向量化计算CCI因子 - 使用NumPy操作代替双循环

    CCI = (TP - MA) / (0.015 * MAD)
    TP = (H + L + C) / 3
    MAD = Mean Absolute Deviation
    """
    len_arr = len(close_arr)
    result = np.zeros(len_arr)
    result[:] = np.nan

    tp = (high_arr + low_arr + close_arr) / 3.0

    ma_tp = np.zeros(len_arr)
    ma_tp[:] = np.nan

    for i in range(n - 1, len_arr):
        if np.isnan(tp[i]):
            continue
        window = tp[max(0, i - n + 1):i + 1]
        valid_window = window[~np.isnan(window)]
        if len(valid_window) >= n:
            ma_tp[i] = np.mean(valid_window)

    mad = np.zeros(len_arr)
    mad[:] = np.nan
    for i in range(n - 1, len_arr):
        if np.isnan(ma_tp[i]):
            continue
        window = tp[max(0, i - n + 1):i + 1]
        valid_window = window[~np.isnan(window)]
        if len(valid_window) >= n:
            mad[i] = np.mean(np.abs(valid_window - ma_tp[i]))

    mask = mad != 0
    result[mask] = (tp[mask] - ma_tp[mask]) / (0.015 * mad[mask])

    return result


def compute_cci(df, n=14):
    """计算CCI因子 - 按symbol分组计算"""
    result = df.clone()

    cci_arr = np.zeros(len(df))
    cci_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()
        close_arr = symbol_df['close'].to_numpy()

        cci = compute_cci_vectorized(close_arr, high_arr, low_arr, n)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        cci_arr[symbol_indices] = cci

    return result.with_columns([pl.Series("cci", cci_arr)])
