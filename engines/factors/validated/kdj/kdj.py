#!/usr/bin/env python3
"""
KDJ因子组
"""
import polars as pl
import numpy as np
from core.tdx import tdx_llv, tdx_hhv, tdx_sma


def compute_kdj_single(high_arr, low_arr, close_arr, n=9, m1=3, m2=3):
    """计算单只股票的KDJ因子"""
    llt = tdx_llv(low_arr, n)
    hht = tdx_hhv(high_arr, n)
    len_arr = len(close_arr)
    rsv = np.zeros(len_arr)
    rsv[:] = np.nan
    for i in range(len_arr):
        llv_val = llt[i]
        hhv_val = hht[i]
        if np.isnan(llv_val) or np.isnan(hhv_val) or hhv_val == llv_val:
            continue
        rsv[i] = (close_arr[i] - llv_val) / (hhv_val - llv_val) * 100.0
    k = tdx_sma(rsv, m1, 1)
    d = tdx_sma(k, m2, 1)
    j = 3 * k - 2 * d
    return k, d, j


def compute_kdj(df):
    """计算KDJ因子 - 按symbol分组计算"""
    result = df.clone()
    
    # 初始化结果数组
    k_arr = np.zeros(len(df))
    k_arr[:] = np.nan
    d_arr = np.zeros(len(df))
    d_arr[:] = np.nan
    j_arr = np.zeros(len(df))
    j_arr[:] = np.nan
    
    # 按symbol分组计算
    symbols = df['symbol'].unique().to_list()
    
    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)
        
        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()
        close_arr = symbol_df['close'].to_numpy()
        
        k, d, j = compute_kdj_single(high_arr, low_arr, close_arr)
        
        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        k_arr[symbol_indices] = k
        d_arr[symbol_indices] = d
        j_arr[symbol_indices] = j
    
    return result.with_columns([
        pl.Series("k", k_arr),
        pl.Series("d", d_arr),
        pl.Series("j", j_arr),
    ])
