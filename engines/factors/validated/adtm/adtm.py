#!/usr/bin/env python3
"""
ADTM因子组
"""
import polars as pl
import numpy as np
from core.tdx import tdx_ref, tdx_sum


def compute_adtm_single(open_arr, high_arr, low_arr, n=23, m=8):
    """计算单只股票的ADTM因子"""
    open_ref1 = tdx_ref(open_arr, 1)
    dtm = np.where(open_arr <= open_ref1, 0.0, np.maximum(high_arr - open_arr, open_arr - open_ref1))
    dbm = np.where(open_arr >= open_ref1, 0.0, np.maximum(open_arr - low_arr, open_ref1 - open_arr))
    stm = tdx_sum(dtm, n)
    sbm = tdx_sum(dbm, n)
    adtm = np.where(stm != sbm,
                   np.where(stm > sbm, (stm - sbm) / stm, (stm - sbm) / sbm),
                   0.0)
    return adtm


def compute_adtm(df, n=23, m=8):
    """计算ADTM因子 - 按symbol分组计算"""
    result = df.clone()

    adtm_arr = np.zeros(len(df))
    adtm_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        open_arr = symbol_df['open'].to_numpy()
        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()

        adtm = compute_adtm_single(open_arr, high_arr, low_arr, n, m)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        adtm_arr[symbol_indices] = adtm

    return result.with_columns([pl.Series("adtm", adtm_arr)])
