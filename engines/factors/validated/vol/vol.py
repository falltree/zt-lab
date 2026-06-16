#!/usr/bin/env python3
"""
VOL成交量因子组
"""
import polars as pl
import numpy as np
from core.tdx import tdx_ma


def compute_vol_single(vol_arr):
    """计算单只股票的VOL因子"""
    vol = vol_arr
    mavol5 = tdx_ma(vol_arr, 5)
    mavol35 = tdx_ma(vol_arr, 35)
    return vol, mavol5, mavol35


def compute_vol(df):
    """计算VOL因子 - 按symbol分组计算"""
    result = df.clone()

    vol_arr = np.zeros(len(df))
    vol_arr[:] = np.nan
    mavol5_arr = np.zeros(len(df))
    mavol5_arr[:] = np.nan
    mavol35_arr = np.zeros(len(df))
    mavol35_arr[:] = np.nan

    symbols = df['symbol'].unique().to_list()

    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)

        volume_arr = symbol_df['volume'].to_numpy()

        vol, mavol5, mavol35 = compute_vol_single(volume_arr)

        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        vol_arr[symbol_indices] = vol
        mavol5_arr[symbol_indices] = mavol5
        mavol35_arr[symbol_indices] = mavol35

    return result.with_columns([
        pl.Series("vol", vol_arr),
        pl.Series("mavol5", mavol5_arr),
        pl.Series("mavol35", mavol35_arr),
    ])
