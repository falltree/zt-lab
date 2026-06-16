"""
ZLCC Factor - v1.0.0
已验证并冻结，禁止修改

依赖：
- core.tdx.tdx_sum
"""
import polars as pl
import numpy as np
from core.tdx import tdx_sum


def compute_zlcc_single(high_arr, low_arr, close_arr, open_arr, amount_arr):
    """计算单只股票的ZLCC主力筹码因子"""
    n = len(close_arr)
    result = np.zeros(n)
    result[:] = 0.0
    
    for i in range(n):
        high_val = high_arr[i]
        low_val = low_arr[i]
        close_val = close_arr[i]
        open_val = open_arr[i]
        amount_val = amount_arr[i]
        
        if high_val == low_val:
            qj0 = amount_val / 4.0
        else:
            qj0 = amount_val / (high_val - low_val)
        
        jj = (high_val + low_val + close_val) / 3.0
        min_oc = min(open_val, close_val)
        max_oc = max(open_val, close_val)
        
        buy1 = qj0 * (min_oc - low_val)
        buy2 = qj0 * (jj - min_oc)
        sell1 = qj0 * (max_oc - jj)
        sell2 = qj0 * (high_val - max_oc)
        
        result[i] = (buy1 + buy2) - (sell1 + sell2)
    
    return result


def compute_zlcc(df: pl.DataFrame) -> pl.DataFrame:
    """计算ZLCC主力筹码因子 - 按symbol分组计算"""
    result = df.clone()
    
    # 初始化结果数组
    zl1_arr = np.zeros(len(df))
    zl1_arr[:] = np.nan
    zl2_arr = np.zeros(len(df))
    zl2_arr[:] = np.nan
    zl3_arr = np.zeros(len(df))
    zl3_arr[:] = np.nan
    zl6_arr = np.zeros(len(df))
    zl6_arr[:] = np.nan
    zl12_arr = np.zeros(len(df))
    zl12_arr[:] = np.nan
    
    # 按symbol分组计算
    symbols = df['symbol'].unique().to_list()
    
    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)
        
        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()
        close_arr = symbol_df['close'].to_numpy()
        open_arr = symbol_df['open'].to_numpy()
        amount_arr = symbol_df['amount'].to_numpy()
        
        dt = compute_zlcc_single(high_arr, low_arr, close_arr, open_arr, amount_arr)
        zl1 = tdx_sum(dt, 22)
        zl2 = tdx_sum(dt, 44)
        zl3 = tdx_sum(dt, 66)
        zl6 = tdx_sum(dt, 135)
        zl12 = tdx_sum(dt, 250)
        
        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        zl1_arr[symbol_indices] = zl1
        zl2_arr[symbol_indices] = zl2
        zl3_arr[symbol_indices] = zl3
        zl6_arr[symbol_indices] = zl6
        zl12_arr[symbol_indices] = zl12
    
    return result.with_columns([
        pl.Series('zl1', zl1_arr),
        pl.Series('zl2', zl2_arr),
        pl.Series('zl3', zl3_arr),
        pl.Series('zl6', zl6_arr),
        pl.Series('zl12', zl12_arr),
    ])


FACTOR_DEFINITION = {
    "name": "zlcc",
    "version": "1.0.0",
    "family": "volume",
    "window_size": 250,
    "dependencies": ["tdx_sum"],
    "outputs": ["zl1", "zl2", "zl3", "zl6", "zl12"],
}
