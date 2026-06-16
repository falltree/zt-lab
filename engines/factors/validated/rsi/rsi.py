"""
RSI Factor - v1.0.0
已验证并冻结，禁止修改

依赖：
- core.tdx.tdx_sma
- core.tdx.tdx_ref
"""
import polars as pl
import numpy as np
from core.tdx import tdx_sma, tdx_ref


def compute_rsi_single(close_arr):
    """计算单只股票的RSI因子
    
    通达信原始公式:
    LC:=REF(CLOSE,1);
    RSI:SMA(MAX(CLOSE-LC,0),N,1)/SMA(ABS(CLOSE-LC),N,1)*100;
    """
    ref_close = tdx_ref(close_arr, 1)
    
    delta = close_arr - ref_close
    up = np.where(delta > 0, delta, 0.0)        # MAX(CLOSE-LC, 0)
    abs_delta = np.abs(delta)                     # ABS(CLOSE-LC)
    
    # 通达信原始公式: SMA(up,N,1) / SMA(abs_delta,N,1) * 100
    avg_up6 = tdx_sma(up, 6, 1)
    avg_abs6 = tdx_sma(abs_delta, 6, 1)
    avg_up12 = tdx_sma(up, 12, 1)
    avg_abs12 = tdx_sma(abs_delta, 12, 1)
    avg_up24 = tdx_sma(up, 24, 1)
    avg_abs24 = tdx_sma(abs_delta, 24, 1)
    
    rsi1 = np.where(avg_abs6 > 1e-10, 100 * avg_up6 / avg_abs6, np.nan)
    rsi2 = np.where(avg_abs12 > 1e-10, 100 * avg_up12 / avg_abs12, np.nan)
    rsi3 = np.where(avg_abs24 > 1e-10, 100 * avg_up24 / avg_abs24, np.nan)
    
    return rsi1, rsi2, rsi3


def compute_rsi(df: pl.DataFrame) -> pl.DataFrame:
    """计算RSI因子 - 按symbol分组计算"""
    result = df.clone()
    
    # 初始化结果数组
    rsi1_arr = np.zeros(len(df))
    rsi1_arr[:] = np.nan
    rsi2_arr = np.zeros(len(df))
    rsi2_arr[:] = np.nan
    rsi3_arr = np.zeros(len(df))
    rsi3_arr[:] = np.nan
    
    # 按symbol分组计算
    symbols = df['symbol'].unique().to_list()
    
    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)
        
        close_arr = symbol_df['close'].to_numpy()
        
        rsi1, rsi2, rsi3 = compute_rsi_single(close_arr)
        
        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        rsi1_arr[symbol_indices] = rsi1
        rsi2_arr[symbol_indices] = rsi2
        rsi3_arr[symbol_indices] = rsi3
    
    return result.with_columns([
        pl.Series("rsi1", rsi1_arr),
        pl.Series("rsi2", rsi2_arr),
        pl.Series("rsi3", rsi3_arr),
    ])


FACTOR_DEFINITION = {
    "name": "rsi",
    "version": "1.0.0",
    "family": "momentum",
    "window_size": 24,
    "dependencies": ["tdx_sma", "tdx_ref"],
    "outputs": ["rsi1", "rsi2", "rsi3"],
}
