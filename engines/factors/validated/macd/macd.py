"""
MACD Factor - v1.0.0
已验证并冻结，禁止修改

依赖：
- core.tdx.tdx_ema
"""
import polars as pl
import numpy as np
from core.tdx import tdx_ema


def compute_macd_single(close_arr):
    """计算单只股票的MACD因子"""
    ema12 = tdx_ema(close_arr, 12)
    ema26 = tdx_ema(close_arr, 26)
    dif = ema12 - ema26
    dea = tdx_ema(dif, 9)
    macd_val = (dif - dea) * 2
    return dif, dea, macd_val


def compute_macd(df: pl.DataFrame) -> pl.DataFrame:
    """计算MACD因子 - 按symbol分组计算"""
    result = df.clone()
    
    # 初始化结果数组
    dif_arr = np.zeros(len(df))
    dif_arr[:] = np.nan
    dea_arr = np.zeros(len(df))
    dea_arr[:] = np.nan
    macd_arr = np.zeros(len(df))
    macd_arr[:] = np.nan
    
    # 按symbol分组计算
    symbols = df['symbol'].unique().to_list()
    
    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)
        
        close_arr = symbol_df['close'].to_numpy()
        
        dif, dea, macd_val = compute_macd_single(close_arr)
        
        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        dif_arr[symbol_indices] = dif
        dea_arr[symbol_indices] = dea
        macd_arr[symbol_indices] = macd_val
    
    return result.with_columns([
        pl.Series("dif", dif_arr),
        pl.Series("dea", dea_arr),
        pl.Series("macd", macd_arr),
    ])


FACTOR_DEFINITION = {
    "name": "macd",
    "version": "1.0.0",
    "family": "trend",
    "window_size": 26,
    "dependencies": ["tdx_ema"],
    "outputs": ["dif", "dea", "macd"],
}
