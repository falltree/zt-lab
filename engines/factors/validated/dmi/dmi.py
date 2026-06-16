"""
DMI/ADX Factor - v1.0.0
已验证并冻结，禁止修改

依赖：
- core.tdx.tdx_sum
- core.tdx.tdx_ma
- core.tdx.tdx_ref
"""
import polars as pl
import numpy as np
from core.tdx import tdx_sum, tdx_ma, tdx_ref


def compute_dmi_single(high_arr, low_arr, close_arr, n=14, m=6):
    """计算单只股票的DMI/ADX因子"""
    len_arr = len(close_arr)
    pdi = np.zeros(len_arr)
    pdi[:] = np.nan
    mdi = np.zeros(len_arr)
    mdi[:] = np.nan
    adx = np.zeros(len_arr)
    adx[:] = np.nan
    
    tr_arr = np.zeros(len_arr)
    tr_arr[:] = np.nan
    hd_arr = np.zeros(len_arr)
    hd_arr[:] = np.nan
    ld_arr = np.zeros(len_arr)
    ld_arr[:] = np.nan
    
    ref_high_arr = tdx_ref(high_arr, 1)
    ref_low_arr = tdx_ref(low_arr, 1)
    ref_close_arr = tdx_ref(close_arr, 1)
    
    for i in range(1, len_arr):
        ref_high = ref_high_arr[i]
        ref_low = ref_low_arr[i]
        ref_close = ref_close_arr[i]
        if np.isnan(ref_high) or np.isnan(ref_low) or np.isnan(ref_close):
            continue
        tr1 = high_arr[i] - low_arr[i]
        tr2 = abs(high_arr[i] - ref_close)
        tr3 = abs(low_arr[i] - ref_close)
        tr_arr[i] = max(tr1, max(tr2, tr3))
        
        hd = high_arr[i] - ref_high
        ld = ref_low - low_arr[i]
        hd_arr[i] = hd
        ld_arr[i] = ld
    
    # 计算TR、DM+、DM-的n日和
    tr_sum = tdx_sum(tr_arr, n)
    dm_plus = np.where((hd_arr > 0) & (hd_arr > ld_arr), hd_arr, 0.0)
    dm_minus = np.where((ld_arr > 0) & (ld_arr > hd_arr), ld_arr, 0.0)
    dmp_sum = tdx_sum(dm_plus, n)
    dmm_sum = tdx_sum(dm_minus, n)
    
    # 计算PDI和MDI
    for i in range(len_arr):
        if not np.isnan(tr_sum[i]) and tr_sum[i] != 0.0:
            pdi[i] = dmp_sum[i] / tr_sum[i] * 100
            mdi[i] = dmm_sum[i] / tr_sum[i] * 100
    
    # 计算DX
    dx_arr = np.zeros(len_arr)
    dx_arr[:] = np.nan
    for i in range(len_arr):
        if not np.isnan(pdi[i]) and not np.isnan(mdi[i]):
            pd_md = pdi[i] + mdi[i]
            if pd_md != 0.0:
                dx_arr[i] = abs(pdi[i] - mdi[i]) / pd_md * 100
    
    # 计算ADX
    adx = tdx_ma(dx_arr, m)
    
    return pdi, mdi, adx


def compute_dmi(df: pl.DataFrame) -> pl.DataFrame:
    """计算DMI因子 - 按symbol分组计算"""
    result = df.clone()
    
    # 初始化结果列
    pdi_result = np.zeros(len(df))
    pdi_result[:] = np.nan
    mdi_result = np.zeros(len(df))
    mdi_result[:] = np.nan
    adx_result = np.zeros(len(df))
    adx_result[:] = np.nan
    
    # 按symbol分组计算
    symbols = df['symbol'].unique().to_list()
    
    for symbol in symbols:
        # 获取当前symbol的数据
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)
        
        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()
        close_arr = symbol_df['close'].to_numpy()
        
        # 计算当前symbol的因子
        pdi, mdi, adx = compute_dmi_single(high_arr, low_arr, close_arr)
        
        # 将结果填充回去
        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        pdi_result[symbol_indices] = pdi
        mdi_result[symbol_indices] = mdi
        adx_result[symbol_indices] = adx
    
    return result.with_columns([
        pl.Series('pdi', pdi_result),
        pl.Series('mdi', mdi_result),
        pl.Series('adx', adx_result),
    ])


FACTOR_DEFINITION = {
    "name": "dmi",
    "version": "1.0.0",
    "family": "trend",
    "window_size": 14,
    "dependencies": ["tdx_sum", "tdx_ma", "tdx_ref"],
    "outputs": ["pdi", "mdi", "adx"],
}
