"""
DXQR Factor - v1.0.7 (使用正确的递归SMA/EMA)
严格按照通达信源码实现
"""
import polars as pl
import numpy as np
from core.tdx_recursive import tdx_sma, tdx_ema, tdx_llv, tdx_hhv, tdx_ref


def compute_dxqr_single(close_arr, high_arr, low_arr):
    """计算单只股票的DXQR因子"""
    n = len(close_arr)
    
    # UP = SMA(IF(CLOSE>REF(CLOSE,1), CLOSE-REF(CLOSE,1),0),3,1)
    UP_raw = np.zeros(n)
    for i in range(1, n):
        diff = close_arr[i] - close_arr[i-1]
        if diff > 0:
            UP_raw[i] = diff
    UP = tdx_sma(UP_raw, 3, 1)
    
    # DN = SMA(IF(CLOSE<=REF(CLOSE,1),ABS(CLOSE-REF(CLOSE,1)),0),3,1)
    DN_raw = np.zeros(n)
    for i in range(1, n):
        diff = close_arr[i] - close_arr[i-1]
        if diff <= 0:
            DN_raw[i] = -diff
    DN = tdx_sma(DN_raw, 3, 1)
    
    # 指标 = 100 * UP / (UP + DN)
    ind = 100 * UP / (UP + DN + 1e-10)
    
    # QD = EMA(指标, 3)
    QD = tdx_ema(ind, 3)
    
    # VAR26 = (CLOSE - LLV(LOW,27)) / (HHV(HIGH,27) - LLV(LOW,27)) * 100
    LLV_LOW = tdx_llv(low_arr, 27)
    HHV_HIGH = tdx_hhv(high_arr, 27)
    VAR26 = 100 * (close_arr - LLV_LOW) / (HHV_HIGH - LLV_LOW + 1e-10)
    
    # VAR28 = SMA(VAR26, 3, 1)
    VAR28 = tdx_sma(VAR26, 3, 1)
    
    # SD = SMA(VAR28, 3, 1)
    SD = tdx_sma(VAR28, 3, 1)
    
    # ZD = SMA(SD, 3, 1)
    ZD = tdx_sma(SD, 3, 1)
    
    # JQD = ATAN((QD - QD.shift(1)) / 5) * 57.3
    QD_shift = tdx_ref(QD, 1)
    JQD = np.arctan((QD - QD_shift) / 5) * 57.3
    
    # JSD = ATAN((SD - SD.shift(1)) / 5) * 57.3
    SD_shift = tdx_ref(SD, 1)
    JSD = np.arctan((SD - SD_shift) / 5) * 57.3
    
    # JZD = ATAN((ZD - ZD.shift(1)) / 5) * 57.3
    ZD_shift = tdx_ref(ZD, 1)
    JZD = np.arctan((ZD - ZD_shift) / 5) * 57.3
    
    return QD, SD, ZD, JQD, JSD, JZD


def compute_dxqr(df: pl.DataFrame) -> pl.DataFrame:
    """计算DXQR因子 - 按symbol分组计算"""
    result = df.clone()
    
    # 初始化结果数组
    qd_arr = np.zeros(len(df))
    qd_arr[:] = np.nan
    sd_arr = np.zeros(len(df))
    sd_arr[:] = np.nan
    zd_arr = np.zeros(len(df))
    zd_arr[:] = np.nan
    jqd_arr = np.zeros(len(df))
    jqd_arr[:] = np.nan
    jsd_arr = np.zeros(len(df))
    jsd_arr[:] = np.nan
    jzd_arr = np.zeros(len(df))
    jzd_arr[:] = np.nan
    
    # 按symbol分组计算
    symbols = df['symbol'].unique().to_list()
    
    for symbol in symbols:
        symbol_mask = df['symbol'] == symbol
        symbol_df = df.filter(symbol_mask)
        
        close_arr = symbol_df['close'].to_numpy()
        high_arr = symbol_df['high'].to_numpy()
        low_arr = symbol_df['low'].to_numpy()
        
        qd, sd, zd, jqd, jsd, jzd = compute_dxqr_single(close_arr, high_arr, low_arr)
        
        symbol_indices = np.where(symbol_mask.to_numpy())[0]
        qd_arr[symbol_indices] = qd
        sd_arr[symbol_indices] = sd
        zd_arr[symbol_indices] = zd
        jqd_arr[symbol_indices] = jqd
        jsd_arr[symbol_indices] = jsd
        jzd_arr[symbol_indices] = jzd
    
    return result.with_columns([
        pl.Series("qd", qd_arr),
        pl.Series("sd", sd_arr),
        pl.Series("zd", zd_arr),
        pl.Series("jqd", jqd_arr),
        pl.Series("jsd", jsd_arr),
        pl.Series("jzd", jzd_arr),
    ])


FACTOR_DEFINITION = {
    "name": "dxqr",
    "version": "1.0.7",
    "family": "momentum",
    "window_size": 27,
    "dependencies": ["tdx_sma", "tdx_ema", "tdx_llv", "tdx_hhv", "tdx_ref"],
    "outputs": ["qd", "sd", "zd", "jqd", "jsd", "jzd"],
}
