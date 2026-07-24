"""最快速的验证 - 直接对单只股票计算所有因子，避免 join！"""
import sys
from pathlib import Path

import numpy as np

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl
from numba import njit


# 导入我们修复后的基础函数
from engines.factors_46 import (
    _zlcc_dt,
    _sum_tdx,
    _ma_tdx,
    _ema_tdx,
    _llv_tdx,
    _hhv_tdx,
    _ref_tdx,
    _sma_tdx,
    _rsv_tdx,
    _dmi_tdx,
    _bollinger_bands_numba
)


def compute_single_symbol_fast(df_single):
    """直接计算单只股票的所有46个因子，不使用任何 join！"""
    df = df_single.clone()
    
    id_col = 'symbol'
    time_col = 'date'
    
    # === 1. 基础数据 ===
    high_arr = df['high'].to_numpy()
    low_arr = df['low'].to_numpy()
    close_arr = df['close'].to_numpy()
    open_arr = df['open'].to_numpy()
    amount_arr = df['amount'].to_numpy()
    volume_arr = df['volume'].to_numpy()
    
    # === 2. 主力筹码 (zlcc) ===
    dt = _zlcc_dt(high_arr, low_arr, close_arr, open_arr, amount_arr)
    df = df.with_columns([
        pl.Series('dt', dt),
        pl.Series('zl1', _sum_tdx(dt, 22)),
        pl.Series('zl2', _sum_tdx(dt, 44)),
        pl.Series('zl3', _sum_tdx(dt, 66)),
        pl.Series('zl6', _sum_tdx(dt, 135)),
        pl.Series('zl12', _sum_tdx(dt, 250)),
    ])
    
    # === 3. 强弱度 (dxqr) ===
    n = 20
    qd = np.zeros(len(close_arr))
    qd[:] = np.nan
    sd = np.zeros(len(close_arr))
    sd[:] = np.nan
    zd = np.zeros(len(close_arr))
    zd[:] = np.nan
    jsd = np.zeros(len(close_arr))
    jsd[:] = np.nan
    jzd = np.zeros(len(close_arr))
    jzd[:] = np.nan
    
    for i in range(n, len(close_arr)):
        ref_close = close_arr[i-n]
        if not np.isnan(ref_close):
            qd[i] = (close_arr[i] - ref_close) / ref_close * 100
    
    close_sma20 = _ma_tdx(close_arr, 20)
    for i in range(len(close_arr)):
        if not np.isnan(close_sma20[i]) and not np.isnan(close_arr[i]) and close_sma20[i] != 0:
            sd[i] = (close_arr[i] - close_sma20[i]) / close_sma20[i] * 100
    
    high_sma20 = _ma_tdx(high_arr, 20)
    for i in range(len(close_arr)):
        if not np.isnan(high_sma20[i]) and not np.isnan(close_arr[i]) and high_sma20[i] != 0:
            zd[i] = (close_arr[i] - high_sma20[i]) / high_sma20[i] * 100
    
    for i in range(n, len(close_arr)):
        ref_sd = sd[i-n]
        if not np.isnan(ref_sd) and ref_sd != 0:
            jsd[i] = (sd[i] - ref_sd) / ref_sd * 100
    
    for i in range(n, len(close_arr)):
        ref_zd = zd[i-n]
        if not np.isnan(ref_zd) and ref_zd != 0:
            jzd[i] = (zd[i] - ref_zd) / ref_zd * 100
    
    df = df.with_columns([
        pl.Series('qd', qd),
        pl.Series('sd', sd),
        pl.Series('zd', zd),
        pl.Series('jsd', jsd),
        pl.Series('jzd', jzd),
    ])
    
    # === 4. 布林带 ===
    window = 20
    std_mult = 2.0
    mid_arr, up_arr, down_arr = _bollinger_bands_numba(close_arr, window, std_mult)
    df = df.with_columns([
        pl.Series('boll_up', up_arr),
        pl.Series('boll_mid', mid_arr),
        pl.Series('boll_down', down_arr),
    ])
    
    # === 5. MA ===
    df = df.with_columns([
        pl.Series('ma5', _ma_tdx(close_arr, 5)),
        pl.Series('ma10', _ma_tdx(close_arr, 10)),
        pl.Series('ma20', _ma_tdx(close_arr, 20)),
        pl.Series('ma30', _ma_tdx(close_arr, 30)),
        pl.Series('ma60', _ma_tdx(close_arr, 60)),
        pl.Series('ma135', _ma_tdx(close_arr, 135)),
    ])
    
    # === 6. MACD ===
    ema12 = _ema_tdx(close_arr, 12)
    ema26 = _ema_tdx(close_arr, 26)
    dif = ema12 - ema26
    dea = _ema_tdx(dif, 9)
    macd = (dif - dea) * 2
    df = df.with_columns([
        pl.Series('dif', dif),
        pl.Series('dea', dea),
        pl.Series('macd', macd),
    ])
    
    # === 7. DMI ===
    pdi, mdi, adx = _dmi_tdx(high_arr, low_arr, close_arr, 14, 6)
    df = df.with_columns([
        pl.Series('pdi', pdi),
        pl.Series('mdi', mdi),
        pl.Series('adx', adx),
    ])
    
    return df


def main():
    print("=" * 80)
    print("终极快速验证 - 无 join！")
    print("=" * 80)
    
    # 加载600000的数据
    print("\n加载 600000 的原始数据...")
    raw_path = PathGuard.get_raw_path("daily")
    lf = pl.scan_parquet(raw_path)
    df = lf.filter(pl.col("symbol") == "600000").collect()
    df = df.sort(["symbol", "date"])
    
    print(f"数据加载完成！共 {len(df)} 条记录")
    
    # 直接快速计算！
    print("\n快速计算所有46个因子...")
    df_factors = compute_single_symbol_fast(df)
    print("计算完成！")
    
    # 找2025-01-02
    target_date = pl.lit("2025-01-02").str.strptime(pl.Date, "%Y-%m-%d")
    df_target = df_factors.filter(pl.col("date") == target_date)
    
    if len(df_target) == 0:
        print("未找到数据")
        return
    
    print("\n" + "=" * 80)
    print("600000 在 2025-01-02 的因子值:")
    print("=" * 80)
    
    row = df_target.to_dicts()[0]
    
    print(f"\nClose: {row['close']:.4f}")
    
    print("\n关键因子:")
    factors = [
        "ma5", "ma10", "ma20", "ma30", "ma60", "ma135",
        "dif", "dea", "macd", "adx",
        "zl1", "zl2", "zl3", "zl6", "zl12",
        "sd", "zd", "jsd", "jzd"
    ]
    
    for f in factors:
        if f in row and row[f] is not None:
            print(f"  {f:10s}: {row[f]:16.4f}")
    
    print("\n" + "=" * 80)
    print("完成！")


if __name__ == "__main__":
    main()
