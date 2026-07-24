"""详细调试SD/ZD计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from datetime import datetime


def load_data(symbol):
    """加载股票数据"""
    from core.path_guard import PathGuard
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2015, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs).sort("date")
    return df


def tdx_sma(arr, n, m):
    """通达信SMA递归"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    out[0] = arr[0]
    
    for i in range(1, len(arr)):
        out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


def tdx_ema(arr, n):
    """通达信EMA递归"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    alpha = 2.0 / (n + 1)
    out[0] = arr[0]
    
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i-1]
    
    return out


def tdx_llv(arr, n):
    """通达信LLV"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        out[i] = np.min(window)
    
    return out


def tdx_hhv(arr, n):
    """通达信HHV"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        out[i] = np.max(window)
    
    return out


def compute_dxqr_full(df):
    """计算完整DXQR"""
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    
    n = len(close)
    
    # UP
    UP_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff > 0:
            UP_raw[i] = diff
    UP = tdx_sma(UP_raw, 3, 1)
    
    # DN
    DN_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff <= 0:
            DN_raw[i] = -diff
    DN = tdx_sma(DN_raw, 3, 1)
    
    # 指标
    ind = 100 * UP / (UP + DN + 1e-10)
    
    # QD
    QD = tdx_ema(ind, 3)
    
    # VAR26
    LLV_LOW = tdx_llv(low, 27)
    HHV_HIGH = tdx_hhv(high, 27)
    VAR26 = 100 * (close - LLV_LOW) / (HHV_HIGH - LLV_LOW + 1e-10)
    
    # VAR28
    VAR28 = tdx_sma(VAR26, 3, 1)
    
    # SD
    SD = tdx_sma(VAR28, 3, 1)
    
    # ZD
    ZD = tdx_sma(SD, 3, 1)
    
    result = df.with_columns([
        pl.Series("qd", QD),
        pl.Series("LLV_LOW", LLV_LOW),
        pl.Series("HHV_HIGH", HHV_HIGH),
        pl.Series("VAR26", VAR26),
        pl.Series("VAR28", VAR28),
        pl.Series("sd", SD),
        pl.Series("zd", ZD),
    ])
    
    return result


def main():
    """主函数"""
    symbol = "600036"
    df = load_data(symbol)
    
    if df is None:
        print("❌ 没有数据")
        return
    
    print(f"📊 {symbol} 数据行数: {len(df)}")
    
    df = compute_dxqr_full(df)
    
    # 找到2025-01-02
    target_row = df.filter(pl.col("date") == datetime(2025, 1, 2).date()).to_dicts()
    
    if len(target_row) == 0:
        print("❌ 没有找到2025-01-02")
        return
    
    row = target_row[0]
    
    print(f"\n{'='*70}")
    print(f"📆 2025-01-02 DXQR计算结果")
    print(f"{'='*70}")
    print(f"close: {row['close']:.4f}")
    print(f"high: {row['high']:.4f}")
    print(f"low: {row['low']:.4f}")
    print()
    print(f"LLV_LOW(27): {row['LLV_LOW']:.4f}")
    print(f"HHV_HIGH(27): {row['HHV_HIGH']:.4f}")
    print(f"VAR26: {row['VAR26']:.4f}")
    print(f"VAR28: {row['VAR28']:.4f}")
    print()
    print(f"qd: {row['qd']:.4f} (期望: 42.81)")
    print(f"sd: {row['sd']:.4f} (期望: 85.45)")
    print(f"zd: {row['zd']:.4f} (期望: 82.83)")
    
    # 检查LLV/HHV窗口
    print(f"\n{'='*70}")
    print("🔍 LLV/HHV窗口检查")
    print(f"{'='*70}")
    
    dates = df["date"].to_list()
    target_idx = dates.index(datetime(2025, 1, 2).date())
    
    start_idx = max(0, target_idx - 26)
    print(f"窗口索引: {start_idx} 到 {target_idx}")
    print(f"窗口日期: {dates[start_idx]} 到 {dates[target_idx]}")
    print(f"窗口天数: {target_idx - start_idx + 1}")
    
    # 手动计算窗口内的LLV/HHV
    low_arr = df["low"].to_numpy()
    high_arr = df["high"].to_numpy()
    
    window_low = low_arr[start_idx:target_idx+1]
    window_high = high_arr[start_idx:target_idx+1]
    
    print(f"\n窗口LLV: {np.min(window_low):.4f}")
    print(f"窗口HHV: {np.max(window_high):.4f}")
    print(f"row LLV_LOW: {row['LLV_LOW']:.4f}")
    print(f"row HHV_HIGH: {row['HHV_HIGH']:.4f}")


if __name__ == "__main__":
    main()
