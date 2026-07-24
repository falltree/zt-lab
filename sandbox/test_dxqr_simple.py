"""测试DXQR因子"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from datetime import datetime


def tdx_sma(arr, n, m):
    """通达信SMA递归"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    out[0] = arr[0] if not np.isnan(arr[0]) else np.nan
    
    for i in range(1, len(arr)):
        if np.isnan(arr[i]):
            out[i] = out[i-1]
        elif np.isnan(out[i-1]):
            out[i] = arr[i]
        else:
            out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


def tdx_ema(arr, n):
    """通达信EMA递归"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    alpha = 2.0 / (n + 1)
    out[0] = arr[0] if not np.isnan(arr[0]) else np.nan
    
    for i in range(1, len(arr)):
        if np.isnan(arr[i]):
            out[i] = out[i-1]
        elif np.isnan(out[i-1]):
            out[i] = arr[i]
        else:
            out[i] = alpha * arr[i] + (1 - alpha) * out[i-1]
    
    return out


def tdx_llv(arr, n):
    """通达信LLV"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            out[i] = np.min(valid)
    
    return out


def tdx_hhv(arr, n):
    """通达信HHV"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    for i in range(len(arr)):
        start = max(0, i - n + 1)
        window = arr[start:i+1]
        valid = window[~np.isnan(window)]
        if len(valid) > 0:
            out[i] = np.max(valid)
    
    return out


def compute_dxqr(df):
    """计算DXQR"""
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    
    n = len(close)
    
    UP_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff > 0:
            UP_raw[i] = diff
    
    UP = tdx_sma(UP_raw, 3, 1)
    
    DN_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff <= 0:
            DN_raw[i] = -diff
    
    DN = tdx_sma(DN_raw, 3, 1)
    
    ind = 100 * UP / (UP + DN + 1e-10)
    QD = tdx_ema(ind, 3)
    
    LLV_LOW = tdx_llv(low, 27)
    HHV_HIGH = tdx_hhv(high, 27)
    VAR26 = 100 * (close - LLV_LOW) / (HHV_HIGH - LLV_LOW + 1e-10)
    
    VAR28 = tdx_sma(VAR26, 3, 1)
    SD = tdx_sma(VAR28, 3, 1)
    ZD = tdx_sma(SD, 3, 1)
    
    return df.with_columns([
        pl.Series("qd", QD),
        pl.Series("sd", SD),
        pl.Series("zd", ZD),
    ])


def test_dxqr():
    """测试DXQR"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    print(f"📁 数据路径: {raw_path}")
    
    # 检查是否有2025年1月的数据
    data_file = raw_path / "year=2025" / "month=01" / "data.parquet"
    print(f"🔍 检查文件: {data_file}")
    print(f"   存在: {data_file.exists()}")
    
    if data_file.exists():
        df = pl.read_parquet(data_file)
        print(f"📊 数据行数: {len(df)}")
        print(f"📈 股票数量: {len(df['symbol'].unique())}")
        
        # 检查600036
        df_600036 = df.filter(pl.col("symbol") == "600036")
        print(f"\n🔍 600036数据:")
        print(f"   行数: {len(df_600036)}")
        
        if len(df_600036) > 0:
            print(f"   日期范围: {df_600036['date'].min()} 到 {df_600036['date'].max()}")
            
            # 计算DXQR
            df_result = compute_dxqr(df_600036)
            
            # 检查2025-01-02
            target_dt = datetime(2025, 1, 2).date()
            row = df_result.filter(pl.col("date") == target_dt).to_dicts()
            
            if len(row) > 0:
                row = row[0]
                print(f"\n📆 2025-01-02:")
                print(f"   close: {row['close']:.2f}")
                print(f"   qd: {row['qd']:.4f} (期望: 42.81)")
                print(f"   sd: {row['sd']:.4f} (期望: 85.45)")
                print(f"   zd: {row['zd']:.4f} (期望: 82.83)")


if __name__ == "__main__":
    test_dxqr()
