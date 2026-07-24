"""直接测试DXQR因子计算"""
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
    
    # UP = SMA(IF(CLOSE>REF(CLOSE,1), CLOSE-REF(CLOSE,1),0),3,1)
    UP_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff > 0:
            UP_raw[i] = diff
    
    UP = tdx_sma(UP_raw, 3, 1)
    
    # DN = SMA(IF(CLOSE<=REF(CLOSE,1),ABS(CLOSE-REF(CLOSE,1)),0),3,1)
    DN_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff <= 0:
            DN_raw[i] = -diff
    
    DN = tdx_sma(DN_raw, 3, 1)
    
    # 指标 = 100 * UP / (UP + DN)
    ind = 100 * UP / (UP + DN + 1e-10)
    
    # QD = EMA(指标, 3)
    QD = tdx_ema(ind, 3)
    
    # VAR26 = (CLOSE - LLV(LOW,27)) / (HHV(HIGH,27) - LLV(LOW,27)) * 100
    LLV_LOW = tdx_llv(low, 27)
    HHV_HIGH = tdx_hhv(high, 27)
    VAR26 = 100 * (close - LLV_LOW) / (HHV_HIGH - LLV_LOW + 1e-10)
    
    # VAR28 = SMA(VAR26, 3, 1)
    VAR28 = tdx_sma(VAR26, 3, 1)
    
    # SD = SMA(VAR28, 3, 1)
    SD = tdx_sma(VAR28, 3, 1)
    
    # ZD = SMA(SD, 3, 1)
    ZD = tdx_sma(SD, 3, 1)
    
    return df.with_columns([
        pl.Series("qd", QD),
        pl.Series("sd", SD),
        pl.Series("zd", ZD),
    ])


def load_data(symbol):
    """加载股票数据"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2018, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs).sort("date").unique(subset=["date"], keep="last")
    return df


def test_dxqr():
    """测试DXQR"""
    symbol = "600036"
    df = load_data(symbol)
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 {symbol} 数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 计算DXQR
    df = compute_dxqr(df)
    
    expected = {
        "2025-01-02": {"qd": 42.81, "sd": 85.45, "zd": 82.83},
    }
    
    print(f"\n{'='*70}")
    print("DXQR测试结果")
    print(f"{'='*70}")
    
    for date_str, expected_vals in expected.items():
        target_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
        row = df.filter(pl.col("date") == target_dt).to_dicts()
        
        if len(row) > 0:
            row = row[0]
            
            print(f"\n📆 {date_str}:")
            print(f"  close: {row['close']:.2f}")
            print(f"  low: {row['low']:.2f}")
            print(f"  high: {row['high']:.2f}")
            
            # 手动计算VAR26
            idx = df.filter(pl.col("date") == target_dt).to_series("date").index[0]
            close_val = row["close"]
            
            # 计算LLV/HHV
            low_arr = df["low"].to_numpy()
            high_arr = df["high"].to_numpy()
            
            start_idx = max(0, idx - 26)
            llv_val = np.min(low_arr[start_idx:idx+1])
            hhv_val = np.max(high_arr[start_idx:idx+1])
            
            var26_val = 100 * (close_val - llv_val) / (hhv_val - llv_val + 1e-10)
            
            print(f"\n  手动计算VAR26:")
            print(f"    LLV(LOW,27) = {llv_val:.4f}")
            print(f"    HHV(HIGH,27) = {hhv_val:.4f}")
            print(f"    VAR26 = {var26_val:.4f}")
            
            print(f"\n  计算值 vs 期望值:")
            for key in ["qd", "sd", "zd"]:
                computed = row[key]
                expected_val = expected_vals[key]
                diff = computed - expected_val
                status = "✅" if abs(diff) < 0.5 else "❌"
                
                print(f"    {status} {key}: {computed:8.4f} (期望: {expected_val:.2f}, 差: {diff:+.4f})")


if __name__ == "__main__":
    test_dxqr()
