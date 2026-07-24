"""测试不同递归权重的影响"""
import sys
sys.path.insert(0, '/home/falltree')
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import polars as pl
from datetime import datetime


def load_data(symbol):
    """加载数据"""
    from core.path_guard import PathGuard
    from pathlib import Path
    
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2023, 2027):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df_pl = pl.concat(all_dfs).sort("date").unique(subset=["date"], keep="last")
    df = df_pl.to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    
    return df


def compute_dxqr_custom(df, sd_weight1=1, sd_weight2=2, zd_weight1=1, zd_weight2=2):
    """自定义权重的DXQR计算"""
    close = df["close"]
    
    UP = pd.Series([0.0] * len(close), index=close.index)
    DN = pd.Series([0.0] * len(close), index=close.index)
    
    for i in range(1, len(close)):
        diff = close.iloc[i] - close.iloc[i-1]
        if diff > 0:
            UP.iloc[i] = diff
            DN.iloc[i] = 0
        else:
            UP.iloc[i] = 0
            DN.iloc[i] = -diff
    
    alpha = 1/3
    for i in range(1, len(UP)):
        UP.iloc[i] = alpha * UP.iloc[i] + (1 - alpha) * UP.iloc[i-1]
        DN.iloc[i] = alpha * DN.iloc[i] + (1 - alpha) * DN.iloc[i-1]
    
    ind = 100 * UP / (UP + DN + 1e-10)
    QD = ind.ewm(span=3, adjust=False).mean()
    
    VAR26 = (close - df["low"].rolling(27, min_periods=1).min()) / \
            (df["high"].rolling(27, min_periods=1).max() - df["low"].rolling(27, min_periods=1).min() + 1e-10) * 100
    
    VAR28 = pd.Series([0.0] * len(VAR26), index=VAR26.index)
    for i in range(len(VAR26)):
        if i == 0:
            VAR28.iloc[i] = VAR26.iloc[i] if pd.notna(VAR26.iloc[i]) else 0
        else:
            if pd.notna(VAR26.iloc[i]):
                VAR28.iloc[i] = (1 * VAR26.iloc[i] + 2 * VAR28.iloc[i-1]) / 3
            else:
                VAR28.iloc[i] = VAR28.iloc[i-1]
    
    # 自定义权重的SD计算
    SD = pd.Series([0.0] * len(VAR28), index=VAR28.index)
    for i in range(len(SD)):
        if i == 0:
            SD.iloc[i] = VAR28.iloc[i] if pd.notna(VAR28.iloc[i]) else 0
        else:
            if pd.notna(VAR28.iloc[i]):
                SD.iloc[i] = (sd_weight1 * VAR28.iloc[i] + sd_weight2 * SD.iloc[i-1]) / (sd_weight1 + sd_weight2)
            else:
                SD.iloc[i] = SD.iloc[i-1]
    
    # 自定义权重的ZD计算
    ZD = pd.Series([0.0] * len(SD), index=SD.index)
    for i in range(len(ZD)):
        if i == 0:
            ZD.iloc[i] = SD.iloc[i] if pd.notna(SD.iloc[i]) else 0
        else:
            if pd.notna(SD.iloc[i]):
                ZD.iloc[i] = (zd_weight1 * SD.iloc[i] + zd_weight2 * ZD.iloc[i-1]) / (zd_weight1 + zd_weight2)
            else:
                ZD.iloc[i] = ZD.iloc[i-1]
    
    return QD, SD, ZD


def test_weights():
    """测试不同权重"""
    symbol = "600036"
    df = load_data(symbol)
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    # 测试不同权重组合
    test_cases = [
        (1, 2, 1, 2, "原始权重"),
        (2, 1, 2, 1, "反转权重"),
        (1, 1, 1, 1, "等权重"),
        (1, 3, 1, 3, "权重1:3"),
        (3, 1, 3, 1, "权重3:1"),
    ]
    
    print(f"{'='*80}")
    print(f"测试不同递归权重对DXQR的影响")
    print(f"{'='*80}")
    
    for w1, w2, w3, w4, desc in test_cases:
        QD, SD, ZD = compute_dxqr_custom(df, w1, w2, w3, w4)
        
        print(f"\n📊 {desc}: SD({w1}:{w2}), ZD({w3}:{w4})")
        
        for date_str in ["2025-01-02", "2026-04-01"]:
            target_dt = pd.to_datetime(date_str)
            idx = df[df["date"] == target_dt].index[0]
            
            print(f"   {date_str}: qd={QD.iloc[idx]:.4f}  sd={SD.iloc[idx]:.4f}  zd={ZD.iloc[idx]:.4f}")
    
    # 期望值
    print(f"\n{'='*80}")
    print("用户期望值:")
    print("2025-01-02: qd=42.81  sd=85.45  zd=82.83")
    print("2026-04-01: qd=60.56  sd=62.43  zd=63.25")


if __name__ == "__main__":
    test_weights()
