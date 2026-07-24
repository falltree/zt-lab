"""修复重复数据问题"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import numpy as np
from datetime import datetime


def load_single_stock_pd_dedup(symbol):
    """加载数据并去重"""
    from core.path_guard import PathGuard
    from pathlib import Path
    
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2020, 2027):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pd.read_parquet(data_file)
                df = df[df["symbol"] == symbol]
                
                if len(df) > 0:
                    df["date"] = pd.to_datetime(df["date"])
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pd.concat(all_dfs)
    df = df.sort_values("date")
    
    # 去重 - 保留最后一个
    initial_rows = len(df)
    df = df.drop_duplicates(subset=["date"], keep="last")
    removed_rows = initial_rows - len(df)
    
    print(f"去重: 移除了 {removed_rows} 行重复数据")
    
    return df


def test_dedup():
    """测试去重后的数据"""
    symbol = "600036"
    
    # 加载去重后的数据
    df = load_single_stock_pd_dedup(symbol)
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"\n📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min().date()} 到 {df['date'].max().date()}")
    
    # 计算VAR26
    df["LLV_27"] = df["low"].rolling(27, min_periods=1).min()
    df["HHV_27"] = df["high"].rolling(27, min_periods=1).max()
    df["VAR26"] = 100 * (df["close"] - df["LLV_27"]) / (df["HHV_27"] - df["LLV_27"] + 1e-10)
    
    # VAR28 = SMA(VAR26, 3, 1)
    var26_arr = df["VAR26"].values
    var28 = np.zeros(len(var26_arr))
    var28[0] = var26_arr[0]
    for i in range(1, len(var28)):
        var28[i] = (1 * var26_arr[i] + 2 * var28[i-1]) / 3
    df["VAR28"] = var28
    
    # SD = SMA(VAR28, 3, 1)
    sd = np.zeros(len(var28))
    sd[0] = var28[0]
    for i in range(1, len(sd)):
        sd[i] = (1 * var28[i] + 2 * sd[i-1]) / 3
    df["SD"] = sd
    
    # ZD = SMA(SD, 3, 1)
    zd = np.zeros(len(sd))
    zd[0] = sd[0]
    for i in range(1, len(zd)):
        zd[i] = (1 * sd[i] + 2 * zd[i-1]) / 3
    df["ZD"] = zd
    
    # 测试日期
    test_dates = ["2025-01-02", "2026-04-01"]
    
    print(f"\n{'='*80}")
    print("计算结果 vs 期望值")
    print(f"{'='*80}")
    
    for date_str in test_dates:
        target_date = pd.to_datetime(date_str)
        
        if target_date in df["date"].values:
            row = df[df["date"] == target_date].iloc[0]
            
            print(f"\n📆 {date_str}:")
            print(f"    VAR26 = {row['VAR26']:.4f}")
            print(f"    VAR28 = {row['VAR28']:.4f}")
            print(f"    SD = {row['SD']:.4f}")
            print(f"    ZD = {row['ZD']:.4f}")
        
        else:
            print(f"\n❌ {date_str}: 没有找到数据")
    
    print(f"\n{'='*80}")
    print("期望值:")
    print(f"{'='*80}")
    print("2025-01-02: SD=85.45, ZD=82.83")
    print("2026-04-01: SD=62.43, ZD=63.25")


if __name__ == "__main__":
    test_dedup()
