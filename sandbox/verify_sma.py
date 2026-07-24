"""验证SMA计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import numpy as np
from datetime import datetime


def load_single_stock_pd(symbol, start_date, end_date):
    """加载单股票数据为Pandas"""
    from core.path_guard import PathGuard
    from pathlib import Path
    
    raw_path = PathGuard.get_raw_path("daily")
    
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    all_dfs = []
    current_dt = start_dt
    
    while current_dt <= end_dt:
        year = current_dt.year
        month = current_dt.month
        
        data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
        
        if data_file.exists():
            df = pd.read_parquet(data_file)
            df = df[df["symbol"] == symbol]
            
            if len(df) > 0:
                df["date"] = pd.to_datetime(df["date"])
                df = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)]
                
                if len(df) > 0:
                    all_dfs.append(df)
        
        if current_dt.month == 12:
            current_dt = datetime(current_dt.year + 1, 1, 1)
        else:
            current_dt = datetime(current_dt.year, current_dt.month + 1, 1)
    
    if not all_dfs:
        return None
    
    df = pd.concat(all_dfs)
    df = df.sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last")
    
    return df


def verify_sma():
    """验证SMA计算"""
    symbol = "600036"
    
    # 加载数据
    df = load_single_stock_pd(symbol, "2024-11-01", "2025-01-10")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    
    # 计算VAR26
    df["LLV_27"] = df["low"].rolling(27, min_periods=1).min()
    df["HHV_27"] = df["high"].rolling(27, min_periods=1).max()
    df["VAR26"] = 100 * (df["close"] - df["LLV_27"]) / (df["HHV_27"] - df["LLV_27"] + 1e-10)
    
    # 使用Pandas的ewm来模拟SMA(SMA,3,1)
    # SMA(X,3,1) = (1*X + 2*SMA_prev) / 3
    # 这等价于 EWMA with alpha = 1/3
    
    # VAR28 = SMA(VAR26, 3, 1)
    df["VAR28"] = df["VAR26"].ewm(alpha=1/3, adjust=False).mean()
    
    # SD = SMA(VAR28, 3, 1)
    df["SD"] = df["VAR28"].ewm(alpha=1/3, adjust=False).mean()
    
    # ZD = SMA(SD, 3, 1)
    df["ZD"] = df["SD"].ewm(alpha=1/3, adjust=False).mean()
    
    # 找到2025-01-02
    target_date = pd.to_datetime("2025-01-02")
    row = df[df["date"] == target_date]
    
    if len(row) > 0:
        print(f"\n{'='*70}")
        print("2025-01-02 的计算结果:")
        print(f"{'='*70}")
        print(f"VAR26 = {row['VAR26'].iloc[0]:.4f}")
        print(f"VAR28 = {row['VAR28'].iloc[0]:.4f}")
        print(f"SD = {row['SD'].iloc[0]:.4f}")
        print(f"ZD = {row['ZD'].iloc[0]:.4f}")
        
        print(f"\n期望:")
        print(f"SD = 85.45")
        print(f"ZD = 82.83")


if __name__ == "__main__":
    verify_sma()
