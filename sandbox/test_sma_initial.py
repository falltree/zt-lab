"""检查SMA初始值处理"""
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


def test_sma_initial():
    """测试SMA初始值"""
    symbol = "600036"
    
    # 加载数据
    df = load_single_stock_pd(symbol, "2024-01-01", "2025-01-10")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    
    # 计算VAR26
    df["LLV_27"] = df["low"].rolling(27, min_periods=1).min()
    df["HHV_27"] = df["high"].rolling(27, min_periods=1).max()
    df["VAR26"] = 100 * (df["close"] - df["LLV_27"]) / (df["HHV_27"] - df["LLV_27"] + 1e-10)
    
    # 手动计算SMA
    # 通达信SMA: SMA(X,3,1) = (1*X + 2*SMA_prev) / 3
    # 初始值: SMA[0] = X[0]
    
    var26_arr = df["VAR26"].values
    
    # VAR28 = SMA(VAR26, 3, 1)
    var28 = np.zeros(len(var26_arr))
    var28[0] = var26_arr[0]
    for i in range(1, len(var28)):
        var28[i] = (1 * var26_arr[i] + 2 * var28[i-1]) / 3
    
    # SD = SMA(VAR28, 3, 1)
    sd = np.zeros(len(var28))
    sd[0] = var28[0]
    for i in range(1, len(sd)):
        sd[i] = (1 * var28[i] + 2 * sd[i-1]) / 3
    
    # ZD = SMA(SD, 3, 1)
    zd = np.zeros(len(sd))
    zd[0] = sd[0]
    for i in range(1, len(zd)):
        zd[i] = (1 * sd[i] + 2 * zd[i-1]) / 3
    
    df["VAR28_manual"] = var28
    df["SD_manual"] = sd
    df["ZD_manual"] = zd
    
    # 找到2025-01-02
    target_date = pd.to_datetime("2025-01-02")
    row = df[df["date"] == target_date]
    
    if len(row) > 0:
        print(f"\n{'='*70}")
        print("2025-01-02 的计算结果:")
        print(f"{'='*70}")
        print(f"VAR26 = {row['VAR26'].iloc[0]:.4f}")
        print(f"VAR28 (手动) = {row['VAR28_manual'].iloc[0]:.4f}")
        print(f"SD (手动) = {row['SD_manual'].iloc[0]:.4f}")
        print(f"ZD (手动) = {row['ZD_manual'].iloc[0]:.4f}")
        
        print(f"\n期望:")
        print(f"SD = 85.45")
        print(f"ZD = 82.83")
    
    # 打印最后几行数据来验证
    print(f"\n{'='*70}")
    print("最后10行数据:")
    print(f"{'='*70}")
    last_10 = df.tail(10)
    for idx, row in last_10.iterrows():
        date_str = row['date'].strftime("%Y-%m-%d")
        print(f"{date_str}: VAR26={row['VAR26']:.2f} VAR28={row['VAR28_manual']:.2f} SD={row['SD_manual']:.2f} ZD={row['ZD_manual']:.2f}")


if __name__ == "__main__":
    test_sma_initial()
