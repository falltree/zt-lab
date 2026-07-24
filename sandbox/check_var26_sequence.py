"""检查实际VAR26序列"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import numpy as np
from datetime import datetime


def load_single_stock_pd(symbol):
    """加载数据"""
    from core.path_guard import PathGuard
    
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
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.reset_index(drop=True)
    
    return df


def check_var26_sequence():
    """检查VAR26序列"""
    symbol = "600036"
    df = load_single_stock_pd(symbol)
    
    if df is None:
        print("❌ 没有数据")
        return
    
    print(f"📊 数据行数: {len(df)}")
    
    # 计算VAR26
    df["LLV_27"] = df["low"].rolling(27, min_periods=1).min()
    df["HHV_27"] = df["high"].rolling(27, min_periods=1).max()
    df["VAR26"] = 100 * (df["close"] - df["LLV_27"]) / (df["HHV_27"] - df["LLV_27"] + 1e-10)
    
    # 找到2025-01-02
    target_date = pd.to_datetime("2025-01-02")
    
    if target_date not in df["date"].values:
        print("❌ 没有目标日期")
        return
    
    # 获取2024-12-01到2025-01-10的VAR26值
    mask = (df["date"] >= "2024-12-01") & (df["date"] <= "2025-01-10")
    subset = df[mask][["date", "close", "LLV_27", "HHV_27", "VAR26"]]
    
    print(f"\n{'='*80}")
    print("VAR26序列 (2024-12-01 到 2025-01-10)")
    print(f"{'='*80}")
    
    for idx, row in subset.iterrows():
        date_str = row["date"].strftime("%Y-%m-%d")
        print(f"{date_str}: close={row['close']:.2f} LLV={row['LLV_27']:.2f} HHV={row['HHV_27']:.2f} VAR26={row['VAR26']:.2f}")
    
    # 检查2025-01-02的VAR26
    target_row = df[df["date"] == target_date].iloc[0]
    print(f"\n2025-01-02的VAR26: {target_row['VAR26']:.4f}")
    print(f"期望VAR26大约在62左右才能得到SD=85.45")


if __name__ == "__main__":
    check_var26_sequence()
