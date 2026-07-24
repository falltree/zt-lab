"""验证数据正确性"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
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
    df = df.drop_duplicates(subset=["date"], keep="last")
    
    return df


def verify_data_range():
    """验证数据范围"""
    symbol = "600036"
    
    df = load_single_stock_pd_dedup(symbol)
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min().date()} 到 {df['date'].max().date()}")
    
    # 检查2025年1月的LLV/HHV
    print(f"\n{'='*80}")
    print("2025年1月数据:")
    print(f"{'='*80}")
    
    jan_2025 = df[(df["date"] >= "2025-01-01") & (df["date"] <= "2025-01-31")]
    
    for idx, row in jan_2025.iterrows():
        date_str = row['date'].strftime("%Y-%m-%d")
        print(f"{date_str}: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
    
    # 计算LLV/HHV
    df["LLV_27"] = df["low"].rolling(27, min_periods=1).min()
    df["HHV_27"] = df["high"].rolling(27, min_periods=1).max()
    
    target_date = pd.to_datetime("2025-01-02")
    row = df[df["date"] == target_date].iloc[0]
    
    print(f"\n{'='*80}")
    print("2025-01-02 的LLV/HHV:")
    print(f"{'='*80}")
    print(f"LLV(LOW,27) = {row['LLV_27']:.4f}")
    print(f"HHV(HIGH,27) = {row['HHV_27']:.4f}")
    
    # 找出27天范围内的最低和最高价
    idx = df[df["date"] == target_date].index[0]
    start_idx = max(0, idx - 26)
    
    print(f"\n27天范围: 索引 {start_idx} 到 {idx}")
    print(f"日期范围: {df['date'].iloc[start_idx].date()} 到 {df['date'].iloc[idx].date()}")
    
    # 检查这个范围内的实际最低和最高价
    range_df = df.iloc[start_idx:idx+1]
    actual_min = range_df["low"].min()
    actual_max = range_df["high"].max()
    
    print(f"\n实际LLV = {actual_min:.4f}")
    print(f"实际HHV = {actual_max:.4f}")


if __name__ == "__main__":
    verify_data_range()
