"""检查LLV/HHV计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import pandas as pd
from datetime import datetime


def load_single_stock_pd(symbol):
    """加载数据"""
    from core.path_guard import PathGuard
    
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2020, 2026):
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


def check_llv_hhv():
    """检查LLV/HHV计算"""
    symbol = "600036"
    df = load_single_stock_pd(symbol)
    
    if df is None:
        print("❌ 没有数据")
        return
    
    print(f"📊 数据行数: {len(df)}")
    
    # 计算LLV/HHV
    df["LLV_27"] = df["low"].rolling(27, min_periods=1).min()
    df["HHV_27"] = df["high"].rolling(27, min_periods=1).max()
    df["VAR26"] = 100 * (df["close"] - df["LLV_27"]) / (df["HHV_27"] - df["LLV_27"] + 1e-10)
    
    # 找到2025-01-02
    target_date = pd.to_datetime("2025-01-02")
    
    if target_date not in df["date"].values:
        print("❌ 没有目标日期")
        return
    
    target_row = df[df["date"] == target_date].iloc[0]
    
    print(f"\n{'='*70}")
    print("2025-01-02的LLV/HHV计算:")
    print(f"{'='*70}")
    print(f"close = {target_row['close']:.4f}")
    print(f"LLV(LOW,27) = {target_row['LLV_27']:.4f}")
    print(f"HHV(HIGH,27) = {target_row['HHV_27']:.4f}")
    print(f"VAR26 = {target_row['VAR26']:.4f}")
    
    # 检查27天范围
    target_idx = df[df["date"] == target_date].index[0]
    start_idx = max(0, target_idx - 26)
    
    print(f"\n27天窗口:")
    print(f"索引范围: {start_idx} 到 {target_idx}")
    print(f"日期范围: {df['date'].iloc[start_idx].date()} 到 {df['date'].iloc[target_idx].date()}")
    
    # 检查这个范围内的实际最低和最高价
    window_df = df.iloc[start_idx:target_idx+1]
    actual_min = window_df["low"].min()
    actual_max = window_df["high"].max()
    
    print(f"\n实际LLV = {actual_min:.4f}")
    print(f"实际HHV = {actual_max:.4f}")
    
    # 如果数据不完整，可能LLV/HHV不对
    if (target_idx - start_idx + 1) < 27:
        print(f"\n⚠️ 窗口内只有 {target_idx - start_idx + 1} 天数据！")
        print("这会导致LLV/HHV计算不准确！")


if __name__ == "__main__":
    check_llv_hhv()
