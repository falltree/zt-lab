"""验证LLV/HHV计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import pandas as pd
import numpy as np
from datetime import datetime, date


def load_single_stock(symbol, start_date, end_date):
    """加载单股票数据"""
    from core.path_guard import PathGuard
    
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
            df = pl.read_parquet(data_file)
            df = df.filter(pl.col("symbol") == symbol)
            
            if len(df) > 0:
                df = df.filter(
                    (pl.col("date") >= start_dt) & 
                    (pl.col("date") <= end_dt)
                )
                
                if len(df) > 0:
                    all_dfs.append(df)
        
        if current_dt.month == 12:
            current_dt = datetime(current_dt.year + 1, 1, 1)
        else:
            current_dt = datetime(current_dt.year, current_dt.month + 1, 1)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs, rechunk=True)
    df = df.sort("date")
    df = df.unique(subset=["date"], keep="last")
    
    return df


def verify_var26():
    """验证VAR26计算"""
    symbol = "600036"
    
    # 加载数据
    df = load_single_stock(symbol, "2024-11-01", "2025-01-10")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    
    # 转换为Pandas
    df_pd = df.to_pandas()
    
    # 计算LLV和HHV
    df_pd["LLV_27"] = df_pd["low"].rolling(27, min_periods=1).min()
    df_pd["HHV_27"] = df_pd["high"].rolling(27, min_periods=1).max()
    df_pd["VAR26"] = 100 * (df_pd["close"] - df_pd["LLV_27"]) / (df_pd["HHV_27"] - df_pd["LLV_27"] + 1e-10)
    
    # 找到2025-01-02
    target_date = pd.to_datetime("2025-01-02")
    row = df_pd[df_pd["date"] == target_date]
    
    if len(row) > 0:
        print(f"\n{'='*70}")
        print("2025-01-02 的VAR26计算:")
        print(f"{'='*70}")
        print(f"LLV(LOW,27) = {row['LLV_27'].iloc[0]:.4f}")
        print(f"HHV(HIGH,27) = {row['HHV_27'].iloc[0]:.4f}")
        print(f"VAR26 = {row['VAR26'].iloc[0]:.4f}")
        
        # 显示27天范围内的最低和最高价
        print(f"\n27天范围内的数据:")
        idx = df_pd[df_pd["date"] == target_date].index[0]
        start_idx = max(0, idx - 26)
        
        print(f"索引范围: {start_idx} 到 {idx}")
        print(f"日期范围: {df_pd['date'].iloc[start_idx].date()} 到 {df_pd['date'].iloc[idx].date()}")
        
        # 计算手动的LLV/HHV
        manual_llv = df_pd["low"].iloc[start_idx:idx+1].min()
        manual_hhv = df_pd["high"].iloc[start_idx:idx+1].max()
        
        print(f"\n手动计算:")
        print(f"LLV(LOW,27) = {manual_llv:.4f}")
        print(f"HHV(HIGH,27) = {manual_hhv:.4f}")
        
        # 检查是否有NaN值
        has_nan = df_pd["low"].iloc[start_idx:idx+1].isna().any()
        print(f"\n范围内是否有NaN值: {has_nan}")
    
    else:
        print("❌ 没有找到2025-01-02")


if __name__ == "__main__":
    verify_var26()
