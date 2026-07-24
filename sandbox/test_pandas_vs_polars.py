"""对比测试：找出Polars与Pandas的差异"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import pandas as pd
import numpy as np
from datetime import datetime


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


def test_pandas_vs_polars():
    """测试Pandas和Polars的差异"""
    symbol = "600036"
    
    # 加载数据
    df_pl = load_single_stock(symbol, "2023-01-01", "2026-04-01")
    
    if df_pl is None:
        print("❌ 没有找到数据")
        return
    
    # 转换为Pandas
    df_pd = df_pl.to_pandas()
    
    print(f"📊 数据行数: {len(df_pl)}")
    
    # 测试LLV和HHV
    print("\n🔬 测试LLV/HHV差异:")
    
    # Pandas版本
    llv_pd = df_pd["low"].rolling(27, min_periods=1).min().values
    hhv_pd = df_pd["high"].rolling(27, min_periods=1).max().values
    
    # Polars版本
    llv_pl = df_pl["low"].rolling_min(27, min_periods=1).to_numpy()
    hhv_pl = df_pl["high"].rolling_max(27, min_periods=1).to_numpy()
    
    # 对比
    llv_diff = np.abs(llv_pd - llv_pl).max()
    hhv_diff = np.abs(hhv_pd - hhv_pl).max()
    
    print(f"    LLV最大差异: {llv_diff:.10f}")
    print(f"    HHV最大差异: {hhv_diff:.10f}")
    
    # 测试VAR26
    print("\n🔬 测试VAR26差异:")
    
    var26_pd = 100 * (df_pd["close"].values - llv_pd) / (hhv_pd - llv_pd + 1e-10)
    var26_pl = 100 * (df_pl["close"].to_numpy() - llv_pl) / (hhv_pl - llv_pl + 1e-10)
    
    var26_diff = np.abs(var26_pd - var26_pl).max()
    print(f"    VAR26最大差异: {var26_diff:.10f}")
    
    # 测试VAR28递归
    print("\n🔬 测试VAR28差异:")
    
    var28_pd = np.zeros(len(var26_pd))
    var28_pd[0] = var26_pd[0] if not np.isnan(var26_pd[0]) else 0
    for i in range(1, len(var28_pd)):
        if not np.isnan(var26_pd[i]):
            var28_pd[i] = (1 * var26_pd[i] + 2 * var28_pd[i-1]) / 3
        else:
            var28_pd[i] = var28_pd[i-1]
    
    var28_pl = np.zeros(len(var26_pl))
    var28_pl[0] = var26_pl[0] if not np.isnan(var26_pl[0]) else 0
    for i in range(1, len(var28_pl)):
        if not np.isnan(var26_pl[i]):
            var28_pl[i] = (1 * var26_pl[i] + 2 * var28_pl[i-1]) / 3
        else:
            var28_pl[i] = var28_pl[i-1]
    
    var28_diff = np.abs(var28_pd - var28_pl).max()
    print(f"    VAR28最大差异: {var28_diff:.10f}")
    
    # 测试SD递归
    print("\n🔬 测试SD差异:")
    
    sd_pd = np.zeros(len(var28_pd))
    sd_pd[0] = var28_pd[0] if not np.isnan(var28_pd[0]) else 0
    for i in range(1, len(sd_pd)):
        if not np.isnan(var28_pd[i]):
            sd_pd[i] = (1 * var28_pd[i] + 2 * sd_pd[i-1]) / 3
        else:
            sd_pd[i] = sd_pd[i-1]
    
    sd_pl = np.zeros(len(var28_pl))
    sd_pl[0] = var28_pl[0] if not np.isnan(var28_pl[0]) else 0
    for i in range(1, len(sd_pl)):
        if not np.isnan(var28_pl[i]):
            sd_pl[i] = (1 * var28_pl[i] + 2 * sd_pl[i-1]) / 3
        else:
            sd_pl[i] = sd_pl[i-1]
    
    sd_diff = np.abs(sd_pd - sd_pl).max()
    print(f"    SD最大差异: {sd_diff:.10f}")
    
    # 打印目标日期的对比
    print("\n📊 目标日期对比:")
    
    target_dates = ["2025-01-02", "2026-04-01"]
    
    for date_str in target_dates:
        target_dt = datetime.strptime(date_str, "%Y-%m-%d")
        
        # 找到索引
        idx_pd = df_pd[df_pd["date"] == target_dt].index[0]
        idx_pl = df_pl.filter(pl.col("date") == target_dt).to_dicts()[0]["date"]
        
        print(f"\n    {date_str}:")
        print(f"        SD (Pandas): {sd_pd[idx_pd]:.4f}")
        print(f"        SD (Polars): {sd_pl[idx_pd]:.4f}")
        print(f"        差异: {sd_pd[idx_pd] - sd_pl[idx_pd]:.4f}")


if __name__ == "__main__":
    test_pandas_vs_polars()
