"""获取完整的VAR26历史序列"""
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


def get_full_var26():
    """获取完整的VAR26序列"""
    symbol = "600036"
    df = load_single_stock_pd(symbol)
    
    if df is None:
        print("❌ 没有数据")
        return
    
    print(f"📊 数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min().date()} 到 {df['date'].max().date()}")
    
    # 计算VAR26
    df["LLV_27"] = df["low"].rolling(27, min_periods=1).min()
    df["HHV_27"] = df["high"].rolling(27, min_periods=1).max()
    df["VAR26"] = 100 * (df["close"] - df["LLV_27"]) / (df["HHV_27"] - df["LLV_27"] + 1e-10)
    
    # 找到2025-01-02的索引
    target_date = pd.to_datetime("2025-01-02")
    target_idx = df[df["date"] == target_date].index[0]
    
    print(f"\n2025-01-02的索引: {target_idx}")
    
    # 获取从索引0到目标索引的所有VAR26值
    var26_full = df["VAR26"].iloc[:target_idx+1].values
    
    print(f"VAR26序列长度: {len(var26_full)}")
    print(f"\nVAR26最后30个值:")
    print(var26_full[-30:])
    
    # 计算递归SMA
    def tdx_sma(arr, n, m):
        out = np.zeros_like(arr, dtype=np.float64)
        for i in range(1, len(arr)):
            out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
        return out
    
    var28 = tdx_sma(var26_full, 3, 1)
    sd = tdx_sma(var28, 3, 1)
    zd = tdx_sma(sd, 3, 1)
    
    print(f"\n{'='*70}")
    print("递归计算结果:")
    print(f"{'='*70}")
    print(f"VAR28[-1]: {var28[-1]:.4f}")
    print(f"SD[-1]: {sd[-1]:.4f}")
    print(f"ZD[-1]: {zd[-1]:.4f}")
    print(f"\n期望SD: 85.45")
    print(f"期望ZD: 82.83")


if __name__ == "__main__":
    get_full_var26()
