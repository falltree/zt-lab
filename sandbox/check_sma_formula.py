"""仔细检查SMA公式实现"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
import numpy as np
from datetime import datetime


def load_single_stock_pd_fixed(symbol):
    """加载数据并去重"""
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


def check_sma_formula():
    """检查SMA公式"""
    symbol = "600036"
    df = load_single_stock_pd_fixed(symbol)
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 数据行数: {len(df)}")
    
    # 测试SMA公式
    # 通达信: SMA(X, N, M) = (M*X + (N-M)*SMA_prev) / N
    # 对于 SMA(VAR26, 3, 1): N=3, M=1
    # SMA = (1*X + 2*SMA_prev) / 3
    
    # 简单测试
    test_data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    
    print(f"\n{'='*70}")
    print("SMA公式测试")
    print(f"{'='*70}")
    
    print(f"\n测试数据: {test_data}")
    
    # 手动计算SMA
    result = np.zeros(5)
    result[0] = test_data[0]
    for i in range(1, 5):
        result[i] = (1 * test_data[i] + 2 * result[i-1]) / 3
    
    print(f"SMA结果: {result}")
    
    # 用Pandas验证
    s = pd.Series(test_data)
    panda_sma = s.ewm(alpha=1/3, adjust=False).mean().values
    print(f"Pandas EWM: {panda_sma}")
    
    # 检查是否一致
    print(f"\n差异: {np.abs(result - panda_sma)}")


def verify_var26_calculation():
    """验证VAR26计算"""
    symbol = "600036"
    df = load_single_stock_pd_fixed(symbol)
    
    if df is None:
        return
    
    print(f"\n{'='*70}")
    print("VAR26计算验证")
    print(f"{'='*70}")
    
    # 找到2025-01-02
    target_date = pd.to_datetime("2025-01-02")
    mask = df["date"] == target_date
    
    if not mask.any():
        print("❌ 没有找到目标日期")
        return
    
    target_idx = df[mask].index[0]
    target_row = df[mask].iloc[0]
    
    print(f"\n目标日期: {target_date.date()}")
    print(f"目标索引: {target_idx}")
    print(f"收盘价: {target_row['close']}")
    
    # 计算27天前的索引
    start_idx = max(0, target_idx - 26)
    print(f"窗口起始索引: {start_idx}")
    print(f"窗口大小: {target_idx - start_idx + 1}")
    
    # 获取窗口数据
    window_df = df.iloc[start_idx:target_idx+1]
    
    print(f"\n27天窗口内的日期范围: {window_df['date'].iloc[0].date()} 到 {window_df['date'].iloc[-1].date()}")
    print(f"窗口内数据行数: {len(window_df)}")
    
    # 计算LLV和HHV
    llv = window_df["low"].min()
    hhv = window_df["high"].max()
    
    print(f"\nLLV(LOW,27) = {llv}")
    print(f"HHV(HIGH,27) = {hhv}")
    
    # VAR26
    close = target_row["close"]
    var26 = 100 * (close - llv) / (hhv - llv + 1e-10)
    print(f"VAR26 = {var26}")
    
    # 期望值计算
    print(f"\n期望的VAR26约等于 77.58 (从之前的结果反推)")
    print(f"如果期望SD=85.45, ZD=82.83, 那么VAR26应该是多少?")


if __name__ == "__main__":
    check_sma_formula()
    verify_var26_calculation()
