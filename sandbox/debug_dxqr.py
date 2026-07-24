"""详细调试DXQR计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from datetime import datetime


def load_data(symbol):
    """加载股票数据"""
    from core.path_guard import PathGuard
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2015, 2026):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs).sort("date")
    return df


def tdx_sma(arr, n, m):
    """通达信SMA递归"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    out[0] = arr[0]
    
    for i in range(1, len(arr)):
        out[i] = (m * arr[i] + (n - m) * out[i-1]) / n
    
    return out


def tdx_ema(arr, n):
    """通达信EMA递归"""
    out = np.empty_like(arr, dtype=np.float64)
    out[:] = np.nan
    
    if len(arr) == 0:
        return out
    
    alpha = 2.0 / (n + 1)
    out[0] = arr[0]
    
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i-1]
    
    return out


def compute_dxqr(df):
    """计算DXQR并输出中间结果"""
    close = df["close"].to_numpy()
    dates = df["date"].to_list()
    
    n = len(close)
    
    # UP
    UP_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff > 0:
            UP_raw[i] = diff
    
    UP = tdx_sma(UP_raw, 3, 1)
    
    # DN
    DN_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff <= 0:
            DN_raw[i] = -diff
    
    DN = tdx_sma(DN_raw, 3, 1)
    
    # 指标
    ind = 100 * UP / (UP + DN + 1e-10)
    
    # QD
    QD = tdx_ema(ind, 3)
    
    # 创建结果DataFrame
    result = df.with_columns([
        pl.Series("UP_raw", UP_raw),
        pl.Series("UP", UP),
        pl.Series("DN_raw", DN_raw),
        pl.Series("DN", DN),
        pl.Series("ind", ind),
        pl.Series("qd", QD),
    ])
    
    return result


def main():
    """主函数"""
    symbol = "600036"
    df = load_data(symbol)
    
    if df is None:
        print("❌ 没有数据")
        return
    
    print(f"📊 {symbol} 数据行数: {len(df)}")
    
    # 计算DXQR
    df = compute_dxqr(df)
    
    # 找到2025-01-02附近的数据
    target_idx = None
    for i, date in enumerate(df["date"].to_list()):
        if date == datetime(2025, 1, 2).date():
            target_idx = i
            break
    
    if target_idx is None:
        print("❌ 没有找到2025-01-02")
        return
    
    # 显示目标日期前后5天的数据
    start_idx = max(0, target_idx - 5)
    end_idx = min(len(df), target_idx + 6)
    
    print(f"\n{'='*80}")
    print(f"📆 2025-01-02 附近的DXQR计算过程")
    print(f"{'='*80}")
    
    subset = df.slice(start_idx, end_idx - start_idx)
    
    print(subset.select([
        "date", "close", "UP_raw", "UP", "DN_raw", "DN", "ind", "qd"
    ]))
    
    # 显示目标日期的计算值
    target_row = df.filter(pl.col("date") == datetime(2025, 1, 2).date()).to_dicts()[0]
    print(f"\n📈 2025-01-02 计算结果:")
    print(f"   close: {target_row['close']:.4f}")
    print(f"   UP: {target_row['UP']:.4f}")
    print(f"   DN: {target_row['DN']:.4f}")
    print(f"   ind: {target_row['ind']:.4f}")
    print(f"   qd: {target_row['qd']:.4f}")
    print(f"   期望 qd: 42.81")


if __name__ == "__main__":
    main()
