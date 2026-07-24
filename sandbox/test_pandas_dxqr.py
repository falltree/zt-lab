"""用Pandas EWM验证完整计算"""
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


def compute_dxqr_pandas(df):
    """用纯Pandas/Pandas计算DXQR"""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    
    # UP = IF(CLOSE>REF(CLOSE,1), CLOSE-REF(CLOSE,1), 0)
    UP_raw = np.where(close > close.shift(1), close - close.shift(1), 0)
    
    # DN = IF(CLOSE<=REF(CLOSE,1), ABS(CLOSE-REF(CLOSE,1)), 0)
    DN_raw = np.where(close <= close.shift(1), np.abs(close - close.shift(1)), 0)
    
    # UP = SMA(UP_raw, 3, 1) = (1*UP_raw + 2*UP_prev) / 3
    UP = pd.Series(UP_raw).ewm(alpha=1/3, adjust=False).mean()
    
    # DN = SMA(DN_raw, 3, 1)
    DN = pd.Series(DN_raw).ewm(alpha=1/3, adjust=False).mean()
    
    # 指标 = 100 * UP / (UP + DN)
    ind = 100 * UP / (UP + DN + 1e-10)
    
    # QD = EMA(指标, 3)
    QD = ind.ewm(alpha=2/(3+1), adjust=False).mean()
    
    # VAR26
    VAR26 = 100 * (close - low.rolling(27, min_periods=1).min()) / \
            (high.rolling(27, min_periods=1).max() - low.rolling(27, min_periods=1).min() + 1e-10)
    
    # VAR28 = SMA(VAR26, 3, 1)
    VAR28 = VAR26.ewm(alpha=1/3, adjust=False).mean()
    
    # SD = SMA(VAR28, 3, 1)
    SD = VAR28.ewm(alpha=1/3, adjust=False).mean()
    
    # ZD = SMA(SD, 3, 1)
    ZD = SD.ewm(alpha=1/3, adjust=False).mean()
    
    # JQD = ATAN((QD - QD.shift(1)) / 5) * 57.3
    JQD = np.arctan((QD - QD.shift(1)) / 5) * 57.3
    
    # JSD = ATAN((SD - SD.shift(1)) / 5) * 57.3
    JSD = np.arctan((SD - SD.shift(1)) / 5) * 57.3
    
    # JZD = ATAN((ZD - ZD.shift(1)) / 5) * 57.3
    JZD = np.arctan((ZD - ZD.shift(1)) / 5) * 57.3
    
    df = df.copy()
    df["qd"] = QD
    df["sd"] = SD
    df["zd"] = ZD
    df["jqd"] = JQD
    df["jsd"] = JSD
    df["jzd"] = JZD
    
    return df


def test_pandas_dxqr():
    """测试Pandas版本"""
    symbol = "600036"
    df = load_single_stock_pd_fixed(symbol)
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min().date()} 到 {df['date'].max().date()}")
    
    # 计算
    df = compute_dxqr_pandas(df)
    
    # 测试
    test_dates = [
        ("2025-01-02", {"qd": 42.81, "sd": 85.45, "zd": 82.83, "jqd": -77.04, "jsd": -20.36, "jzd": 14.70}),
        ("2026-04-01", {"qd": 60.56, "sd": 62.43, "zd": 63.25, "jqd": 70.69, "jsd": 15.47, "jzd": -4.71}),
    ]
    
    print(f"\n{'='*80}")
    print("Pandas EWM版本计算结果")
    print(f"{'='*80}")
    
    for date_str, expected in test_dates:
        target_date = pd.to_datetime(date_str)
        mask = df["date"] == target_date
        
        if mask.any():
            row = df[mask].iloc[0]
            
            print(f"\n📆 {date_str}:")
            print(f"    计算值 vs 期望值:")
            for key in ["qd", "sd", "zd", "jqd", "jsd", "jzd"]:
                computed = row[key]
                expected_val = expected[key]
                diff = computed - expected_val
                status = "✅" if abs(diff) < 0.5 else "❌"
                
                print(f"    {status} {key}: {computed:8.4f} (期望: {expected_val:.2f}, 差: {diff:+.4f})")


if __name__ == "__main__":
    test_pandas_dxqr()
