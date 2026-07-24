"""使用更早的数据重新计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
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


def compute_dxqr_exact(df: pl.DataFrame) -> pl.DataFrame:
    """精确实现通达信DXQR公式"""
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    
    n = len(close)
    
    # UP = SMA(IF(CLOSE>REF(CLOSE,1), CLOSE-REF(CLOSE,1),0),3,1)
    UP_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff > 0:
            UP_raw[i] = diff
    
    UP = np.zeros(n)
    UP[0] = UP_raw[0]
    for i in range(1, n):
        UP[i] = (1 * UP_raw[i] + 2 * UP[i-1]) / 3
    
    # DN = SMA(IF(CLOSE<=REF(CLOSE,1),ABS(CLOSE-REF(CLOSE,1)),0),3,1)
    DN_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff <= 0:
            DN_raw[i] = -diff
    
    DN = np.zeros(n)
    DN[0] = DN_raw[0]
    for i in range(1, n):
        DN[i] = (1 * DN_raw[i] + 2 * DN[i-1]) / 3
    
    # 指标 = 100 * UP / (UP + DN)
    ind = 100 * UP / (UP + DN + 1e-10)
    
    # QD = EMA(指标, 3)
    QD = np.zeros(n)
    QD[0] = ind[0]
    alpha = 2 / (3 + 1)
    for i in range(1, n):
        QD[i] = alpha * ind[i] + (1 - alpha) * QD[i-1]
    
    # VAR26 = (CLOSE - LLV(LOW,27)) / (HHV(HIGH,27) - LLV(LOW,27)) * 100
    LLV_LOW = np.zeros(n)
    HHV_HIGH = np.zeros(n)
    
    for i in range(n):
        start = max(0, i - 26)
        LLV_LOW[i] = np.min(low[start:i+1])
        HHV_HIGH[i] = np.max(high[start:i+1])
    
    VAR26 = 100 * (close - LLV_LOW) / (HHV_HIGH - LLV_LOW + 1e-10)
    
    # VAR28 = SMA(VAR26, 3, 1)
    VAR28 = np.zeros(n)
    VAR28[0] = VAR26[0]
    for i in range(1, n):
        VAR28[i] = (1 * VAR26[i] + 2 * VAR28[i-1]) / 3
    
    # SD = SMA(VAR28, 3, 1)
    SD = np.zeros(n)
    SD[0] = VAR28[0]
    for i in range(1, n):
        SD[i] = (1 * VAR28[i] + 2 * SD[i-1]) / 3
    
    # ZD = SMA(SD, 3, 1)
    ZD = np.zeros(n)
    ZD[0] = SD[0]
    for i in range(1, n):
        ZD[i] = (1 * SD[i] + 2 * ZD[i-1]) / 3
    
    # JQD = ATAN((QD - REF(QD,1)) / 5) * 57.3
    JQD = np.zeros(n)
    for i in range(1, n):
        JQD[i] = np.arctan((QD[i] - QD[i-1]) / 5) * 57.3
    
    # JSD = ATAN((SD - REF(SD,1)) / 5) * 57.3
    JSD = np.zeros(n)
    for i in range(1, n):
        JSD[i] = np.arctan((SD[i] - SD[i-1]) / 5) * 57.3
    
    # JZD = ATAN((ZD - REF(ZD,1)) / 5) * 57.3
    JZD = np.zeros(n)
    for i in range(1, n):
        JZD[i] = np.arctan((ZD[i] - ZD[i-1]) / 5) * 57.3
    
    return df.with_columns([
        pl.Series("qd", QD),
        pl.Series("sd", SD),
        pl.Series("zd", ZD),
        pl.Series("jqd", JQD),
        pl.Series("jsd", JSD),
        pl.Series("jzd", JZD),
    ])


def test_with_early_data():
    """使用更早的数据测试"""
    symbol = "600036"
    
    # 加载更早的数据（2022年开始）
    df = load_single_stock(symbol, "2022-01-01", "2026-04-30")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 计算DXQR
    df = compute_dxqr_exact(df)
    
    # 测试日期
    test_dates = [
        ("2025-01-02", {"qd": 42.81, "sd": 85.45, "zd": 82.83, "jqd": -77.04, "jsd": -20.36, "jzd": 14.70}),
        ("2026-04-01", {"qd": 60.56, "sd": 62.43, "zd": 63.25, "jqd": 70.69, "jsd": 15.47, "jzd": -4.71}),
    ]
    
    print(f"\n{'='*80}")
    print("DXQR计算结果 (使用2022年开始的数据)")
    print(f"{'='*80}")
    
    for date_str, expected in test_dates:
        target_dt = date(*map(int, date_str.split('-')))
        
        row = df.filter(pl.col("date") == target_dt).to_dicts()
        
        if len(row) == 0:
            print(f"\n❌ {date_str}: 没有找到数据")
            continue
        
        row = row[0]
        
        print(f"\n📆 {date_str}:")
        print(f"    基础: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
        
        print(f"\n    计算值 vs 期望值:")
        for key in ["qd", "sd", "zd", "jqd", "jsd", "jzd"]:
            computed = row[key]
            expected_val = expected[key]
            diff = computed - expected_val
            status = "✅" if abs(diff) < 0.5 else "❌"
            
            print(f"    {status} {key}: {computed:8.4f} (期望: {expected_val:.2f}, 差: {diff:+.4f})")


if __name__ == "__main__":
    test_with_early_data()
