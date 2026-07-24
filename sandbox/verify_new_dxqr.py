"""严格按照用户指令验证：2023年1月和2025年1月，两个股票，DXQR 6个因子"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np
from datetime import datetime
from core.path_guard import PathGuard


def compute_dxqr(df):
    """计算DXQR 6个核心因子：QD, SD, ZD, JQD, JSD, JZD"""
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    
    n = len(close)
    
    # UP = SMA(IF(CLOSE>REF(CLOSE,1), CLOSE-REF(CLOSE,1), 0), 3, 1)
    UP_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff > 0:
            UP_raw[i] = diff
    
    UP = np.empty_like(UP_raw)
    UP[0] = UP_raw[0]
    for i in range(1, n):
        UP[i] = (1 * UP_raw[i] + 2 * UP[i-1]) / 3
    
    # DN = SMA(IF(CLOSE<=REF(CLOSE,1), ABS(CLOSE-REF(CLOSE,1)), 0), 3, 1)
    DN_raw = np.zeros(n)
    for i in range(1, n):
        diff = close[i] - close[i-1]
        if diff <= 0:
            DN_raw[i] = -diff
    
    DN = np.empty_like(DN_raw)
    DN[0] = DN_raw[0]
    for i in range(1, n):
        DN[i] = (1 * DN_raw[i] + 2 * DN[i-1]) / 3
    
    # 指标 = 100 * UP / (UP + DN)
    ind = 100 * UP / (UP + DN + 1e-10)
    
    # QD = EMA(指标, 3)
    QD = np.empty_like(ind)
    QD[0] = ind[0]
    alpha = 2 / (3 + 1)
    for i in range(1, n):
        QD[i] = alpha * ind[i] + (1 - alpha) * QD[i-1]
    
    # VAR26 = (CLOSE - LLV(LOW,27)) / (HHV(HIGH,27) - LLV(LOW,27)) * 100
    VAR26 = np.empty_like(close)
    for i in range(n):
        start = max(0, i - 26)
        window_low = low[start:i+1]
        window_high = high[start:i+1]
        llv = np.min(window_low)
        hhv = np.max(window_high)
        VAR26[i] = 100 * (close[i] - llv) / (hhv - llv + 1e-10)
    
    # VAR28 = SMA(VAR26, 3, 1)
    VAR28 = np.empty_like(VAR26)
    VAR28[0] = VAR26[0]
    for i in range(1, n):
        VAR28[i] = (1 * VAR26[i] + 2 * VAR28[i-1]) / 3
    
    # SD = SMA(VAR28, 3, 1)
    SD = np.empty_like(VAR28)
    SD[0] = VAR28[0]
    for i in range(1, n):
        SD[i] = (1 * VAR28[i] + 2 * SD[i-1]) / 3
    
    # ZD = SMA(SD, 3, 1)
    ZD = np.empty_like(SD)
    ZD[0] = SD[0]
    for i in range(1, n):
        ZD[i] = (1 * SD[i] + 2 * ZD[i-1]) / 3
    
    # JQD = ATAN((MA(QD,1) - REF(MA(QD,1),1)) / 5) * 57.3
    JQD = np.empty_like(QD)
    JQD[0] = 0.0
    for i in range(1, n):
        diff = QD[i] - QD[i-1]
        JQD[i] = np.arctan(diff / 5) * 57.3
    
    # JSD = ATAN((MA(SD,1) - REF(MA(SD,1),1)) / 5) * 57.3
    JSD = np.empty_like(SD)
    JSD[0] = 0.0
    for i in range(1, n):
        diff = SD[i] - SD[i-1]
        JSD[i] = np.arctan(diff / 5) * 57.3
    
    # JZD = ATAN((MA(ZD,1) - REF(MA(ZD,1),1)) / 5) * 57.3
    JZD = np.empty_like(ZD)
    JZD[0] = 0.0
    for i in range(1, n):
        diff = ZD[i] - ZD[i-1]
        JZD[i] = np.arctan(diff / 5) * 57.3
    
    return df.with_columns([
        pl.Series("qd", QD),
        pl.Series("sd", SD),
        pl.Series("zd", ZD),
        pl.Series("jqd", JQD),
        pl.Series("jsd", JSD),
        pl.Series("jzd", JZD),
    ])


def load_stock_data(symbol, start_year):
    """加载股票数据"""
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(start_year, 2027):
        for month in range(1, 13):
            data_path = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_path.exists():
                df = pl.read_parquet(data_path)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs).sort("date")
    return df


def get_month_trading_days(df, year, month):
    """获取指定月份的交易日"""
    month_df = df.filter(
        (pl.col("date").dt.year() == year) &
        (pl.col("date").dt.month() == month)
    )
    
    return month_df["date"].to_list()


def main():
    """主函数"""
    print("="*80)
    print("DXQR 6个因子验证 - 2023年1月和2025年1月")
    print("="*80)
    
    # 两个测试股票
    test_stocks = [
        "002393",
        "300217"
    ]
    
    for symbol in test_stocks:
        print(f"\n{'-'*80}")
        print(f"股票: {symbol}")
        print(f"{'-'*80}")
        
        # 加载数据
        df = load_stock_data(symbol, 2020)
        
        if df is None:
            print(f"  ❌ 未找到数据")
            continue
        
        # 计算DXQR
        df = compute_dxqr(df)
        
        # 2023年1月
        print(f"\n  === 2023年1月 ===")
        days_2023 = get_month_trading_days(df, 2023, 1)
        if len(days_2023) > 0:
            test_days_2023 = days_2023[:2] + days_2023[-2:]
            for date in test_days_2023:
                row = df.filter(pl.col("date") == date).to_dicts()[0]
                print(f"  {date}:")
                print(f"    - qd:  {row['qd']:.4f}")
                print(f"    - sd:  {row['sd']:.4f}")
                print(f"    - zd:  {row['zd']:.4f}")
                print(f"    - jqd: {row['jqd']:.4f}")
                print(f"    - jsd: {row['jsd']:.4f}")
                print(f"    - jzd: {row['jzd']:.4f}")
        
        # 2025年1月
        print(f"\n  === 2025年1月 ===")
        days_2025 = get_month_trading_days(df, 2025, 1)
        if len(days_2025) > 0:
            test_days_2025 = days_2025[:2] + days_2025[-2:]
            for date in test_days_2025:
                row = df.filter(pl.col("date") == date).to_dicts()[0]
                print(f"  {date}:")
                print(f"    - qd:  {row['qd']:.4f}")
                print(f"    - sd:  {row['sd']:.4f}")
                print(f"    - zd:  {row['zd']:.4f}")
                print(f"    - jqd: {row['jqd']:.4f}")
                print(f"    - jsd: {row['jsd']:.4f}")
                print(f"    - jzd: {row['jzd']:.4f}")


if __name__ == "__main__":
    main()
