"""使用参考代码直接计算"""
import sys
sys.path.insert(0, '/home/falltree')
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
from datetime import datetime
from formula.factors.factors_dxqr import factor_dxqr


def load_single_stock_pd(symbol, start_date, end_date):
    """加载单股票数据为Pandas DataFrame"""
    from core.path_guard import PathGuard
    from pathlib import Path
    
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
            df = pd.read_parquet(data_file)
            df = df[df["symbol"] == symbol]
            
            if len(df) > 0:
                df = df[(df["date"].dt.date >= start_dt.date()) & (df["date"].dt.date <= end_dt.date())]
                
                if len(df) > 0:
                    all_dfs.append(df)
        
        if current_dt.month == 12:
            current_dt = datetime(current_dt.year + 1, 1, 1)
        else:
            current_dt = datetime(current_dt.year, current_dt.month + 1, 1)
    
    if not all_dfs:
        return None
    
    df = pd.concat(all_dfs)
    df = df.sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="last")
    
    return df


def test_reference_code():
    """使用参考代码计算"""
    symbol = "600036"
    
    # 加载数据
    df = load_single_stock_pd(symbol, "2023-01-01", "2026-04-01")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 数据行数: {len(df)}")
    
    # 使用参考代码计算
    df = factor_dxqr(df)
    
    # 目标日期
    target_dates = ["2025-01-02", "2026-04-01"]
    
    print(f"\n{'='*70}")
    print("参考代码计算结果")
    print(f"{'='*70}")
    
    for date_str in target_dates:
        target_dt = datetime.strptime(date_str, "%Y-%m-%d")
        
        if target_dt in df["date"].values:
            row = df[df["date"] == target_dt].iloc[0]
            
            print(f"\n📆 {date_str}:")
            print(f"    基础: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
            print(f"    DXQR: qd={row['qd']:.4f}  sd={row['sd']:.4f}  zd={row['zd']:.4f}")
            print(f"    J系列: jqd={row['jqd']:.4f}  jsd={row['jsd']:.4f}  jzd={row['jzd']:.4f}")
        else:
            print(f"\n❌ {date_str}: 没有找到数据")
    
    # 打印期望值对比
    print(f"\n{'='*70}")
    print("用户提供的期望值")
    print(f"{'='*70}")
    print("2025-01-02:")
    print("    qd=42.81  sd=85.45  zd=82.83  jqd=-77.04  jsd=-20.36  jzd=14.70")
    print("2026-04-01:")
    print("    qd=60.56  sd=62.43  zd=63.25  jqd=70.69  jsd=15.47  jzd=-4.71")


if __name__ == "__main__":
    test_reference_code()
