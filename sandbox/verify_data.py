"""验证原始数据"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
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


def verify_data():
    """验证数据"""
    symbol = "600036"
    
    # 加载数据
    df = load_single_stock(symbol, "2025-01-01", "2025-01-05")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    print(f"\n{'='*70}")
    print("原始数据:")
    print(f"{'='*70}")
    
    for row in df.to_dicts():
        date_str = row['date'].strftime("%Y-%m-%d")
        print(f"\n📆 {date_str}:")
        print(f"    open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
        print(f"    volume={row['volume']:,} amount={row['amount']:,}")
    
    # 计算一些基础指标
    print(f"\n{'='*70}")
    print("计算指标:")
    print(f"{'='*70}")
    
    df = df.with_columns([
        pl.col("close").shift(1).alias("prev_close"),
        (pl.col("close") - pl.col("close").shift(1)).alias("delta"),
    ])
    
    for row in df.to_dicts():
        date_str = row['date'].strftime("%Y-%m-%d")
        print(f"\n📆 {date_str}:")
        print(f"    prev_close={row['prev_close']:.2f} delta={row['delta']:.2f}")
    
    # 检查LLV和HHV
    print(f"\n{'='*70}")
    print("LLV/HHV测试:")
    print(f"{'='*70}")
    
    df = df.with_columns([
        pl.col("low").rolling_min(27, min_samples=1).alias("LLV_27"),
        pl.col("high").rolling_max(27, min_samples=1).alias("HHV_27"),
    ])
    
    for row in df.to_dicts():
        date_str = row['date'].strftime("%Y-%m-%d")
        print(f"\n📆 {date_str}:")
        print(f"    LLV(27)={row['LLV_27']:.2f} HHV(27)={row['HHV_27']:.2f}")


if __name__ == "__main__":
    verify_data()
