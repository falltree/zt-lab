"""检查原始数据"""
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


def check_data():
    """检查数据"""
    symbol = "600036"
    
    # 加载数据
    df = load_single_stock(symbol, "2024-12-20", "2025-01-10")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    
    print(f"\n{'='*80}")
    print("原始数据检查:")
    print(f"{'='*80}")
    
    # 打印所有数据
    for row in df.to_dicts():
        date_str = row['date'].strftime("%Y-%m-%d")
        print(f"\n📆 {date_str}:")
        print(f"    open={row['open']:.4f}")
        print(f"    high={row['high']:.4f}")
        print(f"    low={row['low']:.4f}")
        print(f"    close={row['close']:.4f}")
        print(f"    volume={row['volume']:,}")
        print(f"    amount={row['amount']:,}")
    
    # 计算LLV/HHV
    print(f"\n{'='*80}")
    print("LLV/HHV计算:")
    print(f"{'='*80}")
    
    low_arr = df["low"].to_numpy()
    high_arr = df["high"].to_numpy()
    
    for i, row in enumerate(df.to_dicts()):
        date_str = row['date'].strftime("%Y-%m-%d")
        
        # 计算LLV(27)和HHV(27)
        start = max(0, i - 26)
        llv = min(low_arr[start:i+1])
        hhv = max(high_arr[start:i+1])
        
        close = row['close']
        var26 = 100 * (close - llv) / (hhv - llv + 1e-10)
        
        print(f"\n📆 {date_str}:")
        print(f"    LLV(27)={llv:.4f}")
        print(f"    HHV(27)={hhv:.4f}")
        print(f"    VAR26={var26:.4f}")


if __name__ == "__main__":
    check_data()
