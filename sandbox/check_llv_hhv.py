"""检查LLV/HHV计算范围"""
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


def check_llv_hhv():
    """检查LLV/HHV计算"""
    symbol = "600036"
    
    # 加载2024年全年数据
    df = load_single_stock(symbol, "2024-01-01", "2025-01-10")
    
    if df is None:
        print("❌ 没有找到数据")
        return
    
    print(f"📊 股票: {symbol}")
    print(f"数据行数: {len(df)}")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    
    # 找到2025-01-02的位置
    target_date = datetime(2025, 1, 2)
    df_list = df.to_dicts()
    
    target_idx = None
    for i, row in enumerate(df_list):
        if row['date'] == target_date:
            target_idx = i
            break
    
    if target_idx is None:
        print("❌ 没有找到2025-01-02")
        return
    
    print(f"\n{'='*80}")
    print(f"2025-01-02 的位置: 索引 {target_idx}")
    print(f"{'='*80}")
    
    # 计算LLV(27)和HHV(27)
    low_arr = df["low"].to_numpy()
    high_arr = df["high"].to_numpy()
    
    # 从target_idx向前数27天
    start_idx = max(0, target_idx - 26)
    
    print(f"\nLLV/HHV计算范围: 索引 {start_idx} 到 {target_idx}")
    print(f"对应日期: {df_list[start_idx]['date'].strftime('%Y-%m-%d')} 到 {df_list[target_idx]['date'].strftime('%Y-%m-%d')}")
    
    llv_27 = min(low_arr[start_idx:target_idx+1])
    hhv_27 = max(high_arr[start_idx:target_idx+1])
    
    print(f"\nLLV(LOW,27) = {llv_27:.4f}")
    print(f"HHV(HIGH,27) = {hhv_27:.4f}")
    
    close = df_list[target_idx]['close']
    var26 = 100 * (close - llv_27) / (hhv_27 - llv_27 + 1e-10)
    print(f"VAR26 = {var26:.4f}")
    
    # 显示这个范围内的所有高低价
    print(f"\n{'='*80}")
    print("27天范围内的数据:")
    print(f"{'='*80}")
    
    for i in range(start_idx, target_idx + 1):
        row = df_list[i]
        date_str = row['date'].strftime("%Y-%m-%d")
        print(f"{date_str}: high={row['high']:.2f} low={row['low']:.2f}")


if __name__ == "__main__":
    check_llv_hhv()
