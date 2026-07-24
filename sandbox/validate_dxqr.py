"""验证DXQR因子 - 上海和深圳股票"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
from core.path_guard import PathGuard
from engines.factors.validated.dxqr.factor import compute_dxqr

def load_single_stock(symbol):
    """加载单股票数据"""
    raw_path = PathGuard.get_raw_path("daily")
    
    all_dfs = []
    for year in range(2021, 2027):
        for month in range(1, 13):
            data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                df = df.filter(pl.col("symbol") == symbol)
                if len(df) > 0:
                    all_dfs.append(df)
    
    if not all_dfs:
        return None
    
    df = pl.concat(all_dfs, rechunk=True)
    df = df.sort("date")
    df = df.unique(subset=["date"], keep="last")
    
    return df

def find_trading_date(df, year, month):
    """查找某年某月的第一个交易日"""
    dates = df.filter(
        (pl.col("date").dt.year() == year) & 
        (pl.col("date").dt.month() == month)
    ).select("date").sort("date")
    
    if len(dates) > 0:
        return dates["date"][0]
    return None

print("=" * 80)
print("DXQR因子分组验证")
print("=" * 80)

# 上海股票：600036（招商银行）
# 深圳股票：000001（平安银行）
stocks = [
    ("600036", "上海"),
    ("000001", "深圳"),
]

dates_to_check = [
    (2024, 6, "2024年6月"),
    (2025, 1, "2025年1月"),
    (2026, 4, "2026年4月"),
]

for symbol, market in stocks:
    print(f"\n{'=' * 80}")
    print(f"股票: {symbol} ({market})")
    print(f"{'=' * 80}")
    
    df = load_single_stock(symbol)
    
    if df is None or len(df) == 0:
        print(f"❌ 没有找到股票 {symbol} 的数据")
        continue
    
    print(f"数据范围: {df['date'].min()} 到 {df['date'].max()}")
    print(f"数据行数: {len(df)}")
    
    # 计算DXQR
    df = compute_dxqr(df)
    
    for year, month, desc in dates_to_check:
        target_date = find_trading_date(df, year, month)
        
        if target_date is None:
            print(f"\n{desc}: ❌ 没有数据")
            continue
        
        row = df.filter(pl.col("date") == target_date).to_dicts()
        
        if len(row) == 0:
            print(f"\n{desc}: ❌ 没有找到交易日 {target_date}")
            continue
        
        row = row[0]
        
        print(f"\n{desc} 第一个交易日: {target_date}")
        print(f"  基础数据: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
        print(f"  DXQR因子:")
        print(f"    qd  = {row['qd']:.4f}")
        print(f"    sd  = {row['sd']:.4f}")
        print(f"    zd  = {row['zd']:.4f}")
        print(f"    jqd = {row['jqd']:.4f}")
        print(f"    jsd = {row['jsd']:.4f}")
        print(f"    jzd = {row['jzd']:.4f}")

print(f"\n{'=' * 80}")
print("✅ DXQR因子验证完成")
print(f"{'=' * 80}")
