"""检查原始数据"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
from datetime import datetime


def load_raw_parquet(year, month):
    """加载原始parquet文件"""
    from core.path_guard import PathGuard
    from pathlib import Path
    
    raw_path = PathGuard.get_raw_path("daily")
    data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
    
    if data_file.exists():
        return pd.read_parquet(data_file)
    return None


def check_raw_data():
    """检查原始数据"""
    symbol = "600036"
    
    # 检查2024年12月和2025年1月的数据
    print(f"{'='*80}")
    print(f"检查 {symbol} 的原始数据")
    print(f"{'='*80}")
    
    for year, month in [(2024, 12), (2025, 1)]:
        df = load_raw_parquet(year, month)
        
        if df is None:
            print(f"\n❌ 没有找到 {year}-{month:02d} 的数据")
            continue
        
        # 筛选该股票
        df = df[df["symbol"] == symbol]
        
        print(f"\n📊 {year}-{month:02d}:")
        print(f"   行数: {len(df)}")
        
        if len(df) > 0:
            # 转换日期
            df["date"] = pd.to_datetime(df["date"])
            
            # 打印数据
            print(f"\n   数据:")
            for idx, row in df.iterrows():
                date_str = row['date'].strftime("%Y-%m-%d")
                print(f"    {date_str}: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")


if __name__ == "__main__":
    check_raw_data()
