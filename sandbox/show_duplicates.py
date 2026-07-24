"""展示数据重复的具体情况"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import pandas as pd
from core.path_guard import PathGuard
from pathlib import Path


def load_raw_parquet(year, month):
    """加载原始parquet文件"""
    raw_path = PathGuard.get_raw_path("daily")
    data_file = raw_path / f"year={year}" / f"month={month:02d}" / "data.parquet"
    
    if data_file.exists():
        return pd.read_parquet(data_file)
    return None


def show_duplicates():
    """展示数据重复"""
    print("=" * 80)
    print("原始数据重复情况展示")
    print("=" * 80)
    
    # 检查2025年1月的数据
    df = load_raw_parquet(2025, 1)
    
    if df is None:
        print("没有找到数据")
        return
    
    # 筛选600036
    df = df[df["symbol"] == "600036"]
    
    print(f"\n📊 2025年1月 600036 的数据:")
    print(f"总行数: {len(df)}")
    
    # 检查重复
    duplicate_dates = df[df.duplicated(subset=['date'], keep=False)]
    
    print(f"\n重复的日期数量: {len(duplicate_dates)}")
    
    if len(duplicate_dates) > 0:
        print(f"\n重复的日期:")
        for date_val in duplicate_dates['date'].unique()[:5]:  # 只显示前5个
            print(f"\n日期: {date_val}")
            dup_rows = df[df['date'] == date_val]
            for i, (idx, row) in enumerate(dup_rows.iterrows()):
                print(f"  第{i+1}行: open={row['open']:.2f} high={row['high']:.2f} low={row['low']:.2f} close={row['close']:.2f}")
    
    # 再检查2024年12月
    print(f"\n{'='*80}")
    print(f"📊 2024年12月 600036 的数据:")
    print(f"{'='*80}")
    
    df_dec = load_raw_parquet(2024, 12)
    
    if df_dec is not None:
        df_dec = df_dec[df_dec["symbol"] == "600036"]
        print(f"总行数: {len(df_dec)}")
        
        # 检查是否有重复
        dec_dup = df_dec[df_dec.duplicated(subset=['date'], keep=False)]
        print(f"重复行数: {len(dec_dup)}")


if __name__ == "__main__":
    show_duplicates()
