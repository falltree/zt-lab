
"""
专门显示46个因子
"""
import sys
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl

# 46个因子的完整列表
FACTOR_NAMES = [
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "mb", "ub", "lb", "bb", "band_width",
    "ma5", "ma10", "ma20", "ma30", "ma60", "ma135",
    "vol", "mavol5", "mavol35",
    "dif", "dea", "macd",
    "mtm", "mtmma",
    "cci",
    "pdi", "mdi", "adx",
    "br", "ar",
    "cr",
    "vr",
    "psy",
    "adtm",
    "k", "d", "j",
    "rsi1", "rsi2", "rsi3"
]


def load_factor_cache():
    """加载日线因子缓存"""
    factor_path = PathGuard.get_factor_path("daily")
    df = pl.scan_parquet(factor_path / "**/*.parquet").collect()
    return df


def main():
    print("=" * 80)
    print("从日线因子缓存提取全部46个因子")
    print("=" * 80)
    
    df = load_factor_cache()
    
    # 找到2025-01-02和2026-01-05
    if "date" not in df.columns and "datetime" in df.columns:
        df = df.with_columns(pl.col("datetime").dt.date().alias("date"))
    
    sh_stock = "600000"
    sz_stock = "000001"
    
    dates = [(date(2025, 1, 2), "2025年1月第一个交易日"), 
             (date(2026, 1, 5), "2026年1月第一个交易日")]
    
    for stock, stock_name in [(sh_stock, "上海股票 (600000)"), (sz_stock, "深圳股票 (000001)")]:
        for target_date, date_desc in dates:
            print(f"\n{'=' * 80}")
            print(f"{stock_name} - {date_desc}")
            print('=' * 80)
            
            # 筛选数据
            df_row = df.filter(
                (pl.col("symbol") == stock) &
                (pl.col("date") == target_date)
            )
            
            if len(df_row) == 0:
                print("无数据")
                continue
            
            row = df_row.head(1).to_dict(as_series=False)
            
            print(f"\n{'=' * 80}")
            print("全部46个因子:")
            print('=' * 80)
            
            for i, factor in enumerate(FACTOR_NAMES, 1):
                if factor in row:
                    value = row[factor][0]
                    print(f"{i:2d}. {factor:12s} = {value}")
                else:
                    print(f"{i:2d}. {factor:12s} = [缺失]")


if __name__ == "__main__":
    main()

