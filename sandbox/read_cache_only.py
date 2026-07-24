"""
只读取缓存，不计算，不编译！
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.path_guard import PathGuard
import polars as pl


def main():
    print("=" * 100)
    print("直接读取因子缓存！不计算，不编译！")
    print("=" * 100)
    
    print(f"\n读取日线因子缓存...")
    factor_path = PathGuard.get_factor_path("daily")
    df = (
        pl.scan_parquet(factor_path / "**/*.parquet")
        .filter(pl.col("symbol") == "600000")
        .collect()
    )
    df = df.sort("date")
    print(f"读取了 {len(df)} 条数据！")
    
    target_row = df.tail(1).to_dicts()[0]
    print(f"\n找到最新日期：{target_row['date']}")
    
    print(f"\nClose：{target_row['close']:.4f}")
    
    print(f"\n完整46个因子：")
    all_46 = [
        'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
        'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
        'mb', 'ub', 'lb', 'bb', 'band_width',
        'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
        'vol', 'mavol5', 'mavol35',
        'dif', 'dea', 'macd',
        'mtm', 'mtmma',
        'cci',
        'pdi', 'mdi', 'adx',
        'br', 'ar', 'cr', 'vr', 'psy', 'adtm',
        'k', 'd', 'j',
        'rsi1', 'rsi2', 'rsi3',
        'boll_up', 'boll_mid', 'boll_down',
    ]
    for f in all_46:
        if f in target_row:
            v = target_row[f]
            if v is not None and not (isinstance(v, float) and v != v):
                print(f"{f:12s} : {v:20.4f}")
            else:
                print(f"{f:12s} : {'—':20s}")
    
    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
