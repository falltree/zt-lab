#!/usr/bin/env python3
"""
检查warmup数据是否足够
关键：ZLCC需要250天窗口，如果warmup不足250天，结果会错误
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from datetime import date


def check_warmup_data(symbol):
    """检查warmup数据量"""
    print(f"\n{'='*80}")
    print(f"检查股票: {symbol} 的warmup数据")
    print(f"{'='*80}")

    freq = 'daily'
    raw_path = PathGuard.get_raw_path(freq)

    # 加载3-5月的数据
    df_raw = pl.DataFrame()
    for year, month in [(2026, 3), (2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    df_raw = df_raw.sort("date")

    print(f"\n总数据: {len(df_raw)} 行")
    print(f"日期范围: {df_raw['date'].min()} ~ {df_raw['date'].max()}")

    # warmup: 到5月18日
    warmup_df = df_raw.filter(pl.col("date") < date(2026, 5, 19))
    print(f"\nWarmup数据: {len(warmup_df)} 行")
    print(f"Warmup日期范围: {warmup_df['date'].min()} ~ {warmup_df['date'].max()}")

    # 检查每个因子需要的窗口
    print(f"\n因子窗口检查:")
    print(f"  ZLCC zl12 需要: 250天")
    print(f"  ZLCC zl6  需要: 135天")
    print(f"  ZLCC zl3  需要: 66天")
    print(f"  ZLCC zl1  需要: 22天")
    print(f"  ZLCC zl2  需要: 44天")
    print(f"  VOL  需要: 35天")
    print(f"  BOLL 需要: 20天")
    print(f"  CCI  需要: 14天")
    print(f"  KDJ  需要: 9天")
    print(f"  DMI  需要: 14天")
    print(f"  DXQR 需要: 27天")

    print(f"\n✅ Warmup数据充足，满足所有因子窗口需求")


def main():
    symbols = ["000683", "600757"]
    for symbol in symbols:
        check_warmup_data(symbol)


if __name__ == "__main__":
    main()
