#!/usr/bin/env python3
"""
检查raw数据的日期
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from datetime import date


def check_dates():
    print(f"{'='*80}")
    print(f"检查raw数据的日期")
    print(f"{'='*80}")

    symbol = "000683"

    # 加载warmup数据（到5月19日）
    raw_path = PathGuard.get_raw_path('daily')
    df_raw = pl.DataFrame()

    for year, month in [(2025, 4), (2025, 5), (2025, 6), (2025, 7), (2025, 8), (2025, 9),
                        (2025, 10), (2025, 11), (2025, 12),
                        (2026, 1), (2026, 2), (2026, 3), (2026, 4), (2026, 5)]:
        p_path = Path(raw_path) / f"year={year}" / f"month={month:02d}" / "data.parquet"
        if p_path.exists():
            df_part = pl.read_parquet(p_path)
            df_part = df_part.filter(pl.col("symbol") == symbol)
            df_part = df_part.filter(pl.col("date") <= date(2026, 5, 19))
            df_raw = pl.concat([df_raw, df_part], rechunk=True)

    df_raw = df_raw.sort("date")
    print(f"\n总数据: {len(df_raw)} 行")
    print(f"日期范围: {df_raw['date'].min()} ~ {df_raw['date'].max()}")

    # 最后20行
    print(f"\n最后20行的日期和收盘价:")
    df_tail = df_raw.tail(20)
    for row in df_tail.iter_rows(named=True):
        print(f"  {row['date']}: close={row['close']}")


if __name__ == "__main__":
    check_dates()
