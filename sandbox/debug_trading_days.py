#!/usr/bin/env python3
"""
检查交易日历和自然日的差异
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import polars as pl
from core.path_guard import PathGuard
from datetime import date, timedelta


def get_all_trading_days(freq: str = "daily"):
    """从raw数据中获取所有交易日历"""
    raw_path = PathGuard.get_raw_path(freq)
    time_col = "date"
    all_dates = set()

    for year_dir in sorted(Path(raw_path).glob("year=*")):
        for month_dir in sorted(year_dir.glob("month=*")):
            p_path = month_dir / "data.parquet"
            if p_path.exists():
                try:
                    df = pl.read_parquet(p_path, columns=[time_col])
                    dates = df[time_col].unique().to_list()
                    all_dates.update(dates)
                except Exception:
                    continue

    return sorted(list(all_dates))


def main():
    print(f"{'='*80}")
    print(f"交易日历检查")
    print(f"{'='*80}")

    trading_days = get_all_trading_days()
    print(f"\n总交易日: {len(trading_days)} 天")
    print(f"日期范围: {trading_days[0]} ~ {trading_days[-1]}")

    # 检查5月附近的交易日
    may_days = [d for d in trading_days if d.month == 5 and d.year == 2026]
    print(f"\n2026年5月交易日: {len(may_days)} 天")
    print(f"日期: {[str(d) for d in may_days]}")

    # 计算5月22日往前260个交易日是哪个日期
    if date(2026, 5, 22) in trading_days:
        idx = trading_days.index(date(2026, 5, 22))
        start_idx = max(0, idx - 260 + 1)
        warmup_start = trading_days[start_idx]
        print(f"\n从5月22日往前260个交易日: {warmup_start}")
        print(f"Warmup自然日范围: {warmup_start} ~ 2026-05-22")

        # 计算这个范围内的自然日天数
        natural_days = (date(2026, 5, 22) - warmup_start).days + 1
        print(f"自然日天数: {natural_days} 天")

        # 计算交易天数
        warmup_trading = [d for d in trading_days if warmup_start <= d <= date(2026, 5, 22)]
        print(f"实际warmup交易日: {len(warmup_trading)} 天")


if __name__ == "__main__":
    main()
