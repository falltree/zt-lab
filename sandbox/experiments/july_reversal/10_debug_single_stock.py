"""直接对比单只股票 300464 在 V3 test 和 V3 prod verify 中的收益计算

V3 test 报告 avg_min=-7.20%, avg_last=-2.69%
V3 prod verify 报告 avg_min=-17.56%, avg_last=-14.76%
但选股相同! 找出测量差异
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"


def load_raw_period(start, end):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    return df


def main():
    print("=" * 70)
    print(" 单只股票 300464 (星徽股份) 收益测量对比")
    print("=" * 70)

    target_dt = date(2026, 7, 1)
    sym = "300464"

    # V3 test 用的 raw 范围
    raw_test = load_raw_period(date(2026, 6, 25), date(2026, 7, 17))
    # V3 prod verify 用的 raw 范围
    raw_prod = load_raw_period(date(2026, 7, 1), date(2026, 7, 17))

    print(f"\n  raw_test 行数: {len(raw_test)}")
    print(f"  raw_prod 行数: {len(raw_prod)}")

    # V3 test 测量
    pick_day_raw_test = raw_test.filter((pl.col("symbol") == sym) & (pl.col("date") == target_dt))
    print(f"\n  V3 test - pick_day_raw 行数: {len(pick_day_raw_test)}")
    if len(pick_day_raw_test) > 0:
        pick_close_test = pick_day_raw_test["close"][0]
        print(f"  V3 test - pick_close (7-1 close): {pick_close_test}")
        future_test = raw_test.filter((pl.col("symbol") == sym) & (pl.col("date") > target_dt))
        print(f"  V3 test - future 行数: {len(future_test)}")
        print(f"  V3 test - future 日期范围: {future_test['date'].min()} ~ {future_test['date'].max()}")
        if len(future_test) > 0:
            max_high_test = future_test["high"].max()
            min_low_test = future_test["low"].min()
            last_close_test = future_test.sort("date")["close"][-1]
            print(f"  V3 test - max_high: {max_high_test}, min_low: {min_low_test}, last_close: {last_close_test}")
            print(f"  V3 test - max_ret: {(max_high_test/pick_close_test-1)*100:+.2f}%")
            print(f"  V3 test - min_ret: {(min_low_test/pick_close_test-1)*100:+.2f}%")
            print(f"  V3 test - last_ret: {(last_close_test/pick_close_test-1)*100:+.2f}%")

    # V3 prod verify 测量
    print(f"\n  ---")
    sym_data_prod = raw_prod.filter((pl.col("symbol") == sym) & (pl.col("date") >= target_dt)).sort("date")
    print(f"  V3 prod - sym_data 行数: {len(sym_data_prod)}")
    if len(sym_data_prod) > 0:
        pick_close_prod = sym_data_prod["close"][0]
        print(f"  V3 prod - pick_close (7-1 close): {pick_close_prod}")
        print(f"  V3 prod - sym_data 日期范围: {sym_data_prod['date'].min()} ~ {sym_data_prod['date'].max()}")
        max_high_prod = sym_data_prod["high"].max()
        min_low_prod = sym_data_prod["low"].min()
        last_close_prod = sym_data_prod["close"][-1]
        print(f"  V3 prod - max_high: {max_high_prod}, min_low: {min_low_prod}, last_close: {last_close_prod}")
        print(f"  V3 prod - max_ret: {(max_high_prod/pick_close_prod-1)*100:+.2f}%")
        print(f"  V3 prod - min_ret: {(min_low_prod/pick_close_prod-1)*100:+.2f}%")
        print(f"  V3 prod - last_ret: {(last_close_prod/pick_close_prod-1)*100:+.2f}%")

    # 显示该股票所有日线数据
    print(f"\n  --- 300464 所有日线数据 (7-1 ~ 7-17) ---")
    all_data = raw_test.filter((pl.col("symbol") == sym) & (pl.col("date") >= target_dt)).sort("date")
    print(f"  {'date':<12} {'open':>8} {'high':>8} {'low':>8} {'close':>8} {'volume':>12}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*12}")
    for row in all_data.iter_rows(named=True):
        print(f"  {str(row['date']):<12} {row['open']:>8.2f} {row['high']:>8.2f} {row['low']:>8.2f} {row['close']:>8.2f} {row['volume']:>12}")


if __name__ == "__main__":
    main()
