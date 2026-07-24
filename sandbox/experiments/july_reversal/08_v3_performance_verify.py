"""验证 V3 物种在 2026-07-01~07-03 选股的实际表现

对比:
  - V1 (旧): 60只选股, 70% 大跌, 6.7% 大涨
  - V3 (新): 预期 60只选股, 大跌率 ~20%, last_up ~47%

输出:
  - V3 选股在 7-17 的实际收益分布
  - 与 V1 对比
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
TOP20_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_top20.parquet"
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
    df = pl.read_parquet(files, columns=["symbol", "date", "open", "high", "low", "close"])
    df = df.filter((pl.col("date") >= start) & (pl.col("date") <= end))
    return df


def main():
    print("=" * 70)
    print(" V3 物种 7月初选股表现验证 (2026-07-01 ~ 07-03)")
    print("=" * 70)

    # 读取 V3 top20
    top20 = pl.read_parquet(str(TOP20_PATH))
    target_dates = [date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3)]
    picks = top20.filter(pl.col("date").is_in(target_dates))
    print(f"\n  V3 选股数 (7-1, 7-2, 7-3): {len(picks)} 只")
    print(f"    按日: {picks.group_by('date').len().sort('date').to_dict(as_series=False)}")

    # 加载 7月日线数据 (7-1 ~ 7-17)
    raw = load_raw_period(date(2026, 7, 1), date(2026, 7, 17))
    print(f"  日线数据: {len(raw):,} 行")

    # 对每个选股, 计算从选股日到 7-17 的:
    #   - max_high: 期间最高价
    #   - min_low: 期间最低价
    #   - last_close: 7-17 收盘价
    #   - 选股日 close (基准)
    picks_with_ret = []
    for row in picks.iter_rows(named=True):
        sym = row["symbol"]
        pick_date = row["date"]
        sym_data = raw.filter(
            (pl.col("symbol") == sym) & (pl.col("date") >= pick_date)
        ).sort("date")
        if len(sym_data) == 0:
            continue
        pick_close = sym_data["close"][0]
        max_high = sym_data["high"].max()
        min_low = sym_data["low"].min()
        last_close = sym_data["close"][-1]
        n_days = len(sym_data)
        picks_with_ret.append({
            "pick_date": pick_date,
            "symbol": sym,
            "name": row["name"],
            "score": row["score"],
            "rank": row["rank"],
            "pick_close": pick_close,
            "max_high": max_high,
            "min_low": min_low,
            "last_close": last_close,
            "max_return": max_high / pick_close - 1.0,
            "min_return": min_low / pick_close - 1.0,
            "last_return": last_close / pick_close - 1.0,
            "n_days": n_days,
        })

    if not picks_with_ret:
        print("  ✗ 无选股数据")
        return

    df = pl.DataFrame(picks_with_ret)
    print(f"\n  有效选股: {len(df)} 只")

    # 统计
    n = len(df)
    avg_max = df["max_return"].mean()
    avg_min = df["min_return"].mean()
    avg_last = df["last_return"].mean()

    big_up = df.filter(pl.col("last_return") > 0.15).height
    last_up = df.filter(pl.col("last_return") > 0).height
    big_down = df.filter(pl.col("last_return") < -0.15).height
    ext_down = df.filter(pl.col("last_return") < -0.30).height
    min_big_down = df.filter(pl.col("min_return") < -0.15).height

    print(f"\n  {'='*50}")
    print(f"  V3 表现统计 (n={n})")
    print(f"  {'='*50}")
    print(f"    avg_max_high_return:  {avg_max:>+8.2%}  (期间最大涨幅)")
    print(f"    avg_min_low_return:   {avg_min:>+8.2%}  (期间最大跌幅)")
    print(f"    avg_last_return:      {avg_last:>+8.2%}  (7-17收盘相对选股日)")
    print(f"  {'─'*50}")
    print(f"    last_up (>0%):        {last_up:>3}/{n} = {last_up/n*100:>5.1f}%")
    print(f"    big_up (>+15%):       {big_up:>3}/{n} = {big_up/n*100:>5.1f}%")
    print(f"    big_down (<-15%):     {big_down:>3}/{n} = {big_down/n*100:>5.1f}%")
    print(f"    ext_down (<-30%):     {ext_down:>3}/{n} = {ext_down/n*100:>5.1f}%")
    print(f"    min_big_down (min<-15%): {min_big_down:>3}/{n} = {min_big_down/n*100:>5.1f}%")

    print(f"\n  {'='*50}")
    print(f"  与 V1 对比")
    print(f"  {'='*50}")
    print(f"    {'指标':<25} {'V1':>10} {'V3':>10}")
    print(f"    {'─'*45}")
    print(f"    {'avg_min_low':<25} {'-24.58%':>10} {avg_min:>+9.2%}")
    print(f"    {'avg_last':<25} {'-20.86%':>10} {avg_last:>+9.2%}")
    print(f"    {'big_down(<-15%)':<25} {'70.0%':>10} {big_down/n*100:>9.1f}%")
    print(f"    {'ext_down(<-30%)':<25} {'38.0%':>10} {ext_down/n*100:>9.1f}%")
    print(f"    {'last_up(>0%)':<25} {'~5%':>10} {last_up/n*100:>9.1f}%")
    print(f"    {'big_up(>+15%)':<25} {'6.7%':>10} {big_up/n*100:>9.1f}%")

    # 显示所有选股明细
    print(f"\n  {'='*50}")
    print(f"  选股明细 (按 last_return 升序)")
    print(f"  {'='*50}")
    print(f"  {'pick_date':<12} {'symbol':<10} {'name':<10} {'score':>7} {'last_ret':>10} {'min_ret':>10} {'max_ret':>10}")
    print(f"  {'─'*12} {'─'*10} {'─'*10} {'─'*7} {'─'*10} {'─'*10} {'─'*10}")
    df_sorted = df.sort("last_return")
    for row in df_sorted.iter_rows(named=True):
        print(f"  {str(row['pick_date']):<12} {row['symbol']:<10} {row['name']:<10} "
              f"{row['score']:>7.2f} {row['last_return']:>+9.2%} {row['min_return']:>+9.2%} {row['max_return']:>+9.2%}")


if __name__ == "__main__":
    main()
