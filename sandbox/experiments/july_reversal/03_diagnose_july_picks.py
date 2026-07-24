"""分析7月逆势物种在7月初选出股票的实际表现

诊断问题:
1. 7月1日、2日选出的top20股票, 到7月17日实际涨跌幅如何?
2. 多少股票大幅下跌 (<-15%)? 多少大幅上涨 (>15%)?
3. 这些股票在选出时的因子状态是什么? 是否是"假突破"信号?
4. 对比上涨股 vs 下跌股的因子状态, 找出真正的区分性信号
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

# 加载物种 replay 结果
species_df = pl.read_parquet(str(OUTPUT_DIR.parent / "july_reversal_top20.parquet"))
print(f"物种 replay 总行数: {len(species_df):,}")
print(f"日期范围: {species_df['date'].min()} ~ {species_df['date'].max()}")

# 7月初选出股票的实际表现
print("\n" + "=" * 70)
print(" 7月初(7-01, 7-02, 7-03) 选出股票的实际表现")
print("=" * 70)

# 加载7月日线数据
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

raw = load_raw_period(date(2026, 6, 25), date(2026, 7, 17))
print(f"  加载日线: {len(raw):,} 行")

# 对每个选出日期, 计算选出股票从选出日收盘到7月17日的涨跌幅
analysis_dates = [date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3)]

all_results = []
for pick_date in analysis_dates:
    picks = species_df.filter(pl.col("date") == pick_date).sort("rank")
    if picks.is_empty():
        continue
    print(f"\n  [{pick_date}] 选出 {len(picks)} 只:")

    # 对每只股票计算后续表现
    rows = []
    for pick in picks.iter_rows(named=True):
        sym = pick["symbol"]
        rank = pick["rank"]
        score = pick["score"]

        # 选出日收盘价
        pick_day_raw = raw.filter((pl.col("symbol") == sym) & (pl.col("date") == pick_date))
        if pick_day_raw.is_empty():
            continue
        pick_close = pick_day_raw["close"][0]

        # 后续最高/最低/最新收盘
        future = raw.filter((pl.col("symbol") == sym) & (pl.col("date") > pick_date))
        if future.is_empty():
            continue

        max_high_future = future["high"].max()
        min_low_future = future["low"].min()
        last_close = future.sort("date")["close"][-1]
        last_date = future.sort("date")["date"][-1]

        max_ret = (max_high_future / pick_close - 1) * 100
        min_ret = (min_low_future / pick_close - 1) * 100
        last_ret = (last_close / pick_close - 1) * 100

        rows.append({
            "pick_date": pick_date,
            "symbol": sym,
            "name": pick["name"],
            "rank": rank,
            "score": score,
            "pick_close": pick_close,
            "max_ret_pct": max_ret,
            "min_ret_pct": min_ret,
            "last_ret_pct": last_ret,
            "last_date": last_date,
        })

    if not rows:
        continue
    pick_df = pl.DataFrame(rows)
    all_results.append(pick_df)

    # 统计
    n = len(pick_df)
    n_big_up = pick_df.filter(pl.col("max_ret_pct") > 15).height
    n_big_down = pick_df.filter(pl.col("min_ret_pct") < -15).height
    n_last_down = pick_df.filter(pl.col("last_ret_pct") < -15).height
    n_last_up = pick_df.filter(pl.col("last_ret_pct") > 0).height

    print(f"    平均最大涨幅: {pick_df['max_ret_pct'].mean():.2f}%")
    print(f"    平均最大跌幅: {pick_df['min_ret_pct'].mean():.2f}%")
    print(f"    平均最新涨跌: {pick_df['last_ret_pct'].mean():.2f}%")
    print(f"    最大涨幅>15%: {n_big_up}/{n} ({n_big_up/n*100:.0f}%)")
    print(f"    最大跌幅<-15%: {n_big_down}/{n} ({n_big_down/n*100:.0f}%)")
    print(f"    最新涨跌<-15%: {n_last_down}/{n} ({n_last_down/n*100:.0f}%)")
    print(f"    最新涨跌>0:    {n_last_up}/{n} ({n_last_up/n*100:.0f}%)")

    # 显示最差5只
    print(f"\n    最差5只 (按min_ret_pct升序):")
    worst = pick_df.sort("min_ret_pct").head(5)
    for r in worst.iter_rows(named=True):
        print(f"      #{r['rank']:2d} {r['symbol']} {r['name']:8s}  score={r['score']:.3f}  "
              f"max={r['max_ret_pct']:+6.2f}%  min={r['min_ret_pct']:+6.2f}%  last={r['last_ret_pct']:+6.2f}%")

    # 显示最好5只
    print(f"\n    最好5只 (按max_ret_pct降序):")
    best = pick_df.sort("max_ret_pct", descending=True).head(5)
    for r in best.iter_rows(named=True):
        print(f"      #{r['rank']:2d} {r['symbol']} {r['name']:8s}  score={r['score']:.3f}  "
              f"max={r['max_ret_pct']:+6.2f}%  min={r['min_ret_pct']:+6.2f}%  last={r['last_ret_pct']:+6.2f}%")

# 合并所有结果
if all_results:
    combined = pl.concat(all_results)
    print("\n" + "=" * 70)
    print(f" [合计] 7月初3天选出股票综合表现 ({len(combined)} 只次)")
    print("=" * 70)
    print(f"  平均最大涨幅: {combined['max_ret_pct'].mean():.2f}%")
    print(f"  平均最大跌幅: {combined['min_ret_pct'].mean():.2f}%")
    print(f"  平均最新涨跌: {combined['last_ret_pct'].mean():.2f}%")
    n_total = len(combined)
    print(f"  最大涨幅>15%: {combined.filter(pl.col('max_ret_pct') > 15).height}/{n_total}")
    print(f"  最大跌幅<-15%: {combined.filter(pl.col('min_ret_pct') < -15).height}/{n_total}")
    print(f"  最大跌幅<-30%: {combined.filter(pl.col('min_ret_pct') < -30).height}/{n_total}")
    print(f"  最新涨跌<-30%: {combined.filter(pl.col('last_ret_pct') < -30).height}/{n_total}")

    combined.write_parquet(str(OUTPUT_DIR / "july_pick_performance.parquet"))
    print(f"\n  保存: {OUTPUT_DIR / 'july_pick_performance.parquet'}")
