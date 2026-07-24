"""V2 物种选股实际表现诊断"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

from sandbox.experiments.july_reversal_species import predict_july_reversal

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

# 测试7月初3天 + 7月17日
analysis_dates = ['20260701', '20260702', '20260703']
all_results = []
for date_key in analysis_dates:
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    picks = predict_july_reversal(date_key, n=20)
    if picks is None or picks.is_empty():
        print(f"\n  [{target_dt}] 无候选")
        continue
    print(f"\n  [{target_dt}] 选出 {len(picks)} 只:")

    rows = []
    for pick in picks.iter_rows(named=True):
        sym = pick["symbol"]
        rank = pick["rank"]
        score = pick["score"]
        n_el = pick["n_el_total"]

        pick_day_raw = raw.filter((pl.col("symbol") == sym) & (pl.col("date") == target_dt))
        if pick_day_raw.is_empty():
            continue
        pick_close = pick_day_raw["close"][0]

        future = raw.filter((pl.col("symbol") == sym) & (pl.col("date") > target_dt))
        if future.is_empty():
            continue

        max_high_future = future["high"].max()
        min_low_future = future["low"].min()
        last_close = future.sort("date")["close"][-1]

        max_ret = (max_high_future / pick_close - 1) * 100
        min_ret = (min_low_future / pick_close - 1) * 100
        last_ret = (last_close / pick_close - 1) * 100

        rows.append({
            "pick_date": target_dt,
            "symbol": sym,
            "name": pick["name"],
            "rank": rank,
            "score": score,
            "n_el": n_el,
            "pick_close": pick_close,
            "max_ret_pct": max_ret,
            "min_ret_pct": min_ret,
            "last_ret_pct": last_ret,
        })

    if not rows:
        continue
    pick_df = pl.DataFrame(rows)
    all_results.append(pick_df)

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

    # 显示最好5只
    print(f"\n    最好5只 (按max_ret_pct降序):")
    best = pick_df.sort("max_ret_pct", descending=True).head(5)
    for r in best.iter_rows(named=True):
        print(f"      #{r['rank']:2d} {r['symbol']} {r['name']:8s}  score={r['score']:.2f} n_el={r['n_el']}  "
              f"max={r['max_ret_pct']:+6.2f}%  min={r['min_ret_pct']:+6.2f}%  last={r['last_ret_pct']:+6.2f}%")

    # 显示最差5只
    print(f"\n    最差5只 (按min_ret_pct升序):")
    worst = pick_df.sort("min_ret_pct").head(5)
    for r in worst.iter_rows(named=True):
        print(f"      #{r['rank']:2d} {r['symbol']} {r['name']:8s}  score={r['score']:.2f} n_el={r['n_el']}  "
              f"max={r['max_ret_pct']:+6.2f}%  min={r['min_ret_pct']:+6.2f}%  last={r['last_ret_pct']:+6.2f}%")

if all_results:
    combined = pl.concat(all_results)
    print("\n" + "=" * 70)
    print(f" [V2 合计] 7月初3天选出股票综合表现 ({len(combined)} 只次)")
    print("=" * 70)
    print(f"  平均最大涨幅: {combined['max_ret_pct'].mean():.2f}%")
    print(f"  平均最大跌幅: {combined['min_ret_pct'].mean():.2f}%")
    print(f"  平均最新涨跌: {combined['last_ret_pct'].mean():.2f}%")
    n_total = len(combined)
    print(f"  最大涨幅>15%: {combined.filter(pl.col('max_ret_pct') > 15).height}/{n_total} ({combined.filter(pl.col('max_ret_pct') > 15).height/n_total*100:.1f}%)")
    print(f"  最大跌幅<-15%: {combined.filter(pl.col('min_ret_pct') < -15).height}/{n_total} ({combined.filter(pl.col('min_ret_pct') < -15).height/n_total*100:.1f}%)")
    print(f"  最大跌幅<-30%: {combined.filter(pl.col('min_ret_pct') < -30).height}/{n_total} ({combined.filter(pl.col('min_ret_pct') < -30).height/n_total*100:.1f}%)")
    print(f"  最新涨跌<-30%: {combined.filter(pl.col('last_ret_pct') < -30).height}/{n_total} ({combined.filter(pl.col('last_ret_pct') < -30).height/n_total*100:.1f}%)")
    print(f"  最新涨跌>0:    {combined.filter(pl.col('last_ret_pct') > 0).height}/{n_total} ({combined.filter(pl.col('last_ret_pct') > 0).height/n_total*100:.1f}%)")

    print("\n  对比 V1:")
    print(f"    V1 平均最大涨幅: 5.66%  (V2: {combined['max_ret_pct'].mean():.2f}%)")
    print(f"    V1 平均最大跌幅: -24.58%  (V2: {combined['min_ret_pct'].mean():.2f}%)")
    print(f"    V1 平均最新涨跌: -20.86%  (V2: {combined['last_ret_pct'].mean():.2f}%)")
    print(f"    V1 大跌率(<-15%): 70%  (V2: {combined.filter(pl.col('min_ret_pct') < -15).height/n_total*100:.1f}%)")
    print(f"    V1 大涨率(>15%): 6.7%  (V2: {combined.filter(pl.col('max_ret_pct') > 15).height/n_total*100:.1f}%)")
