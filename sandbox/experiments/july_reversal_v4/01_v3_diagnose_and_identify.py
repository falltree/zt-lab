"""V3 物种 7月6-17日每日选股表现诊断 + 真正逆势上涨股识别

用户反馈:
  7月1-2日选股有改善, 但7月6日开始的top20仍大量下跌
  需要重新探索真正逆势上涨股票的共同特征

任务:
  1. 诊断 V3 在 7-6~7-17 每日选股的实际表现 (前向5日收益)
  2. 识别 7-6~7-17 期间真正逆势上涨股票 (7-17收盘 > 7-6收盘)
  3. 识别同期大幅下跌股票 (7-17收盘 < 7-6收盘 - 10%)
  4. 输出上涨/下跌股票池, 供后续因子分析
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
TOP20_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_top20.parquet"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
    print("=" * 80)
    print(" 任务1: V3 在 7-6~7-17 每日选股表现诊断")
    print("=" * 80)

    # 加载 V3 top20
    top20 = pl.read_parquet(str(TOP20_PATH))

    # 7-6 ~ 7-17 的所有交易日
    target_dates = sorted(top20.filter(
        (pl.col("date") >= date(2026, 7, 6)) & (pl.col("date") <= date(2026, 7, 17))
    )["date"].unique().to_list())
    print(f"\n  目标日期 ({len(target_dates)} 天): {[str(d) for d in target_dates]}")

    # 加载7-6 ~ 7-17日线数据, 以及7-17之后5个交易日的数据用于前向收益计算
    raw = load_raw_period(date(2026, 7, 1), date(2026, 7, 17))
    print(f"  日线数据: {len(raw):,} 行")

    # 对每日选股, 计算从选股日到 7-17 的收益
    print(f"\n  {'pick_date':<12} {'n_picks':>8} {'avg_last':>10} {'last_up%':>10} {'big_down%':>10} {'ext_down%':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    all_picks_with_ret = []
    for pick_date in target_dates:
        picks = top20.filter(pl.col("date") == pick_date)
        if len(picks) == 0:
            continue

        rows = []
        for pick in picks.iter_rows(named=True):
            sym = pick["symbol"]
            sym_data = raw.filter(
                (pl.col("symbol") == sym) & (pl.col("date") >= pick_date)
            ).sort("date")
            if len(sym_data) == 0:
                continue
            pick_close = sym_data["close"][0]
            last_close = sym_data["close"][-1]
            max_high = sym_data["high"].max()
            min_low = sym_data["low"].min()
            last_ret = last_close / pick_close - 1.0
            rows.append({
                "pick_date": pick_date,
                "symbol": sym,
                "name": pick["name"],
                "score": pick["score"],
                "pick_close": pick_close,
                "last_close": last_close,
                "last_ret": last_ret,
                "max_ret": max_high / pick_close - 1.0,
                "min_ret": min_low / pick_close - 1.0,
            })
            all_picks_with_ret.append(rows[-1])

        if not rows:
            continue
        df = pl.DataFrame(rows)
        n = len(df)
        avg_last = df["last_ret"].mean()
        last_up = df.filter(pl.col("last_ret") > 0).height / n * 100
        big_down = df.filter(pl.col("last_ret") < -0.15).height / n * 100
        ext_down = df.filter(pl.col("last_ret") < -0.30).height / n * 100
        print(f"  {str(pick_date):<12} {n:>8} {avg_last:>+9.2%} {last_up:>9.1f}% {big_down:>9.1f}% {ext_down:>9.1f}%")

    # 汇总7-6~7-17表现
    print(f"\n  {'='*70}")
    if all_picks_with_ret:
        all_df = pl.DataFrame(all_picks_with_ret)
        n_total = len(all_df)
        print(f"  7-6~7-17 选股汇总 (n={n_total}):")
        print(f"    avg_last:       {all_df['last_ret'].mean():>+8.2%}")
        print(f"    avg_min:        {all_df['min_ret'].mean():>+8.2%}")
        print(f"    avg_max:        {all_df['max_ret'].mean():>+8.2%}")
        print(f"    last_up(>0%):   {all_df.filter(pl.col('last_ret')>0).height}/{n_total} = {all_df.filter(pl.col('last_ret')>0).height/n_total*100:.1f}%")
        print(f"    big_up(>+15%):  {all_df.filter(pl.col('last_ret')>0.15).height}/{n_total} = {all_df.filter(pl.col('last_ret')>0.15).height/n_total*100:.1f}%")
        print(f"    big_down(<-15%):{all_df.filter(pl.col('last_ret')<-0.15).height}/{n_total} = {all_df.filter(pl.col('last_ret')<-0.15).height/n_total*100:.1f}%")
        print(f"    ext_down(<-30%):{all_df.filter(pl.col('last_ret')<-0.30).height}/{n_total} = {all_df.filter(pl.col('last_ret')<-0.30).height/n_total*100:.1f}%")

    print(f"\n{'='*80}")
    print(f" 任务2: 识别 7-6~7-17 真正逆势上涨股票 vs 大幅下跌股票")
    print(f"{'='*80}")

    # 7-6 收盘价 vs 7-17 收盘价
    base_date = date(2026, 7, 6)
    end_date = date(2026, 7, 17)

    base_close = raw.filter(pl.col("date") == base_date).select(["symbol", "close"]).rename({"close": "close_0706"})
    end_close = raw.filter(pl.col("date") == end_date).select(["symbol", "close"]).rename({"close": "close_0717"})
    base_high = raw.filter((pl.col("date") >= base_date) & (pl.col("date") <= end_date)).group_by("symbol").agg(
        pl.col("high").max().alias("max_high_period")
    )
    base_low = raw.filter((pl.col("date") >= base_date) & (pl.col("date") <= end_date)).group_by("symbol").agg(
        pl.col("low").min().alias("min_low_period")
    )

    universe = base_close.join(end_close, on="symbol", how="inner")
    universe = universe.join(base_high, on="symbol", how="left")
    universe = universe.join(base_low, on="symbol", how="left")
    universe = universe.with_columns([
        (pl.col("close_0717") / pl.col("close_0706") - 1.0).alias("ret_0706_0717"),
        (pl.col("max_high_period") / pl.col("close_0706") - 1.0).alias("max_ret"),
        (pl.col("min_low_period") / pl.col("close_0706") - 1.0).alias("min_ret"),
    ])

    # 逆势上涨股: 7-17收盘 > 7-6收盘 + 5%
    up_threshold = 0.05
    down_threshold = -0.10  # 下跌股: 7-17 < 7-6 - 10%
    up_stocks = universe.filter(pl.col("ret_0706_0717") > up_threshold)
    down_stocks = universe.filter(pl.col("ret_0706_0717") < down_threshold)
    flat_stocks = universe.filter(
        (pl.col("ret_0706_0717") >= down_threshold) & (pl.col("ret_0706_0717") <= up_threshold)
    )

    print(f"\n  7-6 ~ 7-17 股票池 (共 {len(universe):,} 只):")
    print(f"    逆势上涨 (>+{up_threshold*100:.0f}%):  {len(up_stocks):>5} ({len(up_stocks)/len(universe)*100:.1f}%)")
    print(f"    大幅下跌 (<{down_threshold*100:.0f}%):  {len(down_stocks):>5} ({len(down_stocks)/len(universe)*100:.1f}%)")
    print(f"    平盘:                  {len(flat_stocks):>5} ({len(flat_stocks)/len(universe)*100:.1f}%)")

    # 逆势上涨股分布
    if len(up_stocks) > 0:
        print(f"\n  逆势上涨股收益分布:")
        print(f"    中位数: {up_stocks['ret_0706_0717'].median():+.2%}")
        print(f"    均值:   {up_stocks['ret_0706_0717'].mean():+.2%}")
        print(f"    75%:    {up_stocks['ret_0706_0717'].quantile(0.75):+.2%}")
        print(f"    90%:    {up_stocks['ret_0706_0717'].quantile(0.90):+.2%}")
        print(f"    max:    {up_stocks['ret_0706_0717'].max():+.2%}")

    # 大幅下跌股分布
    if len(down_stocks) > 0:
        print(f"\n  大幅下跌股收益分布:")
        print(f"    中位数: {down_stocks['ret_0706_0717'].median():+.2%}")
        print(f"    均值:   {down_stocks['ret_0706_0717'].mean():+.2%}")
        print(f"    25%:    {down_stocks['ret_0706_0717'].quantile(0.25):+.2%}")
        print(f"    10%:    {down_stocks['ret_0706_0717'].quantile(0.10):+.2%}")
        print(f"    min:    {down_stocks['ret_0706_0717'].min():+.2%}")

    # 保存上涨/下跌股票池
    up_stocks.write_parquet(str(OUTPUT_DIR / "up_stocks_0706_0717.parquet"))
    down_stocks.write_parquet(str(OUTPUT_DIR / "down_stocks_0706_0717.parquet"))
    print(f"\n  保存: {OUTPUT_DIR / 'up_stocks_0706_0717.parquet'}")
    print(f"  保存: {OUTPUT_DIR / 'down_stocks_0706_0717.parquet'}")

    # 显示前20只逆势上涨股
    if len(up_stocks) > 0:
        from engines.universe.symbol_name_map import SymbolNameMap
        name_map = SymbolNameMap.get_name_map()
        up_top = up_stocks.sort("ret_0706_0717", descending=True).head(30)
        print(f"\n  逆势上涨 Top30 (7-6~7-17):")
        print(f"  {'symbol':<10} {'name':<10} {'close_0706':>10} {'close_0717':>10} {'return':>10}")
        print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        for row in up_top.iter_rows(named=True):
            name = name_map.get(row["symbol"], "")
            print(f"  {row['symbol']:<10} {name:<10} {row['close_0706']:>10.2f} {row['close_0717']:>10.2f} {row['ret_0706_0717']:>+9.2%}")


if __name__ == "__main__":
    main()
