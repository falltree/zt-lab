"""V3 测试: 在 V2 基础上添加近5日跌幅过滤, 排除正在暴跌的股票

V2 问题:
  - 7-02/7-03 仍选出 -25% 的大跌股 (如强达电路 -27%, 德科立 -27%)
  - 这些股票可能仍在加速下跌, 不是真正的底部

V3 思路:
  - 在 V2 基础上, 添加过滤: rp_5d > -X% (近5日跌幅不超过X%)
  - 测试不同 X 阈值: -8%, -10%, -12%, -15%
  - 目标: 进一步降低大跌率, 同时保持大涨率
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

from sandbox.experiments.july_reversal_species import (
    load_cs_and_ohlcv, add_rolling_quantiles, _extreme_low_mask, _extreme_high_mask,
    CORE_SIGNALS, AUX_EXTREME_LOW_FACTORS, EXCLUDE_EXTREME_HIGH_FACTORS, WARMUP_DAYS,
)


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


def compute_scores_v3(df, target_dates, rp5d_min=None, rp20d_max=None):
    """V3 评分: V2 基础 + 可选 rp5d/rp20d 过滤"""
    # 计算 extreme_low 信号
    core_el_cols = []
    for factor, _, _ in CORE_SIGNALS:
        col = f"_el_{factor}"
        df = df.with_columns(_extreme_low_mask(factor).cast(pl.Boolean).alias(col))
        core_el_cols.append((factor, col))

    aux_el_cols = []
    for factor in AUX_EXTREME_LOW_FACTORS:
        col = f"_el_{factor}"
        df = df.with_columns(_extreme_low_mask(factor).cast(pl.Boolean).alias(col))
        aux_el_cols.append((factor, col))

    # extreme_high (排除)
    eh_cols = []
    for factor in EXCLUDE_EXTREME_HIGH_FACTORS:
        col = f"_eh_{factor}"
        df = df.with_columns(_extreme_high_mask(factor).cast(pl.Boolean).alias(col))
        eh_cols.append(col)

    df = df.with_columns(
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in eh_cols]).alias("_n_eh")
    )
    df = df.with_columns(
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for _, c in aux_el_cols]).alias("_n_aux_el")
    )

    # 计算 rp_5d, rp_20d
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).alias("_rp_20d"),
    ])

    # 过滤到目标日期
    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    # === 硬过滤 ===
    filter_expr = pl.col("_bear_align") & (~pl.col("_bull_align")) & (pl.col("_n_eh") == 0)
    if rp5d_min is not None:
        filter_expr = filter_expr & (pl.col("_rp_5d") >= rp5d_min)
    if rp20d_max is not None:
        filter_expr = filter_expr & (pl.col("_rp_20d") <= rp20d_max)

    df = df.filter(filter_expr)
    if df.is_empty():
        return pl.DataFrame()

    # 评分
    core_score_exprs = []
    for factor, _, weight in CORE_SIGNALS:
        col = f"_el_{factor}"
        core_score_exprs.append(pl.when(pl.col(col)).then(pl.lit(weight)).otherwise(0.0))
    df = df.with_columns(pl.sum_horizontal(core_score_exprs).alias("_core_score"))
    df = df.with_columns((0.1 * pl.col("_n_aux_el")).alias("_aux_score"))
    df = df.with_columns((pl.col("_core_score") + pl.col("_aux_score")).alias("final_score"))
    df = df.with_columns(
        (pl.sum_horizontal([pl.col(c).cast(pl.Int32) for _, c in core_el_cols])
         + pl.col("_n_aux_el")).alias("_n_el_total")
    )
    df = df.filter(pl.col("final_score") > 0)

    return df.select(["date", "symbol", "final_score", "_n_el_total", "_rp_5d", "_rp_20d"]).rename({
        "_n_el_total": "n_el_total"
    })


def test_v3(date_key, rp5d_min=None, rp20d_max=None, n=20):
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None
    df = add_rolling_quantiles(df)
    scored = compute_scores_v3(df, [target_dt], rp5d_min, rp20d_max)
    if scored.is_empty():
        return None
    return scored.sort("final_score", descending=True).head(n)


def evaluate(picks, raw, target_dt):
    if picks is None or picks.is_empty():
        return None
    rows = []
    for pick in picks.iter_rows(named=True):
        sym = pick["symbol"]
        pick_day_raw = raw.filter((pl.col("symbol") == sym) & (pl.col("date") == target_dt))
        if pick_day_raw.is_empty():
            continue
        pick_close = pick_day_raw["close"][0]
        future = raw.filter((pl.col("symbol") == sym) & (pl.col("date") > target_dt))
        if future.is_empty():
            continue
        max_high = future["high"].max()
        min_low = future["low"].min()
        last_close = future.sort("date")["close"][-1]
        rows.append({
            "symbol": sym,
            "max_ret_pct": (max_high / pick_close - 1) * 100,
            "min_ret_pct": (min_low / pick_close - 1) * 100,
            "last_ret_pct": (last_close / pick_close - 1) * 100,
        })
    if not rows:
        return None
    df = pl.DataFrame(rows)
    n = len(df)
    return {
        "n": n,
        "avg_max": df["max_ret_pct"].mean(),
        "avg_min": df["min_ret_pct"].mean(),
        "avg_last": df["last_ret_pct"].mean(),
        "big_up": df.filter(pl.col("max_ret_pct") > 15).height / n * 100,
        "big_down": df.filter(pl.col("min_ret_pct") < -15).height / n * 100,
        "last_up": df.filter(pl.col("last_ret_pct") > 0).height / n * 100,
        "extreme_down": df.filter(pl.col("min_ret_pct") < -20).height / n * 100,
    }


def main():
    raw = load_raw_period(date(2026, 6, 25), date(2026, 7, 17))

    configs = [
        ("V2 (no rp filter)", None, None),
        ("V3 rp5d>=-15%", -0.15, None),
        ("V3 rp5d>=-12%", -0.12, None),
        ("V3 rp5d>=-10%", -0.10, None),
        ("V3 rp5d>=-8%", -0.08, None),
        ("V3 rp20d<=-10%", None, -0.10),
        ("V3 rp20d<=-15%", None, -0.15),
        ("V3 rp5d>=-10% + rp20d<=-5%", -0.10, -0.05),
        ("V3 rp5d>=-8% + rp20d<=-5%", -0.08, -0.05),
        ("V3 rp5d>=-10% + rp20d<=-10%", -0.10, -0.10),
    ]

    date_keys = ['20260701', '20260702', '20260703']

    print("=" * 120)
    print(" V3 过滤参数测试 (7月初3天综合表现)")
    print("=" * 120)
    print(f"  {'config':<35} {'n':>4} {'avg_max':>9} {'avg_min':>9} {'avg_last':>9} {'big_up':>7} {'big_down':>9} {'last_up':>8} {'ext_dn':>8}")
    print(f"  {'-'*35} {'-'*4} {'-'*9} {'-'*9} {'-'*9} {'-'*7} {'-'*9} {'-'*8} {'-'*8}")

    for name, rp5d_min, rp20d_max in configs:
        all_results = []
        for date_key in date_keys:
            target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
            picks = test_v3(date_key, rp5d_min, rp20d_max, n=20)
            result = evaluate(picks, raw, target_dt)
            if result:
                all_results.append(result)

        if not all_results:
            print(f"  {name:<35} {'无数据':>4}")
            continue

        total_n = sum(r["n"] for r in all_results)
        # 加权平均
        avg_max = sum(r["avg_max"] * r["n"] for r in all_results) / total_n
        avg_min = sum(r["avg_min"] * r["n"] for r in all_results) / total_n
        avg_last = sum(r["avg_last"] * r["n"] for r in all_results) / total_n
        # 比率: 重新计算
        total_big_up = sum(r["big_up"] * r["n"] / 100 for r in all_results)
        total_big_down = sum(r["big_down"] * r["n"] / 100 for r in all_results)
        total_last_up = sum(r["last_up"] * r["n"] / 100 for r in all_results)
        total_ext_dn = sum(r["extreme_down"] * r["n"] / 100 for r in all_results)

        print(f"  {name:<35} {total_n:>4} {avg_max:>+8.2f}% {avg_min:>+8.2f}% {avg_last:>+8.2f}% "
              f"{total_big_up/total_n*100:>6.1f}% {total_big_down/total_n*100:>8.1f}% "
              f"{total_last_up/total_n*100:>7.1f}% {total_ext_dn/total_n*100:>7.1f}%")


if __name__ == "__main__":
    main()
