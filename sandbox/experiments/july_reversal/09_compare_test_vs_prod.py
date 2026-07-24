"""对比 V3 测试脚本选股 vs 生产 predict_july_reversal 选股 (2026-07-01)

发现:
  - V3 test (07_v3_filter_test.py) 报告 avg_last=-2.69%
  - V3 production (08_v3_performance_verify.py) 报告 avg_last=-14.76%
  - 两者应该用相同逻辑, 但结果差异巨大

目的:
  - 找出选股差异
  - 定位根本原因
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

from sandbox.experiments.july_reversal_species import (
    predict_july_reversal, load_cs_and_ohlcv, add_rolling_quantiles,
    compute_scores, WARMUP_DAYS, CORE_SIGNALS, AUX_EXTREME_LOW_FACTORS,
    EXCLUDE_EXTREME_HIGH_FACTORS, _extreme_low_mask, _extreme_high_mask,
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


def compute_scores_v3_test(df, target_dates, rp5d_min=None, rp20d_max=None):
    """V3 评分 (复制自 07_v3_filter_test.py): V2 基础 + 可选 rp5d/rp20d 过滤"""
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

    # 计算 rp_5d, rp_20d (test 脚本是在 compute_scores_v3 内部计算)
    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).alias("_rp_5d_test"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).alias("_rp_20d_test"),
    ])

    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    filter_expr = pl.col("_bear_align") & (~pl.col("_bull_align")) & (pl.col("_n_eh") == 0)
    if rp5d_min is not None:
        filter_expr = filter_expr & (pl.col("_rp_5d_test") >= rp5d_min)
    if rp20d_max is not None:
        filter_expr = filter_expr & (pl.col("_rp_20d_test") <= rp20d_max)

    df = df.filter(filter_expr)
    if df.is_empty():
        return pl.DataFrame()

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

    return df.select(["date", "symbol", "final_score", "_n_el_total", "_rp_5d_test", "_rp_20d_test"]).rename({
        "_n_el_total": "n_el_total"
    })


def test_v3(date_key, rp5d_min=None, rp20d_max=None, n=20):
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None
    df = add_rolling_quantiles(df)
    scored = compute_scores_v3_test(df, [target_dt], rp5d_min, rp20d_max)
    if scored.is_empty():
        return None
    return scored.sort("final_score", descending=True).head(n)


def main():
    print("=" * 70)
    print(" V3 test 选股 vs V3 production 选股 对比 (2026-07-01)")
    print("=" * 70)

    date_key = "20260701"
    target_dt = date(2026, 7, 1)

    # === 1. V3 test 选股 ===
    test_picks = test_v3(date_key, rp5d_min=-0.10, n=20)
    print(f"\n  V3 test 选股 ({len(test_picks)} 只):")
    print(f"  {'symbol':<10} {'score':>8} {'rp_5d':>10} {'rp_20d':>10} {'n_el':>5}")
    print(f"  {'-'*10} {'-'*8} {'-'*10} {'-'*10} {'-'*5}")
    test_picks_sorted = test_picks.sort("final_score", descending=True)
    for row in test_picks_sorted.iter_rows(named=True):
        print(f"  {row['symbol']:<10} {row['final_score']:>8.2f} {row['_rp_5d_test']:>+9.2%} {row['_rp_20d_test']:>+9.2%} {row['n_el_total']:>5}")

    # === 2. V3 production 选股 ===
    prod_picks = predict_july_reversal(date_key, n=20)
    print(f"\n  V3 production 选股 ({len(prod_picks)} 只):")
    print(f"  {'symbol':<10} {'score':>8} {'rank':>5} {'name':<10}")
    print(f"  {'-'*10} {'-'*8} {'-'*5} {'-'*10}")
    prod_picks_sorted = prod_picks.sort("score", descending=True)
    for row in prod_picks_sorted.iter_rows(named=True):
        print(f"  {row['symbol']:<10} {row['score']:>8.2f} {row['rank']:>5} {row['name']:<10}")

    # === 3. 对比 ===
    test_symbols = set(test_picks_sorted["symbol"].to_list())
    prod_symbols = set(prod_picks_sorted["symbol"].to_list())
    common = test_symbols & prod_symbols
    only_test = test_symbols - prod_symbols
    only_prod = prod_symbols - test_symbols

    print(f"\n  {'='*50}")
    print(f"  对比结果")
    print(f"  {'='*50}")
    print(f"    共同选出: {len(common)}")
    print(f"    仅 test 选出: {len(only_test)}")
    print(f"    仅 production 选出: {len(only_prod)}")

    if only_test:
        print(f"\n  仅 test 选出的股票:")
        for s in only_test:
            row = test_picks_sorted.filter(pl.col("symbol") == s)
            print(f"    {s}  score={row['final_score'][0]:.2f}  rp_5d={row['_rp_5d_test'][0]:+.2%}")

    if only_prod:
        print(f"\n  仅 production 选出的股票:")
        for s in only_prod:
            row = prod_picks_sorted.filter(pl.col("symbol") == s)
            print(f"    {s}  score={row['score'][0]:.2f}")

    # === 4. 直接用同一份 df 对比 compute_scores vs compute_scores_v3 ===
    print(f"\n  {'='*50}")
    print(f"  直接用同一份 df 对比 compute_scores vs compute_scores_v3")
    print(f"  {'='*50}")
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    df = add_rolling_quantiles(df)
    print(f"  df 行数: {len(df):,}")

    # production compute_scores
    prod_scored = compute_scores(df, [target_dt])
    print(f"  production compute_scores 候选数: {len(prod_scored)}")

    # test compute_scores_v3
    test_scored = compute_scores_v3_test(df, [target_dt], rp5d_min=-0.10)
    print(f"  test compute_scores_v3 候选数: {len(test_scored)}")

    # 看看 production 候选 vs test 候选的差异
    prod_all = set(prod_scored["symbol"].to_list())
    test_all = set(test_scored["symbol"].to_list())
    print(f"\n  所有候选对比 (不只 top20):")
    print(f"    production 候选数: {len(prod_all)}")
    print(f"    test 候选数: {len(test_all)}")
    print(f"    共同候选: {len(prod_all & test_all)}")
    print(f"    仅 production: {len(prod_all - test_all)}")
    print(f"    仅 test: {len(test_all - prod_all)}")

    if prod_all - test_all:
        print(f"\n  仅 production 候选 (前10个):")
        diff_syms = list(prod_all - test_all)[:10]
        for s in diff_syms:
            prod_row = prod_scored.filter(pl.col("symbol") == s)
            print(f"    {s}  prod_score={prod_row['final_score'][0]:.2f}")

    if test_all - prod_all:
        print(f"\n  仅 test 候选 (前10个):")
        diff_syms = list(test_all - prod_all)[:10]
        for s in diff_syms:
            test_row = test_scored.filter(pl.col("symbol") == s)
            print(f"    {s}  test_score={test_row['final_score'][0]:.2f}  rp_5d={test_row['_rp_5d_test'][0]:+.2%}")


if __name__ == "__main__":
    main()
