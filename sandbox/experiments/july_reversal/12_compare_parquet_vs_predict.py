"""检查 production replay 生成的 parquet 中 7-1 的选股 vs V3 test 的选股

08_v3_performance_verify.py 报告 7-1 选股包含 301042 (score 3.28)
但 09_compare_test_vs_prod.py 报告 V3 test 和 V3 prod (predict) 都不包含 301042

怀疑: replay 和 predict 选股不一致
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

from sandbox.experiments.july_reversal_species import (
    predict_july_reversal, load_cs_and_ohlcv, add_rolling_quantiles,
    compute_scores, WARMUP_DAYS, CORE_SIGNALS, AUX_EXTREME_LOW_FACTORS,
    EXCLUDE_EXTREME_HIGH_FACTORS, _extreme_low_mask, _extreme_high_mask,
)


def compute_scores_v3_test(df, target_dates, rp5d_min=None):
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

    df = df.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).alias("_rp_5d"),
    ])

    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    filter_expr = pl.col("_bear_align") & (~pl.col("_bull_align")) & (pl.col("_n_eh") == 0)
    if rp5d_min is not None:
        filter_expr = filter_expr & (pl.col("_rp_5d") >= rp5d_min)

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
    df = df.filter(pl.col("final_score") > 0)

    return df.select(["date", "symbol", "final_score"])


def main():
    print("=" * 70)
    print(" Production parquet 7-1 选股 vs V3 test 选股 vs predict 选股")
    print("=" * 70)

    target_dt = date(2026, 7, 1)
    date_key = "20260701"

    # === 1. Parquet (from replay) ===
    top20 = pl.read_parquet(str(TOP20_PATH))
    parquet_picks = top20.filter(pl.col("date") == target_dt).sort("rank")
    print(f"\n  Parquet (replay) 7-1 选股 ({len(parquet_picks)} 只):")
    print(f"  {'rank':<6} {'symbol':<10} {'name':<10} {'score':>8}")
    print(f"  {'-'*6} {'-'*10} {'-'*10} {'-'*8}")
    for row in parquet_picks.iter_rows(named=True):
        print(f"  {row['rank']:<6} {row['symbol']:<10} {row['name']:<10} {row['score']:>8.2f}")

    # === 2. predict_july_reversal (single date) ===
    print(f"\n  ---")
    predict_picks = predict_july_reversal(date_key, n=20)
    print(f"\n  predict_july_reversal 7-1 选股 ({len(predict_picks)} 只):")
    print(f"  {'rank':<6} {'symbol':<10} {'name':<10} {'score':>8}")
    print(f"  {'-'*6} {'-'*10} {'-'*10} {'-'*8}")
    for row in predict_picks.iter_rows(named=True):
        print(f"  {row['rank']:<6} {row['symbol']:<10} {row['name']:<10} {row['score']:>8.2f}")

    # === 3. V3 test (single date) ===
    print(f"\n  ---")
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    df = add_rolling_quantiles(df)
    test_scored = compute_scores_v3_test(df, [target_dt], rp5d_min=-0.10)
    test_picks = test_scored.sort("final_score", descending=True).head(20)
    print(f"\n  V3 test 7-1 选股 ({len(test_picks)} 只):")
    print(f"  {'symbol':<10} {'score':>8}")
    print(f"  {'-'*10} {'-'*8}")
    for row in test_picks.iter_rows(named=True):
        print(f"  {row['symbol']:<10} {row['final_score']:>8.2f}")

    # === 4. Production compute_scores (single date) ===
    print(f"\n  ---")
    df2 = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    df2 = add_rolling_quantiles(df2)
    prod_scored = compute_scores(df2, [target_dt])
    prod_picks = prod_scored.sort("final_score", descending=True).head(20)
    print(f"\n  Production compute_scores 7-1 选股 ({len(prod_picks)} 只):")
    print(f"  {'symbol':<10} {'score':>8}")
    print(f"  {'-'*10} {'-'*8}")
    for row in prod_picks.iter_rows(named=True):
        print(f"  {row['symbol']:<10} {row['final_score']:>8.2f}")

    # === 5. 对比 ===
    parquet_symbols = set(parquet_picks["symbol"].to_list())
    predict_symbols = set(predict_picks["symbol"].to_list())
    test_symbols = set(test_picks["symbol"].to_list())
    prod_symbols = set(prod_picks["symbol"].to_list())

    print(f"\n  {'='*50}")
    print(f"  对比")
    print(f"  {'='*50}")
    print(f"    parquet (replay): {len(parquet_symbols)} 只")
    print(f"    predict (single): {len(predict_symbols)} 只")
    print(f"    V3 test (single): {len(test_symbols)} 只")
    print(f"    prod compute_scores (single): {len(prod_symbols)} 只")
    print(f"    parquet ∩ predict: {len(parquet_symbols & predict_symbols)}")
    print(f"    parquet ∩ test: {len(parquet_symbols & test_symbols)}")
    print(f"    parquet ∩ prod: {len(parquet_symbols & prod_symbols)}")
    print(f"    predict ∩ test: {len(predict_symbols & test_symbols)}")
    print(f"    predict ∩ prod: {len(predict_symbols & prod_symbols)}")
    print(f"    test ∩ prod: {len(test_symbols & prod_symbols)}")

    # === 6. parquet 独有的股票 ===
    only_parquet = parquet_symbols - test_symbols
    if only_parquet:
        print(f"\n  仅 parquet (replay) 选出的股票 ({len(only_parquet)} 只):")
        for s in only_parquet:
            row = parquet_picks.filter(pl.col("symbol") == s)
            print(f"    {s}  {row['name'][0]:<10}  score={row['score'][0]:.2f}")


if __name__ == "__main__":
    main()
