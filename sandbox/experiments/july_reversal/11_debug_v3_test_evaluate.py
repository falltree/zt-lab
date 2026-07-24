"""调试 V3 test evaluate 函数 - 打印每只股票的实际收益

V3 test 报告 avg_min=-7.20%, avg_last=-2.69% (n=60)
但单只 300464 已是 min=-19.61%, last=-17.09%
怀疑 evaluate 函数有 bug 或被 skip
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
    load_cs_and_ohlcv, add_rolling_quantiles, WARMUP_DAYS,
    CORE_SIGNALS, AUX_EXTREME_LOW_FACTORS, EXCLUDE_EXTREME_HIGH_FACTORS,
    _extreme_low_mask, _extreme_high_mask,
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
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).alias("_rp_20d"),
    ])

    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    filter_expr = pl.col("_bear_align") & (~pl.col("_bull_align")) & (pl.col("_n_eh") == 0)
    if rp5d_min is not None:
        filter_expr = filter_expr & (pl.col("_rp_5d") >= rp5d_min)
    if rp20d_max is not None:
        filter_expr = filter_expr & (pl.col("_rp_20d") <= rp20d_max)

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

    return df.select(["date", "symbol", "final_score", "_n_el_total"]).rename({
        "_n_el_total": "n_el_total"
    })


def test_v3(date_key, rp5d_min=None, n=20):
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
    df = load_cs_and_ohlcv(target_dt, target_dt, WARMUP_DAYS)
    if df.is_empty():
        return None
    df = add_rolling_quantiles(df)
    scored = compute_scores_v3(df, [target_dt], rp5d_min)
    if scored.is_empty():
        return None
    return scored.sort("final_score", descending=True).head(n)


def evaluate_debug(picks, raw, target_dt):
    """V3 test 的 evaluate 函数, 加调试输出"""
    if picks is None or picks.is_empty():
        return None, []
    rows = []
    debug_rows = []
    n_skip_no_pickday = 0
    n_skip_no_future = 0
    for pick in picks.iter_rows(named=True):
        sym = pick["symbol"]
        pick_day_raw = raw.filter((pl.col("symbol") == sym) & (pl.col("date") == target_dt))
        if pick_day_raw.is_empty():
            n_skip_no_pickday += 1
            debug_rows.append({
                "symbol": sym, "status": "skip_no_pickday",
                "pick_close": None, "min_ret_pct": None, "last_ret_pct": None,
            })
            continue
        pick_close = pick_day_raw["close"][0]
        future = raw.filter((pl.col("symbol") == sym) & (pl.col("date") > target_dt))
        if future.is_empty():
            n_skip_no_future += 1
            debug_rows.append({
                "symbol": sym, "status": "skip_no_future",
                "pick_close": pick_close, "min_ret_pct": None, "last_ret_pct": None,
            })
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
        debug_rows.append({
            "symbol": sym, "status": "ok",
            "pick_close": pick_close, "min_ret_pct": (min_low / pick_close - 1) * 100,
            "last_ret_pct": (last_close / pick_close - 1) * 100,
        })

    print(f"    evaluate_debug: n_picks={len(picks)}, n_ok={len(rows)}, "
          f"n_skip_no_pickday={n_skip_no_pickday}, n_skip_no_future={n_skip_no_future}")
    if not rows:
        return None, debug_rows
    df = pl.DataFrame(rows)
    n = len(df)
    result = {
        "n": n,
        "avg_max": df["max_ret_pct"].mean(),
        "avg_min": df["min_ret_pct"].mean(),
        "avg_last": df["last_ret_pct"].mean(),
        "big_up": df.filter(pl.col("max_ret_pct") > 15).height / n * 100,
        "big_down": df.filter(pl.col("min_ret_pct") < -15).height / n * 100,
        "last_up": df.filter(pl.col("last_ret_pct") > 0).height / n * 100,
        "extreme_down": df.filter(pl.col("min_ret_pct") < -20).height / n * 100,
    }
    return result, debug_rows


def main():
    print("=" * 70)
    print(" V3 test evaluate 调试 - 逐股打印收益")
    print("=" * 70)

    raw = load_raw_period(date(2026, 6, 25), date(2026, 7, 17))
    print(f"  raw 行数: {len(raw):,}")

    date_keys = ['20260701', '20260702', '20260703']
    all_debug = []
    all_results = []

    for date_key in date_keys:
        target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))
        print(f"\n  === {date_key} ===")
        picks = test_v3(date_key, rp5d_min=-0.10, n=20)
        print(f"  picks 数: {len(picks) if picks is not None else 0}")
        result, debug = evaluate_debug(picks, raw, target_dt)
        if result:
            print(f"  result: n={result['n']}, avg_min={result['avg_min']:+.2f}%, avg_last={result['avg_last']:+.2f}%")
            all_results.append(result)
        for d in debug:
            d["pick_date"] = target_dt
            all_debug.append(d)

    # 打印所有调试行
    print(f"\n  {'='*70}")
    print(f"  所有选股调试明细 (按 min_ret_pct 升序)")
    print(f"  {'='*70}")
    print(f"  {'pick_date':<12} {'symbol':<10} {'status':<15} {'pick_close':>10} {'min_ret':>10} {'last_ret':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*15} {'-'*10} {'-'*10} {'-'*10}")

    debug_df = pl.DataFrame(all_debug)
    # 只显示 ok 的, 按 min_ret_pct 升序
    ok_df = debug_df.filter(pl.col("status") == "ok").sort("min_ret_pct")
    for row in ok_df.iter_rows(named=True):
        print(f"  {str(row['pick_date']):<12} {row['symbol']:<10} {row['status']:<15} "
              f"{row['pick_close']:>10.2f} {row['min_ret_pct']:>+9.2f}% {row['last_ret_pct']:>+9.2f}%")

    # 汇总
    if all_results:
        total_n = sum(r["n"] for r in all_results)
        avg_min = sum(r["avg_min"] * r["n"] for r in all_results) / total_n
        avg_last = sum(r["avg_last"] * r["n"] for r in all_results) / total_n
        print(f"\n  {'='*50}")
        print(f"  汇总 (n={total_n})")
        print(f"  {'='*50}")
        print(f"    avg_min:  {avg_min:>+8.2f}%")
        print(f"    avg_last: {avg_last:>+8.2f}%")


if __name__ == "__main__":
    main()
