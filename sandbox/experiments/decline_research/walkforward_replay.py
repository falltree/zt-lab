"""V-type Reversal Species: Walk-forward Validation & Yearly Replay

物种: D_{factor} extreme_low (T) → extreme_high (T+5)
因子: rsi1, macd, k, cci

三个信号:
  A. Simple (可交易, 无前视): extreme_low at T
  B. Species (V型反转完整模式): extreme_low at T AND extreme_high at T+5
  C. Trend reversal (鲁棒信号): trend_dn at T AND extreme_high at T+5

Walk-forward: 按2022-2026每年统计, 检查excess return一致性
Replay: 每年T+1/T+3/T+5/T+10收益统计

用法:
  python3 sandbox/experiments/decline_research/walkforward_replay.py
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import time
from pathlib import Path
from datetime import date, timedelta
import importlib.util

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "decline_research"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

# 导入 mp_native phase6 的因子框架
_spec6 = importlib.util.spec_from_file_location(
    "phase6",
    str(PROJECT_ROOT / "sandbox" / "experiments" / "mp_native" / "06_cross_period_combo.py")
)
phase6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(phase6)

load_daily_cs = phase6.load_daily_cs
add_daily_quantiles = phase6.add_daily_quantiles
daily_state_mask = phase6.daily_state_mask

FACTORS = ["rsi1", "macd", "k", "cci"]
HORIZONS = [1, 3, 5, 10]
YEARS = [2022, 2023, 2024, 2025, 2026]
CONFIRM_DAYS = 5  # T+5 确认窗口


def load_close_prices(start_date, end_date):
    """从 raw daily 加载收盘价"""
    warmup_start = start_date - timedelta(days=30)
    files = []
    cur_y, cur_m = warmup_start.year, warmup_start.month
    end_y, end_m = end_date.year, end_date.month
    while (cur_y, cur_m) <= (end_y, end_m):
        f = RAW_DAILY_DIR / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1

    df = pl.read_parquet(files, columns=["symbol", "date", "close"])
    df = df.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    df = df.sort(["symbol", "date"])
    return df


def compute_forward_returns(df):
    """计算 T+1, T+3, T+5, T+10 前向收益"""
    exprs = []
    for h in HORIZONS:
        exprs.append(
            (pl.col("close").shift(-h).over("symbol") / pl.col("close") - 1.0)
            .cast(pl.Float32)
            .alias(f"fwd_ret_{h}d")
        )
    return df.with_columns(exprs)


def compute_stats(df, mask_expr, benchmark_df, label):
    """计算信号统计: 按年分组, 前向收益, 超额收益, 命中率"""
    signal_df = df.filter(mask_expr)

    if signal_df.is_empty():
        print(f"  {label}: 无信号")
        return pl.DataFrame(), pl.DataFrame()

    stats = signal_df.group_by("year").agg([
        pl.len().alias("n_signals"),
        *[pl.col(f"fwd_ret_{h}d").mean().alias(f"ret_{h}d") for h in HORIZONS],
        *[(pl.col(f"fwd_ret_{h}d") > 0).mean().alias(f"hit_rate_{h}d") for h in HORIZONS],
        pl.col(f"fwd_ret_5d").median().alias("median_ret_5d"),
    ]).sort("year")

    stats = stats.join(benchmark_df, on="year")
    for h in HORIZONS:
        stats = stats.with_columns(
            (pl.col(f"ret_{h}d") - pl.col(f"bench_ret_{h}d")).alias(f"excess_{h}d")
        )

    return signal_df, stats


def print_stats(stats, label):
    """打印统计表"""
    print(f"\n  [{label}]")
    if stats.is_empty():
        print("    (无数据)")
        return

    cols = ["year", "n_signals"]
    for h in HORIZONS:
        cols += [f"ret_{h}d", f"excess_{h}d", f"hit_rate_{h}d"]

    display = stats.select([c for c in cols if c in stats.columns])
    for row in display.iter_rows(named=True):
        y = row["year"]
        n = row["n_signals"]
        parts = [f"{y}: n={n}"]
        for h in HORIZONS:
            r = row.get(f"ret_{h}d")
            e = row.get(f"excess_{h}d")
            hr = row.get(f"hit_rate_{h}d")
            if r is not None and not np.isnan(r):
                parts.append(f"T+{h}d={r:.4f}")
            if e is not None and not np.isnan(e):
                parts.append(f"α={e:+.4f}")
            if hr is not None and not np.isnan(hr):
                parts.append(f"HR={hr:.1%}")
        print(f"    {' | '.join(parts)}")


def main():
    t0 = time.time()
    print(f"\n{'='*70}")
    print(f" V-type Reversal Species: Walk-forward Validation & Yearly Replay")
    print(f"{'='*70}")
    print(f" Factors: {FACTORS}")
    print(f" Horizons: T+{', T+'.join(str(h) for h in HORIZONS)}")
    print(f" Years: {YEARS}")

    # ==== 1. 加载数据 ====
    start_date = date(2022, 1, 1)
    end_date = date(2026, 7, 13)

    print(f"\n[1/5] 加载数据 ({start_date} ~ {end_date})")

    print(f"  加载日线 CS...")
    daily_cs = load_daily_cs(start_date, end_date, FACTORS, warmup_days=200)
    print(f"  日线 CS: {len(daily_cs)} 行")

    print(f"  加载收盘价...")
    closes = load_close_prices(start_date, end_date)
    print(f"  收盘价: {len(closes)} 行")

    df = closes.join(daily_cs, on=["date", "symbol"], how="inner")
    df = df.sort(["symbol", "date"])
    df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    print(f"  Join后: {len(df)} 行")

    # ==== 2. 计算 rolling 分位 + 状态掩码 ====
    print(f"\n[2/5] 计算 rolling 分位和状态掩码")
    for factor in FACTORS:
        df = add_daily_quantiles(df, factor)

        el = daily_state_mask(factor, "extreme_low").cast(pl.Boolean).alias(f"_el_{factor}")
        eh = daily_state_mask(factor, "extreme_high").cast(pl.Boolean).alias(f"_eh_{factor}")
        td = daily_state_mask(factor, "trend_dn").cast(pl.Boolean).alias(f"_td_{factor}")

        df = df.with_columns([el, eh, td])

        # T+5 确认: extreme_high at T+5
        df = df.with_columns(
            pl.col(f"_eh_{factor}").shift(-CONFIRM_DAYS).over("symbol").alias(f"_eh5d_{factor}")
        )

        # 物种掩码
        df = df.with_columns([
            (pl.col(f"_el_{factor}") & pl.col(f"_eh5d_{factor}")).alias(f"_species_{factor}"),
            (pl.col(f"_td_{factor}") & pl.col(f"_eh5d_{factor}")).alias(f"_trend_rev_{factor}"),
        ])

    # ==== 3. 计算前向收益 ====
    print(f"\n[3/5] 计算前向收益")
    df = compute_forward_returns(df)
    df = df.with_columns(pl.col("date").dt.year().alias("year"))

    # ==== 4. Benchmark ====
    print(f"\n[4/5] Benchmark (全市场平均)")
    benchmark = df.group_by("year").agg([
        pl.len().alias("n_stocks"),
        *[pl.col(f"fwd_ret_{h}d").mean().alias(f"bench_ret_{h}d") for h in HORIZONS],
    ]).sort("year")

    for row in benchmark.iter_rows(named=True):
        parts = [f"{row['year']}: n={row['n_stocks']}"]
        for h in HORIZONS:
            v = row.get(f"bench_ret_{h}d")
            if v is not None and not np.isnan(v):
                parts.append(f"T+{h}d={v:.4f}")
        print(f"  {' | '.join(parts)}")

    # ==== 5. 信号统计 ====
    print(f"\n[5/5] 信号统计与 Walk-forward 验证")

    all_results = []

    # --- Signal A: Simple (extreme_low at T) ---
    print(f"\n{'='*70}")
    print(f" Signal A: Simple (extreme_low at T, 可交易无前视)")
    print(f"{'='*70}")

    for factor in FACTORS:
        mask = pl.col(f"_el_{factor}") == True
        _, stats = compute_stats(df, mask, benchmark, f"Simple_{factor}")
        print_stats(stats, f"Simple_{factor}")
        if not stats.is_empty():
            stats = stats.with_columns([
                pl.lit(factor).alias("factor"),
                pl.lit("simple").alias("signal_type"),
            ])
            all_results.append(stats)

    # 合并信号 (任一因子 extreme_low)
    any_el = pl.any_horizontal([pl.col(f"_el_{f}") for f in FACTORS])
    _, combined_simple = compute_stats(df, any_el, benchmark, "Simple_ALL")
    print_stats(combined_simple, "Simple_ALL (combined)")
    if not combined_simple.is_empty():
        combined_simple = combined_simple.with_columns([
            pl.lit("ALL").alias("factor"),
            pl.lit("simple").alias("signal_type"),
        ])
        all_results.append(combined_simple)

    # --- Signal B: Species (extreme_low → extreme_high at T+5) ---
    print(f"\n{'='*70}")
    print(f" Signal B: Species (extreme_low at T → extreme_high at T+5, V型反转)")
    print(f"{'='*70}")

    for factor in FACTORS:
        mask = pl.col(f"_species_{factor}") == True
        _, stats = compute_stats(df, mask, benchmark, f"Species_{factor}")
        print_stats(stats, f"Species_{factor}")
        if not stats.is_empty():
            stats = stats.with_columns([
                pl.lit(factor).alias("factor"),
                pl.lit("species").alias("signal_type"),
            ])
            all_results.append(stats)

    # --- Signal C: Trend reversal (trend_dn → extreme_high at T+5) ---
    print(f"\n{'='*70}")
    print(f" Signal C: Trend Reversal (trend_dn at T → extreme_high at T+5)")
    print(f"{'='*70}")

    for factor in FACTORS:
        mask = pl.col(f"_trend_rev_{factor}") == True
        _, stats = compute_stats(df, mask, benchmark, f"TrendRev_{factor}")
        print_stats(stats, f"TrendRev_{factor}")
        if not stats.is_empty():
            stats = stats.with_columns([
                pl.lit(factor).alias("factor"),
                pl.lit("trend_rev").alias("signal_type"),
            ])
            all_results.append(stats)

    # 合并 trend reversal
    any_tr = pl.any_horizontal([pl.col(f"_trend_rev_{f}") for f in FACTORS])
    _, combined_tr = compute_stats(df, any_tr, benchmark, "TrendRev_ALL")
    print_stats(combined_tr, "TrendRev_ALL (combined)")
    if not combined_tr.is_empty():
        combined_tr = combined_tr.with_columns([
            pl.lit("ALL").alias("factor"),
            pl.lit("trend_rev").alias("signal_type"),
        ])
        all_results.append(combined_tr)

    # ==== Walk-forward 验证判定 ====
    print(f"\n{'='*70}")
    print(f" Walk-forward 验证判定")
    print(f"{'='*70}")

    if all_results:
        all_df = pl.concat(all_results, how="diagonal_relaxed")

        print(f"\n--- 各信号 T+5d Excess Return (超额收益) 按年 ---")
        print(f"{'Signal':<25} {'Factor':<8} ", end="")
        for y in YEARS:
            print(f"{y:>10}", end="")
        print(f" {'Avg':>8} {'Verdict':>10}")

        for signal_type in ["simple", "species", "trend_rev"]:
            sig_df = all_df.filter(pl.col("signal_type") == signal_type)
            for factor in FACTORS + ["ALL"]:
                f_df = sig_df.filter(pl.col("factor") == factor)
                if f_df.is_empty():
                    continue

                vals = {}
                for row in f_df.iter_rows(named=True):
                    v = row.get("excess_5d")
                    if v is not None and not np.isnan(v):
                        vals[row["year"]] = v

                if not vals:
                    continue

                label = f"{signal_type}_{factor}"
                print(f"{label:<25} {factor:<8} ", end="")
                for y in YEARS:
                    v = vals.get(y)
                    if v is not None:
                        print(f"{v:>10.4f}", end="")
                    else:
                        print(f"{'--':>10}", end="")

                avg_val = np.mean(list(vals.values()))
                n_pos = sum(1 for v in vals.values() if v > 0)
                n_total = len(vals)
                verdict = "PASS" if n_pos == n_total else (f"{n_pos}/{n_total}" if n_pos >= n_total * 0.6 else "FAIL")
                print(f" {avg_val:>8.4f} {verdict:>10}")

        # 保存结果
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / "walkforward_replay_results.parquet"
        all_df.write_parquet(str(output_path))
        print(f"\n保存: {output_path}")

    # ==== 总结 ====
    print(f"\n{'='*70}")
    print(f" 总结")
    print(f"{'='*70}")
    print(f"""
 Walk-forward 验证结论:
  - Signal A (Simple, extreme_low): 可交易信号, 无前视偏差
  - Signal B (Species, V型反转): 完整模式, 有T+5确认前视
  - Signal C (Trend Reversal): 鲁棒信号, trend_dn→extreme_high

 判定标准:
  - PASS: 所有年份超额收益为正
  - x/N: N个年份中有x个为正 (>=60%为部分通过)
  - FAIL: 正收益年份 < 60%

 注: Simple信号无前视偏差, 是实际可交易的信号
     Species/TrendRev信号包含T+5确认, 有前视偏差, 仅验证模式有效性
""")

    print(f"\n总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
