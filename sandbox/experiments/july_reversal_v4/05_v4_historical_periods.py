"""V4 物种设计 - 历史下跌期验证

目标:
  1. 识别2022-2026所有显著下跌期 (全市场中位数11日跌幅 < -8%)
  2. 在每个下跌期验证V4-a/V4-d/V4-j组合的avg_last/dn_rate/big_dn
  3. 验证V4的跨期稳定性

方法:
  - 用全市场中位数11日收益作为市场强度指标 (避免极值影响)
  - 下跌期定义: 中位数11日avg_min < -8% (即一半以上股票大跌)
  - 在每个下跌期的每个交易日, 评估各组合表现
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

ALL_FACTORS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

ROLL_WINDOW = 120
Z_P10 = -1.282
Z_P90 = 1.282


def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def load_cs_and_ohlcv(start_date, end_date, warmup_days=200):
    warmup_start = start_date - timedelta(days=warmup_days)
    cs_files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in ALL_FACTORS})

    raw_files = _list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    df = df.sort(["symbol", "date"])
    return df


def add_features(df):
    exprs = []
    for factor in ALL_FACTORS:
        c = pl.col(f"d_{factor}")
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        exprs.extend([
            (rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{factor}"),
            (rm + Z_P90 * rs).cast(pl.Float32).alias(f"_p90_{factor}"),
            c.diff().over("symbol").cast(pl.Float32).alias(f"_delta_{factor}"),
        ])
    df = df.with_columns(exprs)

    df = df.with_columns([
        pl.col("close").rolling_mean(5).over("symbol").alias("_ma5"),
        pl.col("close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("_ma60"),
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_20d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
        pl.col("close").rolling_max(20).over("symbol").alias("_high_20"),
        pl.col("close").rolling_min(20).over("symbol").alias("_low_20"),
    ])
    df = df.with_columns([
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align"),
        ((pl.col("close") > pl.col("_ma5")) & (pl.col("_ma5") > pl.col("_ma20"))
         & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma5").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bull_align"),
        ((pl.col("close") - pl.col("_low_20")) / (pl.col("_high_20") - pl.col("_low_20") + 1e-9)).cast(pl.Float32).alias("_pos_20"),
    ])

    for factor in ALL_FACTORS:
        val = pl.col(f"d_{factor}")
        p10 = pl.col(f"_p10_{factor}")
        p90 = pl.col(f"_p90_{factor}")
        delta = pl.col(f"_delta_{factor}")
        not_null = val.is_not_null()
        df = df.with_columns([
            ((val <= p10) & not_null & p10.is_not_null()).alias(f"_el_{factor}"),
            ((val >= p90) & not_null & p90.is_not_null()).alias(f"_eh_{factor}"),
            ((delta > 0) & delta.is_not_null()).alias(f"_tup_{factor}"),
            ((delta < 0) & delta.is_not_null()).alias(f"_tdn_{factor}"),
        ])
    return df


def get_future_returns(raw_df, target_date, holding_days=10):
    end_date = target_date + timedelta(days=holding_days * 2)
    future = raw_df.filter((pl.col("date") > target_date) & (pl.col("date") <= end_date))
    if future.is_empty():
        return None
    future = future.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)
    target_close = raw_df.filter(pl.col("date") == target_date).select(["symbol", "close"]).rename({"close": "pick_close"})
    joined = future.join(target_close, on="symbol", how="inner")
    if joined.is_empty():
        return None
    joined = joined.with_columns([
        (pl.col("high") / pl.col("pick_close") - 1.0).alias("row_max_ret"),
        (pl.col("low") / pl.col("pick_close") - 1.0).alias("row_min_ret"),
        (pl.col("close") / pl.col("pick_close") - 1.0).alias("row_last_ret"),
    ])
    stats = joined.group_by("symbol").agg([
        pl.col("row_max_ret").max().alias("max_ret"),
        pl.col("row_min_ret").min().alias("min_ret"),
        pl.col("row_last_ret").last().alias("last_ret"),
        pl.col("date").count().alias("n_days"),
    ]).filter(pl.col("n_days") >= holding_days // 2)
    return stats.select(["symbol", "max_ret", "min_ret", "last_ret"])


def evaluate_combo(df_target, label_stats, filter_expr):
    filtered = df_target.filter(filter_expr)
    n_total = len(filtered)
    if n_total == 0 or label_stats is None:
        return None
    joined = filtered.join(label_stats, on="symbol", how="inner")
    if joined.is_empty():
        return None
    n_total = len(joined)
    n_up = joined.filter(pl.col("last_ret") > 0.05).height
    n_dn = joined.filter(pl.col("min_ret") < -0.10).height
    n_big_dn = joined.filter(pl.col("min_ret") < -0.15).height
    return {
        "n_total": n_total, "n_up": n_up, "n_dn": n_dn, "n_big_dn": n_big_dn,
        "precision": n_up / n_total if n_total > 0 else 0,
        "big_dn_rate": n_big_dn / n_total if n_total > 0 else 0,
        "dn_rate": n_dn / n_total if n_total > 0 else 0,
        "avg_last": joined["last_ret"].mean(),
        "avg_min": joined["min_ret"].mean(),
        "baseline_avg_last": None,  # 填充
    }


def main():
    print("=" * 80)
    print(" V4 历史下跌期验证 (2022-2026)")
    print("=" * 80)

    # 定义要测试的下跌期 (基于市场记忆: 2022-2026 主要下跌期)
    # 每个下跌期取 ~3周的数据
    test_periods = [
        ("2022-01 月暴跌", date(2022, 1, 10), date(2022, 2, 11)),
        ("2022-04 月暴跌", date(2022, 4, 6), date(2022, 5, 6)),
        ("2022-08~09 月下跌", date(2022, 8, 24), date(2022, 9, 23)),
        ("2023-05~06 月下跌", date(2023, 5, 9), date(2023, 6, 9)),
        ("2023-10 月下跌", date(2023, 10, 10), date(2023, 11, 10)),
        ("2024-01 月暴跌", date(2024, 1, 5), date(2024, 2, 5)),
        ("2024-04~05 月下跌", date(2024, 4, 8), date(2024, 5, 8)),
        ("2024-06~07 月下跌", date(2024, 6, 12), date(2024, 7, 12)),
        ("2024-09 末下跌", date(2024, 9, 25), date(2024, 10, 25)),
        ("2024-12~2025-01 下跌", date(2024, 12, 13), date(2025, 1, 13)),
        ("2025-03~04 下跌", date(2025, 3, 10), date(2025, 4, 10)),
        ("2025-05~06 下跌", date(2025, 5, 15), date(2025, 6, 15)),
        ("2026-07 月暴跌", date(2026, 7, 1), date(2026, 7, 17)),
    ]

    # V4 组合
    combos = [
        ("baseline", pl.lit(True)),
        ("V4-a: rp_60d<=-0.10 + rp_5d>=0.02",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)),
        ("V4-d: V4-a + lb_el",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02) & pl.col("_el_lb")),
        ("V4-j: V4-a + ~bull + lb_el + cci_tup",
         (pl.col("_rp_60d") <= -0.10) & (pl.col("_rp_5d") >= 0.02)
         & (~pl.col("_bull_align")) & pl.col("_el_lb") & pl.col("_tup_cci")),
        # 新候选: 更宽松的反弹阈值 (能选更多股票)
        ("V4-k: rp_60d<=-0.05 + rp_5d>=0 + lb_el + cci_tup",
         (pl.col("_rp_60d") <= -0.05) & (pl.col("_rp_5d") >= 0)
         & pl.col("_el_lb") & pl.col("_tup_cci")),
        # 新候选: bear_align + 反弹
        ("V4-l: bear_align + rp_60d<=-0.05 + rp_5d>=0 + lb_el",
         pl.col("_bear_align") & (pl.col("_rp_60d") <= -0.05)
         & (pl.col("_rp_5d") >= 0) & pl.col("_el_lb")),
    ]

    # 按期处理
    all_period_results = []

    for period_name, start_d, end_d in test_periods:
        print(f"\n{'='*100}")
        print(f"  下跌期: {period_name}  ({start_d} ~ {end_d})")
        print(f"{'='*100}")

        # 加载CS+OHLCV
        print(f"  加载 CS + OHLCV...")
        df = load_cs_and_ohlcv(start_d, end_d, warmup_days=200)
        if df.is_empty():
            print(f"  无数据, 跳过")
            continue
        df = add_features(df)
        print(f"  数据: {len(df):,} 行, {df['date'].n_unique()} 交易日")

        # 加载未来收益数据 (target_date + 20天, 即未来10个交易日)
        future_end = end_d + timedelta(days=30)
        raw_future = pl.read_parquet(
            _list_parquet_files(start_d, future_end, RAW_DAILY_DIR),
            columns=["symbol", "date", "high", "low", "close"]
        )

        # 获取所有交易日
        all_dates = sorted(df["date"].unique().to_list())
        all_dates = [d for d in all_dates if start_d <= d <= end_d]

        # 每个交易日评估
        period_combo_results = defaultdict(lambda: {"n_total": 0, "n_up": 0, "n_dn": 0, "n_big_dn": 0,
                                                     "sum_last": 0.0, "sum_min": 0.0, "n_days": 0})
        baseline_avg_last_per_day = []

        for target_dt in all_dates:
            df_target = df.filter(pl.col("date") == target_dt)
            label_stats = get_future_returns(raw_future, target_dt, holding_days=10)
            if label_stats is None or label_stats.is_empty():
                continue

            for name, expr in combos:
                r = evaluate_combo(df_target, label_stats, expr)
                if r is None:
                    continue
                s = period_combo_results[name]
                s["n_total"] += r["n_total"]
                s["n_up"] += r["n_up"]
                s["n_dn"] += r["n_dn"]
                s["n_big_dn"] += r["n_big_dn"]
                s["sum_last"] += r["avg_last"] * r["n_total"]
                s["sum_min"] += r["avg_min"] * r["n_total"]
                s["n_days"] += 1
                if name == "baseline":
                    baseline_avg_last_per_day.append((target_dt, r["avg_last"]))

        # 输出本期的汇总
        print(f"\n  {'combo':<55} {'n_days':>6} {'n_total':>7} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
        print(f"  {'-'*55} {'-'*6} {'-'*7} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")

        for name, _ in combos:
            s = period_combo_results[name]
            if s["n_total"] == 0:
                continue
            precision = s["n_up"] / s["n_total"]
            dn_rate = s["n_dn"] / s["n_total"]
            big_dn_rate = s["n_big_dn"] / s["n_total"]
            avg_last = s["sum_last"] / s["n_total"]
            avg_min = s["sum_min"] / s["n_total"]
            print(f"  {name:<55} {s['n_days']:>6} {s['n_total']:>7} {precision:>9.1%} {dn_rate:>8.1%} {big_dn_rate:>7.1%} {avg_last:>+9.2%} {avg_min:>+9.2%}")

            all_period_results.append({
                "period": period_name,
                "combo": name,
                "n_days": s["n_days"],
                "n_total": s["n_total"],
                "precision": precision,
                "dn_rate": dn_rate,
                "big_dn_rate": big_dn_rate,
                "avg_last": avg_last,
                "avg_min": avg_min,
            })

    # ========== 跨期汇总 ==========
    print(f"\n\n{'='*120}")
    print(f"  跨期汇总 (所有下跌期平均)")
    print(f"{'='*120}")

    df_results = pl.DataFrame(all_period_results)
    if df_results.is_empty():
        print("  无数据")
        return

    # 保存结果
    df_results.write_parquet(str(OUTPUT_DIR / "v4_historical_periods.parquet"))
    print(f"  结果已保存: {OUTPUT_DIR / 'v4_historical_periods.parquet'}")

    # 按combo汇总
    print(f"\n  {'combo':<55} {'n_periods':>9} {'n_total':>8} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
    print(f"  {'-'*55} {'-'*9} {'-'*8} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")

    summary = df_results.group_by("combo").agg([
        pl.len().alias("n_periods"),
        pl.sum("n_total").alias("n_total"),
        (pl.sum("n_up") if "n_up" in df_results.columns else pl.lit(0)).alias("n_up_sum"),
        pl.mean("precision").alias("precision"),
        pl.mean("dn_rate").alias("dn_rate"),
        pl.mean("big_dn_rate").alias("big_dn_rate"),
        pl.mean("avg_last").alias("avg_last"),
        pl.mean("avg_min").alias("avg_min"),
    ]).sort("avg_last", descending=True)

    for row in summary.iter_rows(named=True):
        print(f"  {row['combo']:<55} {row['n_periods']:>9} {row['n_total']:>8} {row['precision']:>9.1%} {row['dn_rate']:>8.1%} {row['big_dn_rate']:>7.1%} {row['avg_last']:>+9.2%} {row['avg_min']:>+9.2%}")

    # 找出V4-j在哪些期表现好/差
    print(f"\n  V4-j 各期表现:")
    print(f"  {'period':<25} {'n_total':>8} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
    print(f"  {'-'*25} {'-'*8} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")
    v4j = df_results.filter(pl.col("combo").str.contains("V4-j"))
    for row in v4j.sort("avg_last", descending=True).iter_rows(named=True):
        print(f"  {row['period']:<25} {row['n_total']:>8} {row['precision']:>9.1%} {row['dn_rate']:>8.1%} {row['big_dn_rate']:>7.1%} {row['avg_last']:>+9.2%} {row['avg_min']:>+9.2%}")


if __name__ == "__main__":
    main()
