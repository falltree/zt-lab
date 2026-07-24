"""V4 物种设计 - V4-l 基础上的评分公式设计

V4-l 硬过滤 (跨期13期 avg_last=+0.54%, baseline=-1.51%):
  bear_align (close < ma20 < ma60)
  + rp_60d <= -0.05 (前期超跌)
  + rp_5d >= 0 (5日开始反弹)
  + lb_el (布林下轨超跌)

任务:
  1. 在 V4-l 过滤下, 分析不同评分因子的区分度
  2. 测试多种评分公式, 选出表现最好的
  3. 验证 top20 实际选股表现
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
        pl.col("volume").rolling_mean(5).over("symbol").alias("_vol_ma5"),
        pl.col("volume").rolling_mean(20).over("symbol").alias("_vol_ma20"),
    ])
    df = df.with_columns([
        ((pl.col("close") < pl.col("_ma20")) & (pl.col("_ma20") < pl.col("_ma60"))
         & pl.col("_ma20").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bear_align"),
        ((pl.col("close") > pl.col("_ma5")) & (pl.col("_ma5") > pl.col("_ma20"))
         & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma5").is_not_null() & pl.col("_ma60").is_not_null()).alias("_bull_align"),
        ((pl.col("close") - pl.col("_low_20")) / (pl.col("_high_20") - pl.col("_low_20") + 1e-9)).cast(pl.Float32).alias("_pos_20"),
        (pl.col("_vol_ma5") / pl.col("_vol_ma20") - 1.0).cast(pl.Float32).alias("_vol_ratio"),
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

    # n_tup (trend_up 因子数)
    tup_cols = [f"_tup_{f}" for f in ALL_FACTORS]
    el_cols = [f"_el_{f}" for f in ALL_FACTORS]
    eh_cols = [f"_eh_{f}" for f in ALL_FACTORS]
    tdn_cols = [f"_tdn_{f}" for f in ALL_FACTORS]
    df = df.with_columns([
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in tup_cols]).alias("_n_tup"),
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in el_cols]).alias("_n_el"),
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in eh_cols]).alias("_n_eh"),
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in tdn_cols]).alias("_n_tdn"),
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


# V4-l 硬过滤
def v4l_filter():
    return (pl.col("_bear_align")
            & (pl.col("_rp_60d") <= -0.05)
            & (pl.col("_rp_5d") >= 0)
            & pl.col("_el_lb"))


def top20_with_score(df_filtered, score_expr):
    """根据评分选出top20"""
    df_scored = df_filtered.with_columns(score_expr.alias("_score"))
    df_scored = df_scored.filter(pl.col("_score").is_not_null())
    df_scored = df_scored.sort(["date", "_score"], descending=[False, True])
    df_top20 = df_scored.group_by("date", maintain_order=True).head(20)
    return df_top20


def evaluate_top20(top20_df, label_stats_dict):
    """评估top20的表现"""
    rows = []
    for target_dt in top20_df["date"].unique().to_list():
        label_stats = label_stats_dict.get(target_dt)
        if label_stats is None:
            continue
        picks = top20_df.filter(pl.col("date") == target_dt)
        joined = picks.join(label_stats, on="symbol", how="inner")
        if joined.is_empty():
            continue
        n = len(joined)
        n_up = joined.filter(pl.col("last_ret") > 0.05).height
        n_dn = joined.filter(pl.col("min_ret") < -0.10).height
        n_big_dn = joined.filter(pl.col("min_ret") < -0.15).height
        rows.append({
            "date": target_dt,
            "n": n,
            "n_up": n_up,
            "n_dn": n_dn,
            "n_big_dn": n_big_dn,
            "precision": n_up / n if n > 0 else 0,
            "dn_rate": n_dn / n if n > 0 else 0,
            "big_dn_rate": n_big_dn / n if n > 0 else 0,
            "avg_last": joined["last_ret"].mean(),
            "avg_min": joined["min_ret"].mean(),
            "avg_max": joined["max_ret"].mean(),
        })
    if not rows:
        return None
    df_res = pl.DataFrame(rows)
    n_total = df_res["n"].sum()
    n_up = df_res["n_up"].sum()
    n_dn = df_res["n_dn"].sum()
    n_big_dn = df_res["n_big_dn"].sum()
    sum_last = (df_res["avg_last"] * df_res["n"]).sum()
    sum_min = (df_res["avg_min"] * df_res["n"]).sum()
    sum_max = (df_res["avg_max"] * df_res["n"]).sum()
    return {
        "n_days": len(df_res),
        "n_total": int(n_total),
        "n_up": int(n_up),
        "n_dn": int(n_dn),
        "n_big_dn": int(n_big_dn),
        "precision": n_up / n_total,
        "dn_rate": n_dn / n_total,
        "big_dn_rate": n_big_dn / n_total,
        "avg_last": sum_last / n_total,
        "avg_min": sum_min / n_total,
        "avg_max": sum_max / n_total,
    }


def main():
    print("=" * 80)
    print(" V4-l 基础上的评分公式设计")
    print("=" * 80)

    test_periods = [
        ("2022-01", date(2022, 1, 10), date(2022, 2, 11)),
        ("2022-04", date(2022, 4, 6), date(2022, 5, 6)),
        ("2022-08~09", date(2022, 8, 24), date(2022, 9, 23)),
        ("2023-05~06", date(2023, 5, 9), date(2023, 6, 9)),
        ("2023-10", date(2023, 10, 10), date(2023, 11, 10)),
        ("2024-01", date(2024, 1, 5), date(2024, 2, 5)),
        ("2024-04~05", date(2024, 4, 8), date(2024, 5, 8)),
        ("2024-06~07", date(2024, 6, 12), date(2024, 7, 12)),
        ("2024-09", date(2024, 9, 25), date(2024, 10, 25)),
        ("2024-12~25-01", date(2024, 12, 13), date(2025, 1, 13)),
        ("2025-03~04", date(2025, 3, 10), date(2025, 4, 10)),
        ("2025-05~06", date(2025, 5, 15), date(2025, 6, 15)),
        ("2026-07", date(2026, 7, 1), date(2026, 7, 17)),
    ]

    # 定义评分公式
    score_formulas = [
        # 1. 仅 rp_5d (5日反弹强度)
        ("rp_5d", pl.col("_rp_5d")),
        # 2. rp_60d (前期超跌深度, 越深越好)
        ("-rp_60d", -pl.col("_rp_60d")),
        # 3. n_tup (因子上涨数)
        ("n_tup", pl.col("_n_tup").cast(pl.Float32)),
        # 4. n_el (超跌因子数)
        ("n_el", pl.col("_n_el").cast(pl.Float32)),
        # 5. n_tup + n_el
        ("n_tup + n_el", pl.col("_n_tup").cast(pl.Float32) + pl.col("_n_el").cast(pl.Float32)),
        # 6. rp_5d + 0.1*n_tup
        ("rp_5d + 0.1*n_tup", pl.col("_rp_5d") + 0.1 * pl.col("_n_tup").cast(pl.Float32)),
        # 7. rp_5d + 0.1*n_el
        ("rp_5d + 0.1*n_el", pl.col("_rp_5d") + 0.1 * pl.col("_n_el").cast(pl.Float32)),
        # 8. -rp_60d + rp_5d (超跌+反弹)
        ("-rp_60d + rp_5d", -pl.col("_rp_60d") + pl.col("_rp_5d")),
        # 9. -rp_60d + rp_5d + 0.1*n_tup
        ("-rp_60d + rp_5d + 0.1*n_tup", -pl.col("_rp_60d") + pl.col("_rp_5d") + 0.1 * pl.col("_n_tup").cast(pl.Float32)),
        # 10. -rp_60d + rp_5d + 0.1*n_el
        ("-rp_60d + rp_5d + 0.1*n_el", -pl.col("_rp_60d") + pl.col("_rp_5d") + 0.1 * pl.col("_n_el").cast(pl.Float32)),
        # 11. rp_5d - rp_60d (反弹/超跌比)
        ("rp_5d - rp_60d", pl.col("_rp_5d") - pl.col("_rp_60d")),
        # 12. 综合公式: -rp_60d + 2*rp_5d + 0.1*(n_tup + n_el)
        ("综合: -rp_60d + 2*rp_5d + 0.1*(n_tup+n_el)",
         -pl.col("_rp_60d") + 2 * pl.col("_rp_5d") + 0.1 * (pl.col("_n_tup") + pl.col("_n_el")).cast(pl.Float32)),
        # 13. 量价配合: rp_5d + vol_ratio
        ("rp_5d + vol_ratio", pl.col("_rp_5d") + pl.col("_vol_ratio")),
        # 14. 距均线位置: pos_20 (低位置=距低点近)
        ("-pos_20", -pl.col("_pos_20")),
        # 15. rp_5d - 0.5*pos_20 (反弹但不要太远离低点)
        ("rp_5d - 0.5*pos_20", pl.col("_rp_5d") - 0.5 * pl.col("_pos_20")),
        # 16. rp_5d - 0.5*rp_20d (短期强于中期)
        ("rp_5d - 0.5*rp_20d", pl.col("_rp_5d") - 0.5 * pl.col("_rp_20d")),
    ]

    # 跨期汇总
    all_formula_results = defaultdict(lambda: {"n_total": 0, "n_up": 0, "n_dn": 0, "n_big_dn": 0,
                                                "sum_last": 0.0, "sum_min": 0.0, "sum_max": 0.0, "n_days": 0})
    formula_per_period = defaultdict(dict)

    for period_name, start_d, end_d in test_periods:
        print(f"\n{'='*100}")
        print(f"  下跌期: {period_name}  ({start_d} ~ {end_d})")
        print(f"{'='*100}")

        df = load_cs_and_ohlcv(start_d, end_d, warmup_days=200)
        if df.is_empty():
            continue
        df = add_features(df)

        # V4-l 过滤
        df_v4l = df.filter(v4l_filter())
        if df_v4l.is_empty():
            print(f"  V4-l 无候选, 跳过")
            continue

        all_dates = sorted(df_v4l["date"].unique().to_list())

        # 加载未来收益
        future_end = end_d + timedelta(days=30)
        raw_future = pl.read_parquet(
            _list_parquet_files(start_d, future_end, RAW_DAILY_DIR),
            columns=["symbol", "date", "high", "low", "close"]
        )

        # 每个日期计算 label_stats
        label_stats_dict = {}
        for target_dt in all_dates:
            label_stats = get_future_returns(raw_future, target_dt, holding_days=10)
            if label_stats is not None and not label_stats.is_empty():
                label_stats_dict[target_dt] = label_stats

        # 评估每个评分公式
        print(f"\n  {'formula':<55} {'n_days':>6} {'n_total':>7} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10} {'avg_max':>10}")
        print(f"  {'-'*55} {'-'*6} {'-'*7} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")

        for name, score_expr in score_formulas:
            top20 = top20_with_score(df_v4l, score_expr)
            if top20.is_empty():
                continue
            r = evaluate_top20(top20, label_stats_dict)
            if r is None:
                continue
            print(f"  {name:<55} {r['n_days']:>6} {r['n_total']:>7} {r['precision']:>9.1%} {r['dn_rate']:>8.1%} {r['big_dn_rate']:>7.1%} {r['avg_last']:>+9.2%} {r['avg_min']:>+9.2%} {r['avg_max']:>+9.2%}")

            # 汇总
            s = all_formula_results[name]
            s["n_total"] += r["n_total"]
            s["n_up"] += r["n_up"]
            s["n_dn"] += r["n_dn"]
            s["n_big_dn"] += r["n_big_dn"]
            s["sum_last"] += r["avg_last"] * r["n_total"]
            s["sum_min"] += r["avg_min"] * r["n_total"]
            s["sum_max"] += r["avg_max"] * r["n_total"]
            s["n_days"] += r["n_days"]
            formula_per_period[name][period_name] = r

    # 跨期汇总
    print(f"\n\n{'='*120}")
    print(f"  跨期汇总 (13个下跌期平均) - 按avg_last降序")
    print(f"{'='*120}")
    print(f"  {'formula':<55} {'n_days':>6} {'n_total':>7} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10} {'avg_max':>10}")
    print(f"  {'-'*55} {'-'*6} {'-'*7} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")

    summary_rows = []
    for name, _ in score_formulas:
        s = all_formula_results[name]
        if s["n_total"] == 0:
            continue
        precision = s["n_up"] / s["n_total"]
        dn_rate = s["n_dn"] / s["n_total"]
        big_dn_rate = s["n_big_dn"] / s["n_total"]
        avg_last = s["sum_last"] / s["n_total"]
        avg_min = s["sum_min"] / s["n_total"]
        avg_max = s["sum_max"] / s["n_total"]
        summary_rows.append({
            "formula": name,
            "n_days": s["n_days"],
            "n_total": s["n_total"],
            "precision": precision,
            "dn_rate": dn_rate,
            "big_dn_rate": big_dn_rate,
            "avg_last": avg_last,
            "avg_min": avg_min,
            "avg_max": avg_max,
        })

    summary_rows.sort(key=lambda x: x["avg_last"], reverse=True)
    for r in summary_rows:
        print(f"  {r['formula']:<55} {r['n_days']:>6} {r['n_total']:>7} {r['precision']:>9.1%} {r['dn_rate']:>8.1%} {r['big_dn_rate']:>7.1%} {r['avg_last']:>+9.2%} {r['avg_min']:>+9.2%} {r['avg_max']:>+9.2%}")

    # 输出最优公式在7月表现
    if summary_rows:
        best_formula = summary_rows[0]["formula"]
        print(f"\n\n  最优公式 '{best_formula}' 各期表现:")
        print(f"  {'period':<20} {'n_days':>6} {'n_total':>7} {'precision':>10} {'dn_rate':>9} {'big_dn':>8} {'avg_last':>10} {'avg_min':>10}")
        print(f"  {'-'*20} {'-'*6} {'-'*7} {'-'*10} {'-'*9} {'-'*8} {'-'*10} {'-'*10}")
        for period_name, r in formula_per_period[best_formula].items():
            print(f"  {period_name:<20} {r['n_days']:>6} {r['n_total']:>7} {r['precision']:>9.1%} {r['dn_rate']:>8.1%} {r['big_dn_rate']:>7.1%} {r['avg_last']:>+9.2%} {r['avg_min']:>+9.2%}")


if __name__ == "__main__":
    main()
