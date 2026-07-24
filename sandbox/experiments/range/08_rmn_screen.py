"""阶段08: RMN Stage 1 规则筛选 — 22 候选事件 IC 评估

对 22 个候选事件计算 IC (Spearman rank correlation vs fwd_ret_3d),
保留 IC > 0.005 AND support ∈ [0.02, 0.5] 的事件进入 Stage 2.

不调用 ComboEventEngine, 完全自定义 IC 计算 (polars rank + corr).

输出:
  range_rmn_screened_events.parquet  [event_name, family, threshold, ic, support, lift, n_fired]
  range_rmn_screen_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

PRIMARY_HORIZON = 3
IC_THRESHOLD = 0.005
SUPPORT_MIN = 0.02
SUPPORT_MAX = 0.5
MIN_SEG_SYMBOLS = 100  # 过滤 2014 段 (只有 1 symbol)


# 22 个候选事件定义: (event_name, family, feature_col, threshold, direction)
# direction: "lt" = event fires when feature < threshold
#            "gt" = event fires when feature > threshold
CANDIDATE_EVENTS = [
    # Family 1: Range Position (4)
    ("rp_20d_low",      "F1_RangePosition", "rp_20d",            0.2,  "lt"),
    ("rp_60d_low",      "F1_RangePosition", "rp_60d",            0.2,  "lt"),
    ("rp_120d_low",     "F1_RangePosition", "rp_120d",           0.2,  "lt"),
    ("bb_low",          "F1_RangePosition", "bb",                0.2,  "lt"),
    # Family 2: Mean Reversion (4)
    ("z_20d_low",       "F2_MeanReversion", "z_20d",            -1.0,  "lt"),
    ("z_60d_low",       "F2_MeanReversion", "z_60d",            -1.0,  "lt"),
    ("rsi_oversold",    "F2_MeanReversion", "rsi1",              30.0, "lt"),
    ("cci_oversold",    "F2_MeanReversion", "cci",              -100.0,"lt"),
    # Family 3: Range Stability (3)
    ("adx_low",         "F3_RangeStability","adx",               20.0, "lt"),
    ("range_narrow",    "F3_RangeStability","range_narrow_60d",  0.8,  "lt"),
    ("range_compress",  "F3_RangeStability","range_compress_20d",0.8,  "lt"),
    # Family 4: False Breakout (3) — already boolean 0/1
    ("fb_down_20d",     "F4_FalseBreakout", "fb_down_20d",       0.5,  "gt"),
    ("fb_down_60d",     "F4_FalseBreakout", "fb_down_60d",       0.5,  "gt"),
    ("fb_up_20d",       "F4_FalseBreakout", "fb_up_20d",         0.5,  "gt"),
    # Family 5: Volume-Price (4)
    ("vol_dry_5d",      "F5_VolumePrice",   "vol_ratio_5d",      0.6,  "lt"),
    ("vol_dry_35d",     "F5_VolumePrice",   "vol_ratio_35d",     0.6,  "lt"),
    ("mavol5_low",      "F5_VolumePrice",   "mavol5_ratio",      0.8,  "lt"),
    ("vol_spike_low",   "F5_VolumePrice",   "vol_spike_low",     0.5,  "gt"),
    # Family 6: Cross-Sectional Rank (4)
    ("cs_bottom_rp",    "F6_CSRank",        "cs_pct_rp_20d",     0.2,  "lt"),
    ("cs_bottom_dev",   "F6_CSRank",        "cs_pct_z_20d",      0.2,  "lt"),
    ("cs_bottom_rsi",   "F6_CSRank",        "cs_pct_rsi1",       0.2,  "lt"),
    ("cs_top_bw",       "F6_CSRank",        "cs_pct_band_width", 0.8,  "gt"),
]


def compute_event_fired(df: pl.DataFrame, feature_col: str, threshold: float, direction: str) -> pl.DataFrame:
    if direction == "lt":
        expr = (pl.col(feature_col) < threshold).cast(pl.Float32).alias("event_fired")
    else:
        expr = (pl.col(feature_col) > threshold).cast(pl.Float32).alias("event_fired")
    return df.with_columns(expr)


def compute_event_ic(df: pl.DataFrame, target_col: str = "fwd_ret_3d") -> dict:
    """计算单事件 IC (Spearman rank correlation, 按 date 分组求均值)"""
    valid = df.filter(
        pl.col("event_fired").is_not_null() &
        pl.col(target_col).is_not_null()
    )
    if valid.is_empty():
        return {"ic": 0.0, "support": 0.0, "lift": 0.0, "n_fired": 0, "n_dates": 0}

    n_total = len(valid)
    n_fired = valid.filter(pl.col("event_fired") > 0.5).height
    support = n_fired / n_total if n_total > 0 else 0.0

    # lift = mean(ret | fired) - mean(ret | not fired)
    fired_ret = valid.filter(pl.col("event_fired") > 0.5)[target_col].mean()
    not_fired_ret = valid.filter(pl.col("event_fired") <= 0.5)[target_col].mean()
    if fired_ret is None:
        fired_ret = 0.0
    if not_fired_ret is None:
        not_fired_ret = 0.0
    lift = float(fired_ret - not_fired_ret)

    # IC: per-date Spearman rank correlation, then average
    # 过滤掉当日 event_fired 全 0 或全 1 的日期 (rank 无方差)
    daily_stats = (
        valid
        .group_by("date")
        .agg([
            pl.col("event_fired").n_unique().alias("n_unique_event"),
            pl.len().alias("n"),
        ])
        .filter(pl.col("n_unique_event") > 1)
    )
    valid_dates = daily_stats["date"].to_list()

    if not valid_dates:
        return {"ic": 0.0, "support": support, "lift": lift, "n_fired": n_fired, "n_dates": 0}

    valid_filtered = valid.filter(pl.col("date").is_in(valid_dates))

    # rank both within date, then Pearson correlation on ranks = Spearman
    ranked = valid_filtered.with_columns([
        pl.col("event_fired").rank().over("date").alias("rank_event"),
        pl.col(target_col).rank().over("date").alias("rank_ret"),
    ])

    daily_ic = (
        ranked
        .group_by("date")
        .agg([
            pl.corr("rank_event", "rank_ret", method="pearson").alias("ic"),
        ])
        .filter(pl.col("ic").is_not_null())
    )

    if daily_ic.is_empty():
        ic_mean = 0.0
    else:
        ic_mean = float(daily_ic["ic"].mean())

    return {
        "ic": ic_mean,
        "support": support,
        "lift": lift,
        "n_fired": n_fired,
        "n_dates": len(valid_dates),
    }


def main():
    print("=" * 70)
    print(" 阶段08: RMN Stage 1 规则筛选 (22 候选事件)")
    print("=" * 70)

    train_path = RANGE_DIR / "range_rmn_features_train.parquet"
    df = pl.read_parquet(str(train_path))
    print(f"加载 train 特征: {len(df)} rows, {len(df.columns)} cols")

    # 过滤掉小段 (2014 段只有 1 symbol)
    seg_sym_count = df.group_by("seg_id").agg(pl.col("symbol").n_unique().alias("n_sym"))
    valid_segs = seg_sym_count.filter(pl.col("n_sym") >= MIN_SEG_SYMBOLS)["seg_id"].to_list()
    print(f"有效段 (≥{MIN_SEG_SYMBOLS} symbols): {valid_segs}")
    df = df.filter(pl.col("seg_id").is_in(valid_segs))
    print(f"过滤后: {len(df)} rows")

    # 过滤 fwd_ret_3d 为 null 的行
    df = df.filter(pl.col(f"fwd_ret_{PRIMARY_HORIZON}d").is_not_null())
    print(f"过滤 null fwd_ret_{PRIMARY_HORIZON}d 后: {len(df)} rows")

    print(f"\n对 22 个候选事件计算 IC (target=fwd_ret_{PRIMARY_HORIZON}d)...")
    print(f"{'event_name':<20} {'family':<22} {'ic':>10} {'support':>10} {'lift':>10} {'n_fired':>10} {'pass':>6}")
    print("-" * 95)

    results = []
    for event_name, family, feature_col, threshold, direction in CANDIDATE_EVENTS:
        if feature_col not in df.columns:
            print(f"{event_name:<20} {family:<22} MISSING COLUMN: {feature_col}")
            continue

        event_df = compute_event_fired(df, feature_col, threshold, direction)
        stats = compute_event_ic(event_df, f"fwd_ret_{PRIMARY_HORIZON}d")

        passed = (
            stats["ic"] > IC_THRESHOLD and
            SUPPORT_MIN <= stats["support"] <= SUPPORT_MAX
        )

        results.append({
            "event_name": event_name,
            "family": family,
            "feature_col": feature_col,
            "threshold": threshold,
            "direction": direction,
            "ic": stats["ic"],
            "support": stats["support"],
            "lift": stats["lift"],
            "n_fired": stats["n_fired"],
            "n_dates": stats["n_dates"],
            "passed": passed,
        })

        print(
            f"{event_name:<20} {family:<22} {stats['ic']:>10.4f} "
            f"{stats['support']:>10.4f} {stats['lift']:>10.4f} "
            f"{stats['n_fired']:>10} {'✓' if passed else '✗':>6}"
        )

    results_df = pl.DataFrame(results)

    # 筛选通过的事件
    screened = results_df.filter(pl.col("passed"))
    print(f"\n通过筛选: {len(screened)} / {len(results_df)} 事件")

    # 保存
    screened_path = RANGE_DIR / "range_rmn_screened_events.parquet"
    results_df.write_parquet(str(screened_path))
    print(f"全部事件结果已保存: {screened_path}")

    # 按族统计
    print(f"\n按族通过率:")
    family_stats = (
        results_df
        .group_by("family")
        .agg([
            pl.len().alias("total"),
            pl.col("passed").sum().alias("passed"),
            pl.col("ic").max().alias("best_ic"),
        ])
        .sort("family")
    )
    print(family_stats)

    # 生成报告
    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append(" RMN Stage 1 规则筛选报告")
    report_lines.append("=" * 100)
    report_lines.append("")
    report_lines.append(f"目标: fwd_ret_{PRIMARY_HORIZON}d")
    report_lines.append(f"筛选条件: IC > {IC_THRESHOLD} AND support ∈ [{SUPPORT_MIN}, {SUPPORT_MAX}]")
    report_lines.append(f"有效段: {valid_segs}")
    report_lines.append("")

    report_lines.append("1. 全部 22 候选事件 IC 表")
    report_lines.append("-" * 100)
    report_lines.append(f"{'event_name':<20} {'family':<22} {'feature':<22} {'thresh':>8} {'dir':>5} "
                        f"{'ic':>10} {'support':>10} {'lift':>10} {'n_fired':>10} {'pass':>6}")
    report_lines.append("-" * 100)
    for r in results:
        report_lines.append(
            f"{r['event_name']:<20} {r['family']:<22} {r['feature_col']:<22} "
            f"{r['threshold']:>8.2f} {r['direction']:>5} "
            f"{r['ic']:>10.4f} {r['support']:>10.4f} {r['lift']:>10.4f} "
            f"{r['n_fired']:>10} {'✓' if r['passed'] else '✗':>6}"
        )

    report_lines.append("")
    report_lines.append("2. 通过筛选的事件 (进入 Stage 2)")
    report_lines.append("-" * 100)
    for r in results:
        if r["passed"]:
            report_lines.append(
                f"  {r['event_name']:<20} {r['family']:<22} IC={r['ic']:.4f} "
                f"support={r['support']:.4f} lift={r['lift']:.4f}"
            )

    report_lines.append("")
    report_lines.append("3. 按族通过率")
    report_lines.append("-" * 60)
    for row in family_stats.iter_rows(named=True):
        report_lines.append(
            f"  {row['family']:<22} {row['passed']}/{row['total']}  "
            f"best_ic={row['best_ic']:.4f}"
        )

    report_path = RANGE_DIR / "range_rmn_screen_report.txt"
    with open(str(report_path), "w") as f:
        f.write("\n".join(report_lines))
    print(f"\n报告已保存: {report_path}")

    print("\n" + "=" * 70)
    print(" 阶段08完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
