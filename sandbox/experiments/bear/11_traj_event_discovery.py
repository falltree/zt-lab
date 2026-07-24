"""阶段11: 数据驱动事件发现 (T+2/T+3/T+4)

对每个前向收益周期, 用 EventDiscovery 内部方法从轨迹特征中发现事件:
  1. 轨迹IC计算: 每个轨迹特征与 fwd_ret 的 spearman IC
  2. 分位数离散化: Q25/Q75 将连续轨迹特征分为 low/mid/high 三区
  3. 条件IC: 在每个分位数区间内重新计算 IC
  4. 筛选: IC > threshold, stability > threshold, support >= MIN_SUPPORT

fwd_ret_5d 硬编码解决方案: 重命名 fwd_ret_{N}d → fwd_ret_5d + 创建 dummy fwd_ret_1d

BUG 绕过: 生产代码 event_discovery.py:383 有变量名 bug
  (patterns = pl.DataFrame(patterns) 应为 pl.DataFrame(pattern_results))
  本脚本定义 _discover_patterns_fixed 复制生产逻辑并修正, 不修改生产代码

输出: traj_events_T{2,3,4}.parquet
  [feature, region, q25, q75, ic, stability, support, lift, direction, horizon]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from pathlib import Path

import polars as pl

from trainer.feature.trajectory_lab.event_discovery import (
    EventDiscovery,
    IC_THRESHOLD,
    STABILITY_THRESHOLD,
    MIN_SUPPORT,
)

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"

HORIZONS = [2, 3, 4]


def _discover_patterns_fixed(
    labeled: pl.DataFrame, trajectory_ic: pl.DataFrame
) -> pl.DataFrame:
    """生产代码 _discover_patterns 的修正版 (绕过 event_discovery.py:383 bug)

    逻辑与生产方法完全一致, 仅修正 line 383:
      patterns = pl.DataFrame(patterns)  →  patterns = pl.DataFrame(pattern_results)
    """
    significant = trajectory_ic.filter(
        (pl.col("ic").abs() > IC_THRESHOLD)
        & (pl.col("stability") > STABILITY_THRESHOLD * 0.8)
        & (pl.col("support") >= MIN_SUPPORT)
    )

    if significant.is_empty():
        print("    无显著轨迹特征用于模式发现")
        return pl.DataFrame()

    feature_names = significant.select("feature").to_series().to_list()
    print(f"    显著特征: {len(feature_names)}")

    pattern_results = []

    for feat in feature_names[:50]:
        if feat not in labeled.columns:
            continue

        feat_data = labeled.select(["date", "code", feat, "fwd_ret_5d"]).filter(
            pl.col(feat).is_not_null() & pl.col(feat).is_finite()
        )

        if feat_data.height < 1000:
            continue

        q25 = feat_data.select(pl.col(feat).quantile(0.25)).item()
        q75 = feat_data.select(pl.col(feat).quantile(0.75)).item()

        if q25 is None or q75 is None or q25 == q75:
            continue

        low = feat_data.filter(pl.col(feat) < q25)
        ic_low = EventDiscovery._compute_conditional_ic(low, feat, "fwd_ret_5d")

        high = feat_data.filter(pl.col(feat) > q75)
        ic_high = EventDiscovery._compute_conditional_ic(high, feat, "fwd_ret_5d")

        mid = feat_data.filter(
            (pl.col(feat) >= q25) & (pl.col(feat) <= q75)
        )
        ic_mid = EventDiscovery._compute_conditional_ic(mid, feat, "fwd_ret_5d")

        for region, ic_val, threshold_label in [
            ("low", ic_low, f"<{q25:.2f}"),
            ("mid", ic_mid, f"[{q25:.2f},{q75:.2f}]"),
            ("high", ic_high, f">{q75:.2f}"),
        ]:
            if abs(ic_val[0]) > IC_THRESHOLD and ic_val[2] >= MIN_SUPPORT:
                base_ic = (
                    significant.filter(pl.col("feature") == feat).select("ic").item()
                    or 0
                )
                lift = abs(ic_val[0]) / (abs(base_ic) + 1e-8)

                pattern_results.append({
                    "feature": feat,
                    "region": region,
                    "threshold": threshold_label,
                    "ic": ic_val[0],
                    "stability": ic_val[1],
                    "support": ic_val[2],
                    "lift": round(lift, 4),
                    "direction": "bull" if ic_val[0] > 0 else "bear",
                })

    if not pattern_results:
        return pl.DataFrame()

    patterns = pl.DataFrame(pattern_results)
    patterns = patterns.sort("ic", descending=True)

    print(f"    条件模式: {patterns.height}")
    for row in patterns.head(15).iter_rows(named=True):
        print(f"      {row['feature']:40s} {row['region']:5s} {row['threshold']:20s} "
              f"IC={row['ic']:+.4f} stab={row['stability']:.2f} "
              f"sup={row['support']:4d} lift={row['lift']:.2f} {row['direction']}")

    return patterns


def discover_events_for_horizon(traj_df: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """对指定周期发现轨迹事件

    Returns:
        [feature, region, q25, q75, ic, stability, support, lift, direction, horizon]
    """
    print(f"\n  === T+{horizon} ===")

    trajectory_df = traj_df.select(
        ["date", "code"] + [c for c in traj_df.columns if c.startswith("trj_")]
    )
    print(f"  轨迹特征: {len(trajectory_df.columns) - 2} 个")

    cs_df = traj_df.select(["date", "code", f"fwd_ret_{horizon}d"]).rename(
        {f"fwd_ret_{horizon}d": "fwd_ret_5d"}
    ).with_columns(
        pl.col("fwd_ret_5d").alias("fwd_ret_1d")
    )
    print(f"  样本: {len(cs_df)} 行 (fwd_ret_5d renamed from fwd_ret_{horizon}d)")

    print(f"  Stage 1: Label对齐...")
    labeled = EventDiscovery._align_labels(cs_df, trajectory_df)
    if labeled.is_empty():
        print(f"  无标注数据!")
        return pl.DataFrame()
    del cs_df, trajectory_df
    gc.collect()

    print(f"  Stage 2: 轨迹IC计算...")
    trajectory_ic = EventDiscovery._compute_trajectory_ic(labeled)
    if trajectory_ic.is_empty():
        print(f"  无显著IC特征!")
        return pl.DataFrame()
    print(f"  显著IC特征: {len(trajectory_ic)}")

    print(f"  Stage 3: 模式发现 (分位数离散化 + 条件IC, fixed)...")
    patterns = _discover_patterns_fixed(labeled, trajectory_ic)
    if patterns.is_empty():
        print(f"  无有效模式!")
        return pl.DataFrame()
    print(f"  条件模式: {len(patterns)}")

    print(f"  计算精确 q25/q75...")
    event_rows = []
    for row in patterns.iter_rows(named=True):
        feat = row["feature"]
        if feat not in labeled.columns:
            continue

        feat_data = labeled.select(feat).filter(
            pl.col(feat).is_not_null() & pl.col(feat).is_finite()
        )
        if feat_data.height < 100:
            continue

        q25 = feat_data.select(pl.col(feat).quantile(0.25)).item()
        q75 = feat_data.select(pl.col(feat).quantile(0.75)).item()

        if q25 is None or q75 is None or q25 >= q75:
            continue

        event_rows.append({
            "feature": feat,
            "region": row["region"],
            "q25": float(q25),
            "q75": float(q75),
            "ic": row["ic"],
            "stability": row["stability"],
            "support": row["support"],
            "lift": row["lift"],
            "direction": row["direction"],
            "horizon": horizon,
        })

    del labeled, trajectory_ic, patterns
    gc.collect()

    if not event_rows:
        return pl.DataFrame()

    events = pl.DataFrame(event_rows)
    events = events.filter(pl.col("direction") == "bull").sort("ic", descending=True)
    print(f"  正向事件 (bull direction): {len(events)}")
    return events


def main():
    print("=" * 70)
    print(" 阶段11: 数据驱动事件发现 (T+2/T+3/T+4)")
    print("=" * 70)

    traj_df = pl.read_parquet(str(BEAR_DIR / "traj_features_train.parquet"))
    print(f"轨迹特征: {len(traj_df)} 行, {len(traj_df.columns)} 列")

    all_events = []
    for h in HORIZONS:
        events = discover_events_for_horizon(traj_df, h)
        if events.is_empty():
            print(f"  T+{h}: 无事件!")
            continue

        output_path = BEAR_DIR / f"traj_events_T{h}.parquet"
        events.write_parquet(str(output_path))
        print(f"  T+{h}: {len(events)} 事件 → {output_path.name}")

        print(f"  TOP 10 by IC:")
        for row in events.head(10).iter_rows(named=True):
            print(f"    {row['feature']:45s} {row['region']:5s} "
                  f"IC={row['ic']:+.4f} stab={row['stability']:.2f} "
                  f"sup={row['support']:4d} lift={row['lift']:.2f}")

        all_events.append(events)
        gc.collect()

    del traj_df
    gc.collect()

    print(f"\n{'='*70}")
    print(f" 事件发现汇总")
    print(f"{'='*70}")
    for h in HORIZONS:
        path = BEAR_DIR / f"traj_events_T{h}.parquet"
        if path.exists():
            ev = pl.read_parquet(str(path))
            print(f"  T+{h}: {len(ev)} 事件")
        else:
            print(f"  T+{h}: 无")


if __name__ == "__main__":
    main()
