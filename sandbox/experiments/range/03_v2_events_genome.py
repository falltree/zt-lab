"""阶段03: V2 状态改变事件 + Genome 发现 — 震荡训练段

从 range_traj_features_train.parquet 生成 5 类 boolean 状态改变事件,
对 T+2/T+3/T+4/T+5 各做 IC 筛选, 然后用 T+3 为主发现周期运行 ComboEventEngine.

关键复用 (importlib 加载 bear/16):
  - compute_state_change_events(traj_df) → (events_df, event_meta)
  - compute_event_ic(events_df, event_meta, fwd_ret_col) → ic_df
  - _compute_boolean_ic(df, event_col, ret_col) → (ic, stab, supp, lift)

输出:
  range_v2_events_T{2,3,4,5}.parquet  — 各周期通过筛选的 bull 事件
  range_v2_genome.parquet             — T+3 主发现的正IC组合事件
  range_v2_genome_full.parquet        — 全量组合事件
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import importlib.util
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"

HORIZONS = [2, 3, 4, 5]
PRIMARY_HORIZON = 3


def load_bear16_module():
    """importlib 加载 bear/16_state_change_events.py"""
    spec = importlib.util.spec_from_file_location(
        "bear16_state_change_events",
        str(BEAR_DIR / "16_state_change_events.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trigger_events_directly(events_df: pl.DataFrame,
                            selected_event_names: list) -> pl.DataFrame:
    """V2: boolean 事件列已存在, 直接 melt 为 [date, code, event_name]"""
    available = [c for c in events_df.columns if c in selected_event_names]
    print(f"  通过筛选的事件列: {len(available)} / {len(selected_event_names)}")

    if not available:
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "event_name": pl.Utf8})

    long_df = events_df.select(["date", "code"] + available).melt(
        id_vars=["date", "code"],
        value_vars=available,
        variable_name="event_name",
        value_name="triggered",
    )
    long_df = long_df.filter(pl.col("triggered"))
    long_df = long_df.select(["date", "code", "event_name"]).unique()
    return long_df


def main():
    print("=" * 70)
    print(f" 阶段03: V2 状态改变事件 + Genome 发现 (震荡训练段, T+{PRIMARY_HORIZON} 为主)")
    print("=" * 70)

    # 1. 加载 bear 16 模块
    print(f"\n加载 bear/16 模块 (importlib)...")
    bear16 = load_bear16_module()
    compute_state_change_events = bear16.compute_state_change_events
    compute_event_ic = bear16.compute_event_ic
    print(f"  OK")

    # 2. 加载轨迹特征
    traj_path = RANGE_DIR / "range_traj_features_train.parquet"
    print(f"\n加载轨迹特征: {traj_path.name}")
    traj_df = pl.read_parquet(str(traj_path))
    print(f"  轨迹特征: {len(traj_df):,} 行, {len(traj_df.columns)} 列")
    print(f"  日期范围: {traj_df['date'].min()} ~ {traj_df['date'].max()}")

    # 3. 计算 boolean 事件列
    print(f"\n计算 5 类状态改变事件...")
    events_df, event_meta = compute_state_change_events(traj_df)
    print(f"  事件 DataFrame: {len(events_df):,} 行 × {len(events_df.columns)} 列")

    # 4. 预加载 fwd_ret 列
    print(f"\n加载 fwd_ret 列...")
    fwd_ret_df = pl.read_parquet(
        str(traj_path),
        columns=["date", "code"] + [f"fwd_ret_{h}d" for h in HORIZONS],
    )
    print(f"  fwd_ret: {len(fwd_ret_df):,} 行")

    del traj_df
    gc.collect()

    # 5. 对每个 horizon 做 IC 筛选
    screened_events_by_h = {}
    for h in HORIZONS:
        print(f"\n{'='*60}")
        print(f"  Horizon T+{h}")
        print(f"{'='*60}")

        fwd_col = f"fwd_ret_{h}d"
        events_with_ret = events_df.join(
            fwd_ret_df.select(["date", "code", fwd_col]),
            on=["date", "code"], how="inner",
        )
        print(f"  join 后: {len(events_with_ret):,} 行 (含 {fwd_col})")

        ic_df = compute_event_ic(events_with_ret, event_meta, fwd_col)
        del events_with_ret
        gc.collect()

        if ic_df.is_empty():
            print(f"  无事件通过筛选")
            continue

        ic_df = ic_df.with_columns(pl.lit(h).alias("horizon"))
        bull_events = ic_df.filter(pl.col("direction") == "bull")
        print(f"  通过筛选: {len(ic_df)} (bull: {len(bull_events)}, bear: {len(ic_df) - len(bull_events)})")

        if not bull_events.is_empty():
            print(f"  TOP 10 bull 事件:")
            for row in bull_events.head(10).iter_rows(named=True):
                print(f"    {row['event_name']:50s} type={row['event_type']:15s} "
                      f"IC={row['ic']:+.4f} stab={row['stability']:.2f} "
                      f"sup={row['support']:4d} lift={row['lift']:.3f}")

            type_dist = bull_events.group_by("event_type").agg(
                pl.len().alias("count"),
                pl.col("ic").mean().alias("avg_ic"),
            ).sort("count", descending=True)
            print(f"  bull 事件类型分布:")
            for row in type_dist.iter_rows(named=True):
                print(f"    {row['event_type']:15s} count={row['count']:3d} avg_ic={row['avg_ic']:+.4f}")

        output_path = RANGE_DIR / f"range_v2_events_T{h}.parquet"
        bull_events.write_parquet(str(output_path))
        print(f"  已保存: {output_path.name} ({len(bull_events)} 事件)")
        screened_events_by_h[h] = bull_events

        gc.collect()

    # 6. T+3 主发现: ComboEventEngine
    print(f"\n{'='*60}")
    print(f"  T+{PRIMARY_HORIZON} 主发现: ComboEventEngine 3 阶段管线")
    print(f"{'='*60}")

    if PRIMARY_HORIZON not in screened_events_by_h:
        print(f"  T+{PRIMARY_HORIZON} 无通过筛选的事件, 无法发现组合事件")
        return

    selected_events = screened_events_by_h[PRIMARY_HORIZON]
    selected_event_names = selected_events["event_name"].to_list()
    print(f"  T+{PRIMARY_HORIZON} 通过筛选事件: {len(selected_event_names)}")

    if not selected_event_names:
        print(f"  无事件, 退出")
        return

    # 触发事件 (melt 为长表)
    print(f"\n触发 boolean 事件 (melt)...")
    all_events_df = trigger_events_directly(events_df, selected_event_names)
    print(f"  触发事件: {len(all_events_df):,} 行, {all_events_df['event_name'].n_unique()} 种事件")

    del events_df
    gc.collect()

    if all_events_df.is_empty():
        print("  无触发事件! 退出")
        return

    # 准备 cs_df: 重命名 fwd_ret_3d → fwd_ret_5d
    print(f"\n准备 CS 数据 (fwd_ret_{PRIMARY_HORIZON}d → fwd_ret_5d)...")
    cs_df = pl.read_parquet(
        str(traj_path),
        columns=["code", "date", f"fwd_ret_{PRIMARY_HORIZON}d"],
    )
    cs_df = cs_df.rename({f"fwd_ret_{PRIMARY_HORIZON}d": "fwd_ret_5d"})
    cs_df = cs_df.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"  CS: {len(cs_df):,} 行 (有效 fwd_ret_5d)")

    # ComboEventEngine 3 阶段发现
    from trainer.genome.combo_event_engine import ComboEventEngine

    engine = ComboEventEngine()
    engine.IC_THRESHOLD = 0.005
    engine.STABILITY_THRESHOLD = 0.45
    print(f"  阈值: IC>{engine.IC_THRESHOLD}, stab>{engine.STABILITY_THRESHOLD}")

    print(f"\nStage 1: 筛选有预测力的单事件...")
    screened, pivoted = engine._screen_single_events(all_events_df, cs_df)
    print(f"  筛选通过: {len(screened)} 个事件")
    if len(screened) > 0:
        print(f"  TOP 10 事件 (by |IC|):")
        for row in screened.with_columns(
            pl.col("ic").abs().alias("abs_ic")
        ).sort("abs_ic", descending=True).head(10).iter_rows(named=True):
            print(f"    {row['event_name'][:50]:<50} IC={row['ic']:.4f} "
                  f"stab={row['stability']:.2f} supp={row['support']}")

    if screened.is_empty():
        print("  无事件通过筛选, 无法发现组合事件")
        return

    print(f"\nStage 2: 配对发现...")
    pairs = engine.discover_pairs(screened, cs_df, pivoted)
    print(f"  发现 {len(pairs)} 个 2元组合事件")
    if len(pairs) > 0:
        print(f"  TOP 5 pairs (by fitness):")
        for row in pairs.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:70]:<70} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:.4f} lift={row['lift']:.2f}")

    print(f"\nStage 3: 三元发现...")
    triples = engine.discover_triples(pairs, screened, cs_df, pivoted)
    print(f"  发现 {len(triples)} 个 3元组合事件")
    if len(triples) > 0:
        print(f"  TOP 5 triples (by fitness):")
        for row in triples.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:80]:<80} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:.4f} lift={row['lift']:.2f}")

    # 合并结果
    print(f"\n合并结果 + 语义标签...")
    registry_parts = []
    if not pairs.is_empty():
        registry_parts.append(pairs)
    if not triples.is_empty():
        registry_parts.append(triples)

    if not registry_parts:
        print("无组合事件发现!")
        return

    registry = pl.concat(registry_parts, how="diagonal_relaxed")
    registry = engine._assign_semantic_labels(registry)
    registry = engine._assign_combo_ids(registry, start_from=1)

    pos_registry = registry.filter(pl.col("ic") > 0).sort("fitness", descending=True)
    print(f"\n全部组合事件: {len(registry)}")
    print(f"正IC组合事件 (ic>0): {len(pos_registry)}")

    # 保存
    output_path = RANGE_DIR / "range_v2_genome.parquet"
    pos_registry.write_parquet(str(output_path))
    print(f"\nGenome 已保存: {output_path} ({len(pos_registry)} 个正IC组合事件)")

    full_path = RANGE_DIR / "range_v2_genome_full.parquet"
    registry.write_parquet(str(full_path))
    print(f"全量Genome: {full_path} ({len(registry)} 个组合事件)")

    # 报告
    print(f"\n{'='*80}")
    print(f"  V2 震荡 Genome 报告 (TOP 30 正IC组合)")
    print(f"{'='*80}")
    print(f"{'combo_id':<10} {'event_signature':<70} {'ic':>8} {'stab':>6} "
          f"{'lift':>6} {'fit':>8} {'n':>4}")
    print("-" * 120)
    for row in pos_registry.head(30).iter_rows(named=True):
        print(f"{row['combo_event_id']:<10} {row['event_signature'][:69]:<70} "
              f"{row['ic']:>8.4f} {row['stability']:>6.2f} {row['lift']:>6.2f} "
              f"{row['fitness']:>8.4f} {row['n_events']:>4}")

    print(f"\n语义标签分布:")
    if "semantic_label" in pos_registry.columns:
        for row in pos_registry.group_by("semantic_label").agg(
            pl.len().alias("n")
        ).sort("n", descending=True).iter_rows(named=True):
            print(f"  {row['semantic_label'][:55]:<55} {row['n']}")


if __name__ == "__main__":
    main()
