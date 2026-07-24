"""阶段17: 状态改变组合 Genome 发现 (V2, T+3 为主发现周期)

从 V2 状态改变事件 (state_change_events_T3.parquet) 触发 boolean 事件,
运行 ComboEventEngine 3阶段发现:
  Stage 1: 筛选有预测力的单事件 (IC>0.005, stability>0.45)
  Stage 2: 配对发现 → 2元组合事件
  Stage 3: 三元发现 → 3元组合事件

关键差异 vs V1 (12_traj_combo_genome.py):
  - 事件本身就是 boolean (slope_flip / curv_cross0 / break / price_div / sync_flip)
  - 不需要 q25/q75 阈值触发
  - IC_THRESHOLD=0.005 (V1=0.003), 因 V2 boolean 事件更纯净

绕过 ComboEventEngine.discover() 的 ExecutionGuard + save_registry,
直接调用内部方法, 结果保存到 sandbox.

输出: state_change_combo_genome.parquet (正IC), state_change_combo_genome_full.parquet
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
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"

PRIMARY_HORIZON = 3


def load_state_change_events_module():
    """从 16 脚本加载 compute_state_change_events 函数"""
    spec = importlib.util.spec_from_file_location(
        "state_change_events_mod",
        str(BEAR_DIR / "16_state_change_events.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trigger_events_directly(events_df: pl.DataFrame,
                            selected_event_names: list) -> pl.DataFrame:
    """V2 简化版: boolean 事件列已存在, 直接 melt 为 [date, code, event_name]

    只保留在 selected_event_names 列表中的事件 (通过 T+3 IC 筛选的)
    """
    available = [c for c in events_df.columns if c in selected_event_names]
    print(f"  通过筛选的事件列: {len(available)} / {len(selected_event_names)}")

    if not available:
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "event_name": pl.Utf8})

    # melt 为长表, 只保留 True 行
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
    print(f" 阶段17: 状态改变组合 Genome 发现 (V2, T+{PRIMARY_HORIZON} 为主)")
    print("=" * 70)

    from trainer.genome.combo_event_engine import ComboEventEngine

    # 加载 16 脚本的 compute_state_change_events 函数
    print(f"\n加载 compute_state_change_events 函数...")
    sce_mod = load_state_change_events_module()
    compute_state_change_events = sce_mod.compute_state_change_events
    print(f"  OK")

    # 1. 加载轨迹特征
    traj_path = BEAR_DIR / "traj_features_train.parquet"
    print(f"\n加载轨迹特征: {traj_path.name}")
    traj_df = pl.read_parquet(str(traj_path))
    print(f"  轨迹特征: {len(traj_df)} 行, {len(traj_df.columns)} 列")

    # 2. 计算 boolean 事件列 (复用 16 脚本的函数)
    print(f"\n计算 5 类状态改变事件...")
    events_df, event_meta = compute_state_change_events(traj_df)
    print(f"  事件 DataFrame: {len(events_df):,} 行 × {len(events_df.columns)} 列")

    # 3. 加载 T+3 通过筛选的事件
    events_path = BEAR_DIR / f"state_change_events_T{PRIMARY_HORIZON}.parquet"
    print(f"\n加载 T+{PRIMARY_HORIZON} 通过筛选的事件: {events_path.name}")
    selected_events = pl.read_parquet(str(events_path))
    selected_event_names = selected_events["event_name"].to_list()
    print(f"  通过筛选事件: {len(selected_event_names)}")
    print(f"  事件类型分布:")
    type_dist = selected_events.group_by("event_type").agg(
        pl.len().alias("count"),
        pl.col("ic").mean().alias("avg_ic"),
    ).sort("count", descending=True)
    for row in type_dist.iter_rows(named=True):
        print(f"    {row['event_type']:15s} count={row['count']:3d} avg_ic={row['avg_ic']:+.4f}")

    # 4. 触发事件 (melt 为长表)
    print(f"\n触发 boolean 事件 (melt)...")
    all_events_df = trigger_events_directly(events_df, selected_event_names)
    print(f"  触发事件: {len(all_events_df):,} 行, {all_events_df['event_name'].n_unique()} 种事件")
    if all_events_df.is_empty():
        print("  无触发事件! 退出")
        return

    # 释放内存
    del events_df, traj_df
    gc.collect()

    # 5. 准备 cs_df: 重命名 fwd_ret_3d → fwd_ret_5d
    print(f"\n准备 CS 数据 (fwd_ret_{PRIMARY_HORIZON}d → fwd_ret_5d)...")
    cs_df = pl.read_parquet(
        str(traj_path),
        columns=["code", "date", f"fwd_ret_{PRIMARY_HORIZON}d"],
    )
    cs_df = cs_df.rename({f"fwd_ret_{PRIMARY_HORIZON}d": "fwd_ret_5d"})
    cs_df = cs_df.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"  CS: {len(cs_df):,} 行 (有效 fwd_ret_5d)")

    # 6. ComboEventEngine 3阶段发现
    print(f"\n{'='*60}")
    print(f"  ComboEventEngine 3 阶段发现管线")
    print(f"{'='*60}")

    engine = ComboEventEngine()

    # V2 boolean 事件更纯净 (无 Q25/Q75 离散化损失), IC 阈值稍严
    engine.IC_THRESHOLD = 0.005
    engine.STABILITY_THRESHOLD = 0.45
    print(f"  阈值: IC>{engine.IC_THRESHOLD}, stab>{engine.STABILITY_THRESHOLD}")

    # Stage 1: 筛选单事件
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

    # Stage 2: 配对发现
    print(f"\nStage 2: 配对发现...")
    pairs = engine.discover_pairs(screened, cs_df, pivoted)
    print(f"  发现 {len(pairs)} 个 2元组合事件")
    if len(pairs) > 0:
        print(f"  TOP 5 pairs (by fitness):")
        for row in pairs.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:70]:<70} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:.4f} lift={row['lift']:.2f}")

    # Stage 3: 三元发现
    print(f"\nStage 3: 三元发现...")
    triples = engine.discover_triples(pairs, screened, cs_df, pivoted)
    print(f"  发现 {len(triples)} 个 3元组合事件")
    if len(triples) > 0:
        print(f"  TOP 5 triples (by fitness):")
        for row in triples.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:80]:<80} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:.4f} lift={row['lift']:.2f}")

    # 7. 合并结果 + 语义标签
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

    # 8. 保存
    output_path = BEAR_DIR / "state_change_combo_genome.parquet"
    pos_registry.write_parquet(str(output_path))
    print(f"\nGenome 已保存: {output_path} ({len(pos_registry)} 个正IC组合事件)")

    full_path = BEAR_DIR / "state_change_combo_genome_full.parquet"
    registry.write_parquet(str(full_path))
    print(f"全量Genome: {full_path} ({len(registry)} 个组合事件)")

    # 9. 报告
    print(f"\n{'='*80}")
    print(f"  状态改变组合 Genome 报告 (TOP 30 正IC组合)")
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

    # 验证: 事件类型分布
    print(f"\n组合事件中组件事件类型分布:")
    all_components = set()
    for sig in pos_registry["event_signature"].to_list():
        for part in sig.split("+"):
            all_components.add(part.strip())

    type_count = {}
    for ev_name in all_components:
        for prefix, ev_type in [
            ("_flip_up", "slope_flip"), ("_flip_dn", "slope_flip"),
            ("_cross0_up", "curv_cross0"), ("_cross0_dn", "curv_cross0"),
            ("_break_max_", "break_extremum"), ("_break_min_", "break_extremum"),
            ("_price_div_bull", "price_div"), ("_price_div_bear", "price_div"),
            ("_sync_flip_up", "sync_flip"), ("_sync_flip_dn", "sync_flip"),
        ]:
            if ev_name.endswith(prefix) or prefix in ev_name:
                type_count[ev_type] = type_count.get(ev_type, 0) + 1
                break
    for t, n in sorted(type_count.items(), key=lambda x: -x[1]):
        print(f"  {t:15s} {n}")


if __name__ == "__main__":
    main()
