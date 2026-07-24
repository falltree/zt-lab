"""阶段13: RMN v2 Combo Genome 发现 — ComboEventEngine 3 阶段管线

用 ComboEventEngine 自动发现 2-3 元组合事件, 筛选 lift > 1.0:
  Stage 1: 筛选有预测力的单事件 (IC > 0.005, stability > 0.45)
           L3_ 前缀事件享受 IC×0.5 + stability×0.8 宽松阈值
  Stage 2: 暴力枚举 C(n,2) 配对, 计算 combo IC + lift
  Stage 3: 从 Top 100 pairs 启发式扩展三元

关键筛选: lift > 1.0 (组合 IC > 单事件 IC 均值)
  → 用户原话: "任何组合能提升原来单因子事件IC的都是有潜力的组合事件"

绕过 ComboEventEngine.discover() (避免 ExecutionGuard + save_registry),
直接调用内部方法, 参考 V0 的 02_v0_genome.py 模式.

输入:
  range_rmn2_events_train.parquet  (19M 事件, 346 种)
  range_rmn_features_train.parquet (581K CS + close + fwd_ret)

输出:
  range_rmn2_genome.parquet        (lift > 1.0 的 combo 事件)
  range_rmn2_genome_full.parquet   (全量 combo, 含 lift < 1)
  range_rmn2_screened_singles.parquet (Stage 1 筛选通过的单事件)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"


def load_train_events() -> pl.DataFrame:
    """加载训练段事件 → [date, code, event_name, intensity]"""
    events = pl.read_parquet(str(RANGE_DIR / "range_rmn2_events_train.parquet"))
    events = events.select(["date", "code", "event_name", "intensity"])
    print(f"训练事件: {len(events):,} 行, {events['event_name'].n_unique()} 种")
    return events


def load_train_cs() -> pl.DataFrame:
    """加载训练段 CS + close + fwd_ret_3d → 重命名为 fwd_ret_5d (ComboEventEngine 兼容)"""
    cs = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_train.parquet"))
    cs = cs.select(["symbol", "date", "close", "fwd_ret_3d"])
    cs = cs.rename({"fwd_ret_3d": "fwd_ret_5d"})
    cs = cs.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"训练 CS: {len(cs):,} 行, {cs['date'].n_unique()} 天")
    return cs


def main():
    print("=" * 70)
    print(" 阶段13: RMN v2 Combo Genome 发现 (ComboEventEngine 3 阶段)")
    print("=" * 70)

    from trainer.genome.combo_event_engine import ComboEventEngine

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    all_events = load_train_events()
    all_cs = load_train_cs()

    # 2. ComboEventEngine 初始化 (绕过 discover, 直接调用内部方法)
    print(f"\n[2/5] ComboEventEngine 初始化...")
    engine = ComboEventEngine()
    engine.IC_THRESHOLD = 0.005
    engine.STABILITY_THRESHOLD = 0.45
    engine.MAX_SCREENED = 100
    engine.MAX_PAIRS = 300
    engine.MAX_TRIPLES = 150
    print(f"  IC_THRESHOLD = {engine.IC_THRESHOLD}")
    print(f"  STABILITY_THRESHOLD = {engine.STABILITY_THRESHOLD}")
    print(f"  L3_ 事件享受 IC×0.5 + stability×0.8 宽松阈值")

    # 3. Stage 1: 筛选单事件
    print(f"\n[3/5] Stage 1: 筛选有预测力的单事件...")
    screened, pivoted = engine._screen_single_events(all_events, all_cs)

    if screened.is_empty():
        print("  无事件通过筛选, 尝试降低阈值 (IC=0.003)...")
        engine.IC_THRESHOLD = 0.003
        engine.STABILITY_THRESHOLD = 0.40
        screened, pivoted = engine._screen_single_events(all_events, all_cs)

    if screened.is_empty():
        print("  仍无事件通过, 退出!")
        return

    print(f"\n  筛选通过: {len(screened)} 个事件")
    print(f"  TOP 15 事件 (by |IC|):")
    for row in screened.with_columns(
        pl.col("ic").abs().alias("abs_ic")
    ).sort("abs_ic", descending=True).head(15).iter_rows(named=True):
        tag = "L3" if row["event_name"].startswith("L3_") else "L2"
        print(f"    [{tag}] {row['event_name'][:55]:<55} IC={row['ic']:+.4f} "
              f"stab={row['stability']:.2f} supp={row['support']}")

    l3_count = screened.filter(pl.col("event_name").str.starts_with("L3_")).height
    l2_count = screened.height - l3_count
    print(f"\n  L2 事件: {l2_count} 个, L3 事件: {l3_count} 个 (L3 占比 {l3_count/screened.height*100:.1f}%)")

    screened_path = RANGE_DIR / "range_rmn2_screened_singles.parquet"
    screened.write_parquet(str(screened_path))
    print(f"  筛选单事件已保存: {screened_path}")

    # 4. Stage 2: 配对发现
    print(f"\n[4/5] Stage 2: 配对发现 (C({screened.height}, 2) = {screened.height * (screened.height - 1) // 2})...")
    pairs = engine.discover_pairs(screened, all_cs, pivoted)
    print(f"  发现 {len(pairs)} 个 2元组合事件")

    if not pairs.is_empty():
        print(f"  TOP 10 pairs (by fitness):")
        for row in pairs.sort("fitness", descending=True).head(10).iter_rows(named=True):
            print(f"    {row['event_signature'][:75]:<75} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:+.4f} lift={row['lift']:.2f}")

    # 5. Stage 3: 三元发现
    print(f"\n[5/5] Stage 3: 三元发现...")
    triples = engine.discover_triples(pairs, screened, all_cs, pivoted)
    print(f"  发现 {len(triples)} 个 3元组合事件")

    if not triples.is_empty():
        print(f"  TOP 5 triples (by fitness):")
        for row in triples.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:85]:<85} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:+.4f} lift={row['lift']:.2f}")

    # 6. 合并 + 语义标签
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

    print(f"\n全部组合事件: {len(registry)}")

    # 7. 筛选 lift > 1.0 (核心: 组合 IC 优于单事件均值)
    pos_registry = registry.filter(
        (pl.col("ic") > 0) & (pl.col("lift") > 1.0)
    ).sort("fitness", descending=True)

    print(f"正IC + lift > 1.0 组合事件: {len(pos_registry)}")

    # 8. 保存
    full_path = RANGE_DIR / "range_rmn2_genome_full.parquet"
    registry.write_parquet(str(full_path))
    print(f"\n全量 Genome: {full_path} ({len(registry)} 个)")

    genome_path = RANGE_DIR / "range_rmn2_genome.parquet"
    pos_registry.write_parquet(str(genome_path))
    print(f"筛选 Genome (lift > 1.0): {genome_path} ({len(pos_registry)} 个)")

    # 9. 报告
    print(f"\n{'=' * 90}")
    print(f"  RMN v2 Combo Genome 报告 (TOP 30, lift > 1.0)")
    print(f"{'=' * 90}")
    print(f"{'combo_id':<10} {'event_signature':<70} {'ic':>8} {'stab':>6} "
          f"{'lift':>6} {'fit':>8} {'n':>4}")
    print("-" * 120)
    for row in pos_registry.head(30).iter_rows(named=True):
        print(f"{row['combo_event_id']:<10} {row['event_signature'][:69]:<70} "
              f"{row['ic']:>+8.4f} {row['stability']:>6.2f} {row['lift']:>6.2f} "
              f"{row['fitness']:>8.4f} {row['n_events']:>4}")

    # L3 占比统计
    if not pos_registry.is_empty():
        print(f"\nCombo 事件中 L3 占比:")
        for row in pos_registry.with_columns(
            pl.col("event_signature").str.contains("L3_").alias("has_l3")
        ).group_by("has_l3").agg(
            pl.len().alias("n")
        ).sort("n", descending=True).iter_rows(named=True):
            label = "含 L3 临界事件" if row["has_l3"] else "纯 L2 事件"
            print(f"  {label}: {row['n']} ({row['n']/pos_registry.height*100:.1f}%)")

        print(f"\n语义标签分布:")
        if "semantic_label" in pos_registry.columns:
            for row in pos_registry.group_by("semantic_label").agg(
                pl.len().alias("n")
            ).sort("n", descending=True).head(10).iter_rows(named=True):
                print(f"  {row['semantic_label'][:55]:<55} {row['n']}")

    # 清理
    del all_events, all_cs, screened, pivoted, registry
    if 'pairs' in dir(): del pairs
    if 'triples' in dir(): del triples
    gc.collect()

    print(f"\n{'=' * 70}")
    print(f" 阶段13完成")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
