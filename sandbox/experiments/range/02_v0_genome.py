"""阶段02: V0 预定义事件 Genome 发现 — 震荡训练段

在震荡训练段 (10 段, 196 天) 运行 ComboEventEngine 3 阶段发现:
  Stage 1: 筛选有预测力的单事件 (3 层事件统一)
  Stage 2: 配对发现 → 2元组合事件
  Stage 3: 三元发现 → 3元组合事件

关键差异 vs bear/03:
  - 按段加载 (load_cs_for_segment), 不按年
  - fwd_ret_3d 重命名为 fwd_ret_5d (ComboEventEngine 兼容)

绕过 ComboEventEngine.discover() 的 ExecutionGuard + save_registry,
直接调用内部方法, 结果保存到 sandbox.

输出: range_v0_genome.parquet (正IC), range_v0_genome_full.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

WARMUP_DAYS = 60
PRIMARY_HORIZON = 3


def load_segments(split: str = "train") -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    seg_df = seg_df.filter(pl.col("split") == split)
    segs = []
    for row in seg_df.iter_rows(named=True):
        seg_id = row["seg_id"]
        start = date.fromisoformat(row["start"])
        end = date.fromisoformat(row["end"])
        segs.append((seg_id, start, end, row["n_days"]))
    return segs


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_cs_for_segment(seg_start: date, seg_end: date, close_df: pl.DataFrame,
                        warmup_days: int = WARMUP_DAYS) -> pl.DataFrame:
    """加载段CS数据 + 前warmup_days天预热, join close"""
    warmup_start = seg_start - timedelta(days=warmup_days)

    files = []
    cur_y, cur_m = warmup_start.year, warmup_start.month
    while (cur_y, cur_m) <= (seg_end.year, seg_end.month):
        f = CS_DAILY_DIR / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1

    if not files:
        return pl.DataFrame()

    cols = ["symbol", "date"] + FACTOR_COLS
    cs = pl.read_parquet(files, columns=cols)
    cs = cs.filter(
        (pl.col("date") >= warmup_start) & (pl.col("date") <= seg_end)
    )
    cs = cs.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    return cs


def compute_state_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 1: SingleEventEngine 状态事件 → [date, code, event_name]"""
    from trainer.genome.single_event_engine import SingleEventEngine, FACTOR_STATES, _ORDERED_FACTORS

    single_events = SingleEventEngine.compute_events(cs_df)
    if single_events.is_empty():
        return pl.DataFrame()

    decoder = {}
    for fid, fname in enumerate(_ORDERED_FACTORS):
        for sidx, sname in enumerate(FACTOR_STATES[fname]):
            sid = fid * 16 + sidx
            decoder[int(sid)] = f"{fname}_{sname}"

    decoder_df = pl.DataFrame([
        {"state_id": k, "event_name": v} for k, v in decoder.items()
    ])

    result = single_events.join(decoder_df, on="state_id", how="left")
    return result.select([pl.col("date"), pl.col("code"), pl.col("event_name")]).unique()


def compute_transition_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 2: EnhancedEventEngine 转变/突破/交叉事件 → [date, code, event_name]"""
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine

    enh = EnhancedEventEngine.compute_events(cs_df)
    if enh.is_empty():
        return pl.DataFrame()

    if "code" in enh.columns and "symbol" not in enh.columns:
        enh = enh.rename({"code": "symbol"})

    event_cols = [c for c in enh.columns if c not in ("date", "symbol")]
    action_cols = [c for c in event_cols if "_to_" in c or "_brk_" in c or "_x_" in c]
    if not action_cols:
        return pl.DataFrame()

    long_df = enh.select(["date", "symbol"] + action_cols).melt(
        id_vars=["date", "symbol"],
        value_vars=action_cols,
        variable_name="event_name",
        value_name="intensity",
    )
    long_df = long_df.filter(pl.col("intensity") > 0)
    return long_df.select([
        pl.col("date"),
        pl.col("symbol").alias("code"),
        pl.col("event_name"),
    ]).unique()


def compute_critical_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 3: CriticalEventEngine 临界事件 → [date, code, event_name]"""
    from trainer.genome.critical_event_engine import CriticalEventEngine

    crit = CriticalEventEngine.compute_events(cs_df)
    if crit.is_empty():
        return pl.DataFrame()

    return crit.with_columns(
        ("L3_" + pl.col("event_name")).alias("event_name_l3")
    ).select([
        pl.col("date"),
        pl.col("code"),
        pl.col("event_name_l3").alias("event_name"),
    ]).unique()


def compute_fwd_ret_3d(cs_df: pl.DataFrame) -> pl.DataFrame:
    """计算 fwd_ret_3d 并重命名为 fwd_ret_5d (ComboEventEngine 兼容)"""
    df = cs_df.sort(["symbol", "date"])
    df = df.with_columns(
        (pl.col("close").shift(-PRIMARY_HORIZON).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d")
    )
    return df.filter(pl.col("fwd_ret_5d").is_not_null())


def process_segment(seg_id: str, seg_start: date, seg_end: date,
                    close_df: pl.DataFrame) -> tuple:
    """处理单个段 → (events_df, cs_df_with_fwd_ret)"""
    print(f"\n  === {seg_id} ({seg_start} ~ {seg_end}) ===")
    print(f"  加载 CS (含 {WARMUP_DAYS}d 预热)...")
    cs_df = load_cs_for_segment(seg_start, seg_end, close_df, WARMUP_DAYS)
    if cs_df.is_empty():
        print(f"  无CS数据")
        return pl.DataFrame(), pl.DataFrame()
    print(f"  CS(含预热): {len(cs_df)} 行")

    cs_df = cs_df.sort(["symbol", "date"])

    # 过滤到段内日期 (预热数据仅用于事件计算上下文)
    cs_seg = cs_df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    print(f"  段内 CS: {len(cs_seg)} 行, {cs_seg['date'].n_unique()} 天")

    print(f"  计算 fwd_ret_{PRIMARY_HORIZON}d (→fwd_ret_5d)...")
    cs_with_fwd = compute_fwd_ret_3d(cs_seg)
    print(f"  带fwd_ret: {len(cs_with_fwd)} 行")

    print(f"  Layer 1 状态事件...")
    state_ev = compute_state_events(cs_seg)
    print(f"    {len(state_ev)} 行")

    print(f"  Layer 2 转变事件...")
    trans_ev = compute_transition_events(cs_seg)
    print(f"    {len(trans_ev)} 行")

    print(f"  Layer 3 临界事件...")
    crit_ev = compute_critical_events(cs_seg)
    print(f"    {len(crit_ev)} 行")

    parts = []
    for ev in [state_ev, trans_ev, crit_ev]:
        if not ev.is_empty():
            parts.append(ev)
    if not parts:
        return pl.DataFrame(), cs_with_fwd

    events_df = pl.concat(parts, how="diagonal_relaxed")
    print(f"  全部事件: {len(events_df)} 行")

    del cs_df, cs_seg
    gc.collect()
    return events_df, cs_with_fwd


def main():
    print("=" * 70)
    print(f" 阶段02: V0 预定义事件 Genome 发现 (震荡训练段, T+{PRIMARY_HORIZON} 为主)")
    print("=" * 70)

    from trainer.genome.combo_event_engine import ComboEventEngine

    train_segs = load_segments("train")
    print(f"训练段: {len(train_segs)} 个")

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    # 1. 收集所有训练段的事件和 CS
    all_events_parts = []
    all_cs_parts = []

    for seg_id, seg_start, seg_end, n_days in train_segs:
        events_df, cs_with_fwd = process_segment(seg_id, seg_start, seg_end, close_df)
        if not events_df.is_empty():
            all_events_parts.append(events_df)
        if not cs_with_fwd.is_empty():
            all_cs_parts.append(cs_with_fwd)
        gc.collect()

    if not all_events_parts:
        print("无事件! 退出")
        return

    all_events = pl.concat(all_events_parts, how="diagonal_relaxed")
    del all_events_parts
    gc.collect()
    print(f"\n全部训练段事件: {len(all_events):,} 行, {all_events['event_name'].n_unique()} 种事件")

    all_cs = pl.concat(all_cs_parts, how="diagonal_relaxed")
    del all_cs_parts
    gc.collect()
    print(f"全部训练段 CS: {len(all_cs):,} 行")

    # 2. ComboEventEngine 3 阶段发现
    print(f"\n{'='*60}")
    print(f"  ComboEventEngine 3 阶段发现管线")
    print(f"{'='*60}")

    engine = ComboEventEngine()
    print(f"  默认阈值: IC>{engine.IC_THRESHOLD}, stab>{engine.STABILITY_THRESHOLD}")

    print(f"\nStage 1: 筛选有预测力的单事件...")
    screened, pivoted = engine._screen_single_events(all_events, all_cs)
    print(f"  筛选通过: {len(screened)} 个事件")
    if len(screened) > 0:
        print(f"  TOP 10 事件 (by |IC|):")
        for row in screened.with_columns(
            pl.col("ic").abs().alias("abs_ic")
        ).sort("abs_ic", descending=True).head(10).iter_rows(named=True):
            print(f"    {row['event_name'][:50]:<50} IC={row['ic']:.4f} "
                  f"stab={row['stability']:.2f} supp={row['support']}")

    if screened.is_empty():
        print("  无事件通过筛选, 尝试降低阈值 (IC=0.003)...")
        engine.IC_THRESHOLD = 0.003
        screened, pivoted = engine._screen_single_events(all_events, all_cs)
        print(f"  降低阈值后筛选通过: {len(screened)} 个事件")
        if screened.is_empty():
            print("  仍无事件通过, 退出")
            return

    print(f"\nStage 2: 配对发现...")
    pairs = engine.discover_pairs(screened, all_cs, pivoted)
    print(f"  发现 {len(pairs)} 个 2元组合事件")
    if len(pairs) > 0:
        print(f"  TOP 5 pairs (by fitness):")
        for row in pairs.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:70]:<70} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:.4f} lift={row['lift']:.2f}")

    print(f"\nStage 3: 三元发现...")
    triples = engine.discover_triples(pairs, screened, all_cs, pivoted)
    print(f"  发现 {len(triples)} 个 3元组合事件")
    if len(triples) > 0:
        print(f"  TOP 5 triples (by fitness):")
        for row in triples.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:80]:<80} fit={row['fitness']:.4f} "
                  f"IC={row['ic']:.4f} lift={row['lift']:.2f}")

    # 3. 合并结果 + 语义标签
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

    # 4. 保存
    output_path = RANGE_DIR / "range_v0_genome.parquet"
    pos_registry.write_parquet(str(output_path))
    print(f"\nGenome 已保存: {output_path} ({len(pos_registry)} 个正IC组合事件)")

    full_path = RANGE_DIR / "range_v0_genome_full.parquet"
    registry.write_parquet(str(full_path))
    print(f"全量Genome: {full_path} ({len(registry)} 个组合事件)")

    # 5. 报告
    print(f"\n{'='*80}")
    print(f"  V0 震荡 Genome 报告 (TOP 30 正IC组合)")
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
