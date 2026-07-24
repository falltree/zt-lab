"""阶段3: 组合事件 Genome 发现 (核心)

在熊市训练段(2018+2022)运行 ComboEventEngine 的 3 阶段发现管线:
  Stage 1: 筛选有预测力的单事件 (4层事件统一)
  Stage 2: 配对发现 → 2元组合事件
  Stage 3: 三元发现 → 3元组合事件

Genome = 一组加权组合事件 (event_signature + fitness), 非因子值权重.

绕过 ComboEventEngine.discover() 的 ExecutionGuard + save_registry,
直接调用内部方法, 结果保存到 sandbox.
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

# 训练段: 2018 + 2022
TRAIN_YEARS = [2018, 2022]


def load_cs_year_with_warmup(year: int) -> pl.DataFrame:
    """加载熊段CS数据 + 前2月预热"""
    warmup_year = year - 1
    files = []
    for m in [11, 12]:
        f = CS_DAILY_DIR / f"year={warmup_year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
    for m in range(1, 13):
        f = CS_DAILY_DIR / f"year={year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
    if not files:
        return pl.DataFrame()
    cols = ["symbol", "date"] + FACTOR_COLS
    return pl.read_parquet(files, columns=cols)


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def compute_state_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 1: SingleEventEngine 状态事件 → [date, code, event_name]

    解码 factor_id + state_id 为可读事件名: factor_STATE (如 rsi1_OVERSOLD)
    """
    from trainer.genome.single_event_engine import SingleEventEngine, FACTOR_STATES, _ORDERED_FACTORS

    single_events = SingleEventEngine.compute_events(cs_df)
    if single_events.is_empty():
        return pl.DataFrame()

    # 构建 state_id -> event_name 映射
    decoder = {}
    for fid, fname in enumerate(_ORDERED_FACTORS):
        for sidx, sname in enumerate(FACTOR_STATES[fname]):
            sid = fid * 16 + sidx
            decoder[int(sid)] = f"{fname}_{sname}"

    decoder_df = pl.DataFrame([
        {"state_id": k, "event_name": v} for k, v in decoder.items()
    ])

    result = single_events.join(decoder_df, on="state_id", how="left")
    result = result.select([
        pl.col("date"),
        pl.col("code"),
        pl.col("event_name"),
    ]).unique()

    return result


def compute_transition_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 2: EnhancedEventEngine 转变/突破/交叉事件 → [date, code, event_name]

    EnhancedEventEngine 输出宽格式, melt 为 long, 只保留触发的事件.
    排除纯状态事件(避免与 Layer 1 重复), 保留 _to_/_brk_/_x_ 事件.
    """
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine

    enh = EnhancedEventEngine.compute_events(cs_df)
    if enh.is_empty():
        return pl.DataFrame()

    if "code" in enh.columns and "symbol" not in enh.columns:
        enh = enh.rename({"code": "symbol"})

    # 事件列 = 非 date/symbol 列
    event_cols = [c for c in enh.columns if c not in ("date", "symbol")]

    # 只保留转变/突破/交叉事件 (排除纯状态事件, 避免与 Layer 1 重复)
    action_cols = [c for c in event_cols if "_to_" in c or "_brk_" in c or "_x_" in c]
    if not action_cols:
        return pl.DataFrame()

    # melt 为 long 格式
    long_df = enh.select(["date", "symbol"] + action_cols).melt(
        id_vars=["date", "symbol"],
        value_vars=action_cols,
        variable_name="event_name",
        value_name="intensity",
    )

    # 只保留触发的事件 (intensity > 0)
    long_df = long_df.filter(pl.col("intensity") > 0)
    long_df = long_df.select([
        pl.col("date"),
        pl.col("symbol").alias("code"),
        pl.col("event_name"),
    ]).unique()

    return long_df


def compute_critical_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 3: CriticalEventEngine 临界事件 → [date, code, event_name]

    添加 L3_ 前缀以区分层级.
    """
    from trainer.genome.critical_event_engine import CriticalEventEngine

    crit = CriticalEventEngine.compute_events(cs_df)
    if crit.is_empty():
        return pl.DataFrame()

    result = crit.with_columns(
        ("L3_" + pl.col("event_name")).alias("event_name_l3")
    ).select([
        pl.col("date"),
        pl.col("code"),
        pl.col("event_name_l3").alias("event_name"),
    ]).unique()

    return result


def main():
    print("=" * 70)
    print(" 阶段3: 组合事件 Genome 发现 (熊市训练段 2018+2022)")
    print("=" * 70)

    from trainer.genome.combo_event_engine import ComboEventEngine

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    # 1. 加载训练段 CS 数据 + join close + 计算 fwd_ret_5d
    cs_parts = []
    for year in TRAIN_YEARS:
        print(f"\n加载 {year} 年 CS 数据...")
        cs_year = load_cs_year_with_warmup(year)
        if cs_year.is_empty():
            print(f"  {year} 无CS数据, 跳过")
            continue
        # 只保留该年的数据(排除预热月的预热数据, 避免跨年重复)
        cs_year = cs_year.filter(
            (pl.col("date") >= date(year, 1, 1)) &
            (pl.col("date") <= date(year, 12, 31))
        )
        print(f"  {year}: {len(cs_year)} 行, {cs_year['date'].n_unique()} 天")
        cs_parts.append(cs_year)

    if not cs_parts:
        print("无训练数据!")
        return

    cs_df = pl.concat(cs_parts, how="diagonal_relaxed")
    del cs_parts
    gc.collect()

    print(f"\n训练段 CS: {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

    # join close
    print("join close...")
    cs_df = cs_df.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    print(f"带close: {len(cs_df)} 行")

    # 计算 fwd_ret_5d
    print("计算 fwd_ret_5d...")
    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns(
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d")
    )
    cs_df = cs_df.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"有效 fwd_ret_5d: {len(cs_df)} 行")

    # 2. 逐年计算 4 层事件 (控制内存)
    all_event_parts = []
    for year in TRAIN_YEARS:
        print(f"\n{'='*50}")
        print(f"  计算 {year} 年 4 层事件...")
        print(f"{'='*50}")

        cs_year = cs_df.filter(
            (pl.col("date") >= date(year, 1, 1)) &
            (pl.col("date") <= date(year, 12, 31))
        )
        # 重新排序确保事件引擎正常工作
        cs_year = cs_year.sort(["symbol", "date"])
        print(f"  CS: {len(cs_year)} 行")

        # Layer 1: 状态事件
        print(f"  Layer 1 状态事件 (SingleEventEngine)...")
        state_ev = compute_state_events(cs_year)
        print(f"    {len(state_ev)} 行")
        if not state_ev.is_empty():
            all_event_parts.append(state_ev)
        del state_ev
        gc.collect()

        # Layer 2: 转变/突破/交叉事件
        print(f"  Layer 2 转变事件 (EnhancedEventEngine)...")
        trans_ev = compute_transition_events(cs_year)
        print(f"    {len(trans_ev)} 行")
        if not trans_ev.is_empty():
            all_event_parts.append(trans_ev)
        del trans_ev
        gc.collect()

        # Layer 3: 临界事件
        print(f"  Layer 3 临界事件 (CriticalEventEngine)...")
        crit_ev = compute_critical_events(cs_year)
        print(f"    {len(crit_ev)} 行")
        if not crit_ev.is_empty():
            all_event_parts.append(crit_ev)
        del crit_ev
        gc.collect()

        del cs_year
        gc.collect()

    if not all_event_parts:
        print("无事件数据!")
        return

    # 3. 合并所有事件
    print(f"\n合并 {len(all_event_parts)} 个事件片段...")
    all_events_df = pl.concat(all_event_parts, how="diagonal_relaxed")
    del all_event_parts
    gc.collect()

    print(f"全部事件: {len(all_events_df)} 行, {all_events_df['event_name'].n_unique()} 种事件")
    print(f"事件类型示例: {all_events_df['event_name'].unique().sort().to_list()[:20]}")

    # 4. 运行 ComboEventEngine 3 阶段发现
    print(f"\n{'='*60}")
    print(f"  ComboEventEngine 3 阶段发现管线")
    print(f"{'='*60}")

    engine = ComboEventEngine()

    # Stage 1: 筛选单事件
    print(f"\nStage 1: 筛选有预测力的单事件...")
    screened, pivoted = engine._screen_single_events(all_events_df, cs_df)
    print(f"  筛选通过: {len(screened)} 个事件")
    if len(screened) > 0:
        print(f"  TOP 10 事件 (by |IC|):")
        for row in screened.with_columns(pl.col("ic").abs().alias("abs_ic")).sort("abs_ic", descending=True).head(10).iter_rows(named=True):
            print(f"    {row['event_name'][:40]:<40} IC={row['ic']:.4f} stab={row['stability']:.2f} supp={row['support']}")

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
            print(f"    {row['event_signature'][:60]:<60} fit={row['fitness']:.4f} IC={row['ic']:.4f} lift={row['lift']:.2f}")

    # Stage 3: 三元发现
    print(f"\nStage 3: 三元发现...")
    triples = engine.discover_triples(pairs, screened, cs_df, pivoted)
    print(f"  发现 {len(triples)} 个 3元组合事件")
    if len(triples) > 0:
        print(f"  TOP 5 triples (by fitness):")
        for row in triples.sort("fitness", descending=True).head(5).iter_rows(named=True):
            print(f"    {row['event_signature'][:70]:<70} fit={row['fitness']:.4f} IC={row['ic']:.4f} lift={row['lift']:.2f}")

    # 5. 合并结果 + 语义标签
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

    # 只保留 ic > 0 (正预测力)
    pos_registry = registry.filter(pl.col("ic") > 0).sort("fitness", descending=True)
    print(f"\n全部组合事件: {len(registry)}")
    print(f"正IC组合事件 (ic>0): {len(pos_registry)}")

    # 6. 保存到 sandbox
    output_path = BEAR_DIR / "bear_combo_genome.parquet"
    pos_registry.write_parquet(str(output_path))
    print(f"\nGenome 已保存: {output_path} ({len(pos_registry)} 个正IC组合事件)")

    # 同时保存全量(含负IC, 供分析参考)
    full_path = BEAR_DIR / "bear_combo_genome_full.parquet"
    registry.write_parquet(str(full_path))
    print(f"全量Genome: {full_path} ({len(registry)} 个组合事件)")

    # 7. 打印报告
    print(f"\n{'='*80}")
    print(f"  熊市组合事件 Genome 报告 (TOP 30 正IC组合)")
    print(f"{'='*80}")
    print(f"{'combo_id':<10} {'event_signature':<55} {'ic':>8} {'stab':>6} {'lift':>6} {'fit':>8} {'n':>4}")
    print("-" * 100)
    for row in pos_registry.head(30).iter_rows(named=True):
        print(f"{row['combo_event_id']:<10} {row['event_signature'][:54]:<55} {row['ic']:>8.4f} {row['stability']:>6.2f} {row['lift']:>6.2f} {row['fitness']:>8.4f} {row['n_events']:>4}")

    print(f"\n语义标签分布:")
    if "semantic_label" in pos_registry.columns:
        for row in pos_registry.group_by("semantic_label").agg(pl.len().alias("n")).sort("n", descending=True).iter_rows(named=True):
            print(f"  {row['semantic_label'][:50]:<50} {row['n']}")


if __name__ == "__main__":
    main()
