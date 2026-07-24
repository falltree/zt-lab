"""阶段4a: 熊市事件组合驱动选股物种

Genome = bear_combo_genome.parquet 中 TOP 50 正IC组合事件.
每日选股逻辑:
  1. 加载熊段全段 CS + close (一次性)
  2. 在线计算 3 层事件 (Layer 1 状态 + Layer 2 转变/突破/交叉 + Layer 3 临界)
  3. 合并 → pivot 为宽表 [date, code, event_1, event_2, ...] (bool)
  4. 对每个 combo signature: 检查所有组件事件是否同时触发 (AND)
  5. bear_score = Σ(triggered_combo × fitness) / Σ(all_combo_fitness)
  6. 按 bear_score 降序取 top20

输出: bear_top20_bear_2018.parquet, bear_top20_bear_2022.parquet, bear_top20_bear_2023.parquet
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

BEAR_SEGS = [
    ("bear_2018", 2018, date(2018, 1, 1), date(2018, 12, 31)),
    ("bear_2022", 2022, date(2022, 1, 1), date(2022, 12, 31)),
    ("bear_2023", 2023, date(2023, 1, 1), date(2023, 12, 31)),
]

TOP_N = 20
MAX_GENOME = 50


def load_genome() -> pl.DataFrame:
    """加载组合事件 Genome (TOP 50 正IC组合事件)"""
    path = BEAR_DIR / "bear_combo_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0).sort("fitness", descending=True).head(MAX_GENOME)
    print(f"Genome: {len(genome)} 个组合事件")
    return genome


def extract_component_events(genome: pl.DataFrame) -> set:
    """从 genome 的 event_signature 中提取所有组件事件名"""
    components = set()
    for sig in genome["event_signature"].to_list():
        for part in sig.split("+"):
            components.add(part.strip())
    print(f"Genome 组件事件: {len(components)} 种")
    return components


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


def compute_all_events(cs_df: pl.DataFrame, component_events: set) -> pl.DataFrame:
    """计算 3 层事件, 过滤到 genome 组件事件, 合并"""
    parts = []

    print(f"  Layer 1 状态事件...")
    state_ev = compute_state_events(cs_df)
    if not state_ev.is_empty():
        state_ev = state_ev.filter(pl.col("event_name").is_in(list(component_events)))
        print(f"    {len(state_ev)} 行 (过滤后)")
        if not state_ev.is_empty():
            parts.append(state_ev)
    del state_ev
    gc.collect()

    print(f"  Layer 2 转变事件...")
    trans_ev = compute_transition_events(cs_df)
    if not trans_ev.is_empty():
        trans_ev = trans_ev.filter(pl.col("event_name").is_in(list(component_events)))
        print(f"    {len(trans_ev)} 行 (过滤后)")
        if not trans_ev.is_empty():
            parts.append(trans_ev)
    del trans_ev
    gc.collect()

    print(f"  Layer 3 临界事件...")
    crit_ev = compute_critical_events(cs_df)
    if not crit_ev.is_empty():
        crit_ev = crit_ev.filter(pl.col("event_name").is_in(list(component_events)))
        print(f"    {len(crit_ev)} 行 (过滤后)")
        if not crit_ev.is_empty():
            parts.append(crit_ev)
    del crit_ev
    gc.collect()

    if not parts:
        return pl.DataFrame()

    return pl.concat(parts, how="diagonal_relaxed")


def score_stocks(events_df: pl.DataFrame, genome: pl.DataFrame) -> pl.DataFrame:
    """根据 genome 对每日每只股票评分

    bear_score = Σ(triggered_combo × fitness) / Σ(all_combo_fitness)
    """
    if events_df.is_empty():
        return pl.DataFrame()

    print(f"  Pivot 事件为宽表...")
    events_unique = events_df.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_unique.pivot(on="event_name", index=["date", "code"], values="_active")

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)
    print(f"  Pivot: {len(pivoted)} 行 × {len(event_cols)} 事件列")

    total_fitness = float(genome["fitness"].sum())
    if total_fitness <= 0:
        print(f"  WARNING: total_fitness={total_fitness}, 无法评分")
        return pl.DataFrame()

    print(f"  计算 combo 触发评分 (total_fitness={total_fitness:.4f})...")

    combo_exprs = []
    combo_labels = []

    for row in genome.iter_rows(named=True):
        sig = row["event_signature"]
        fitness = row["fitness"]
        parts = [p.strip() for p in sig.split("+")]

        missing = [p for p in parts if p not in pivoted.columns]
        if missing:
            continue

        label = f"_combo_{abs(hash(sig)) % 100000}"
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        combo_exprs.append((and_expr.cast(pl.Float32) * fitness).alias(label))
        combo_labels.append((sig, fitness, label))

    if not combo_exprs:
        print(f"  WARNING: 无可计算的 combo (组件事件不在 pivot 中)")
        return pl.DataFrame()

    print(f"  可计算 combo: {len(combo_exprs)} / {len(genome)}")

    pivoted = pivoted.with_columns(combo_exprs)

    score_expr = pl.sum_horizontal([pl.col(label) for _, _, label in combo_labels]).alias("_raw_score")
    pivoted = pivoted.with_columns(score_expr)
    pivoted = pivoted.with_columns(
        (pl.col("_raw_score") / total_fitness * 100.0).alias("score")
    )

    result = pivoted.select([
        pl.col("date"),
        pl.col("code").alias("symbol"),
        pl.col("score"),
    ])

    return result


def predict_top20_per_day(scored: pl.DataFrame) -> pl.DataFrame:
    """每日取 top20"""
    if scored.is_empty():
        return pl.DataFrame()

    scored = scored.sort(["date", "score"], descending=[False, True])
    scored = scored.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").alias("rank")
    )
    top20 = scored.filter(pl.col("rank") <= TOP_N)

    return top20.select(["date", "symbol", "rank", "score"])


def process_segment(seg_id: str, year: int, seg_start: date, seg_end: date,
                    genome: pl.DataFrame, component_events: set,
                    close_df: pl.DataFrame) -> pl.DataFrame:
    """处理单个熊段"""
    print(f"\n{'='*60}")
    print(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
    print(f"{'='*60}")

    print(f"  加载 CS 数据(含前2月预热)...")
    cs_df = load_cs_year_with_warmup(year)
    if cs_df.is_empty():
        print(f"  无CS数据, 跳过")
        return pl.DataFrame()
    print(f"  CS数据: {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

    cs_df = cs_df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    print(f"  熊段内 CS: {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

    print(f"  join close...")
    cs_df = cs_df.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    print(f"  带close: {len(cs_df)} 行")

    cs_df = cs_df.sort(["symbol", "date"])

    print(f"  计算 3 层事件...")
    events_df = compute_all_events(cs_df, component_events)
    print(f"  全部事件 (过滤后): {len(events_df)} 行")

    del cs_df
    gc.collect()

    if events_df.is_empty():
        print(f"  无事件, 跳过")
        return pl.DataFrame()

    print(f"  评分...")
    scored = score_stocks(events_df, genome)
    del events_df
    gc.collect()

    if scored.is_empty():
        print(f"  无评分结果, 跳过")
        return pl.DataFrame()

    print(f"  评分股票: {len(scored)} 行, {scored['date'].n_unique()} 天")

    print(f"  每日 top20...")
    top20 = predict_top20_per_day(scored)
    print(f"  top20: {len(top20)} 行, {top20['date'].n_unique()} 天")

    return top20


def main():
    print("=" * 70)
    print(" 阶段4a: 熊市事件组合驱动选股物种")
    print("=" * 70)

    genome = load_genome()
    component_events = extract_component_events(genome)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    for seg_id, year, seg_start, seg_end in BEAR_SEGS:
        top20 = process_segment(seg_id, year, seg_start, seg_end,
                                genome, component_events, close_df)

        if top20.is_empty():
            print(f"  {seg_id}: 无选股结果!")
            continue

        output_path = BEAR_DIR / f"bear_top20_{seg_id}.parquet"
        top20.write_parquet(str(output_path))
        print(f"  已保存: {output_path} ({len(top20)} 行)")

        avg_score = float(top20["score"].mean())
        n_days = top20["date"].n_unique()
        print(f"  平均得分: {avg_score:.4f}, 交易日数: {n_days}")

        print(f"\n  {seg_id} 前5日选股示例:")
        for d in sorted(top20["date"].unique().to_list())[:5]:
            day_data = top20.filter(pl.col("date") == d).head(5)
            print(f"    {d}:")
            for row in day_data.iter_rows(named=True):
                print(f"      rank={row['rank']:2d}  {row['symbol']}  score={row['score']:.4f}")

        gc.collect()

    print(f"\n{'='*70}")
    print(f" 阶段4a 完成")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
