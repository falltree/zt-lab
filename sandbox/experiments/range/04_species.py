"""阶段04: 统一物种选股 (V0 + V2) — 震荡全段

对每个段 (14 段) 各跑 V0 和 V2 选股, 每日 top20.

V0 阶段 (复用 bear/04 模式):
  load CS → 3 层事件 → 过滤到 genome 组件 → pivot → combo AND × fitness → score → top20

V2 阶段 (复用 bear/18 模式):
  load CS → 轨迹特征 → state change events → 过滤到 genome 组件 → melt → combo AND × fitness → score → top20

关键修复: score_stocks() 用 enumerate 替代 hash() (避免 hash collision)

输出: v0_top20_{seg_id}.parquet, v2_top20_{seg_id}.parquet
  [date, symbol, rank, score]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import importlib.util
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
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

TOP_N = 20
WARMUP_DAYS = 60
PRICE_WINDOWS = [3, 5]


def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        seg_id = row["seg_id"]
        start = date.fromisoformat(row["start"])
        end = date.fromisoformat(row["end"])
        segs.append((seg_id, start, end, row["n_days"], row["split"]))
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


# ============== V0 预定义事件 ==============

def load_v0_genome() -> pl.DataFrame:
    path = RANGE_DIR / "range_v0_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"V0 Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0).sort("fitness", descending=True)
    print(f"V0 Genome: {len(genome)} 个组合事件")
    return genome


def extract_component_events(genome: pl.DataFrame) -> set:
    components = set()
    for sig in genome["event_signature"].to_list():
        for part in sig.split("+"):
            components.add(part.strip())
    return components


def v0_compute_state_events(cs_df: pl.DataFrame) -> pl.DataFrame:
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


def v0_compute_transition_events(cs_df: pl.DataFrame) -> pl.DataFrame:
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


def v0_compute_critical_events(cs_df: pl.DataFrame) -> pl.DataFrame:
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


def v0_compute_all_events(cs_df: pl.DataFrame, component_events: set) -> pl.DataFrame:
    """计算 3 层事件, 过滤到 genome 组件事件"""
    parts = []

    state_ev = v0_compute_state_events(cs_df)
    if not state_ev.is_empty():
        state_ev = state_ev.filter(pl.col("event_name").is_in(list(component_events)))
        if not state_ev.is_empty():
            parts.append(state_ev)
    del state_ev
    gc.collect()

    trans_ev = v0_compute_transition_events(cs_df)
    if not trans_ev.is_empty():
        trans_ev = trans_ev.filter(pl.col("event_name").is_in(list(component_events)))
        if not trans_ev.is_empty():
            parts.append(trans_ev)
    del trans_ev
    gc.collect()

    crit_ev = v0_compute_critical_events(cs_df)
    if not crit_ev.is_empty():
        crit_ev = crit_ev.filter(pl.col("event_name").is_in(list(component_events)))
        if not crit_ev.is_empty():
            parts.append(crit_ev)
    del crit_ev
    gc.collect()

    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="diagonal_relaxed")


# ============== V2 状态改变事件 ==============

def load_bear16_module():
    spec = importlib.util.spec_from_file_location(
        "bear16_state_change_events",
        str(BEAR_DIR / "16_state_change_events.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_v2_genome() -> pl.DataFrame:
    path = RANGE_DIR / "range_v2_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"V2 Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0).sort("fitness", descending=True)
    print(f"V2 Genome: {len(genome)} 个组合事件")
    return genome


def v2_compute_price_trajectories(cs_df: pl.DataFrame) -> pl.DataFrame:
    df = cs_df.sort(["symbol", "date"])
    exprs = []
    feature_names = []
    for window in PRICE_WINDOWS:
        col = pl.col("close")

        slope = (col - col.shift(window).over("symbol")) / window
        name = f"trj_price_slope_{window}d"
        feature_names.append(name)
        exprs.append(slope.cast(pl.Float32).alias(name))

        slope_prev = (col.shift(1) - col.shift(window + 1).over("symbol")) / window
        curvature = (slope - slope_prev) * 10
        name = f"trj_price_curv_{window}d"
        feature_names.append(name)
        exprs.append(curvature.cast(pl.Float32).alias(name))

        vol = col.rolling_std(window).over("symbol")
        name = f"trj_price_vol_{window}d"
        feature_names.append(name)
        exprs.append(vol.cast(pl.Float32).alias(name))

        n_min = col.rolling_min(window).over("symbol")
        n_max = col.rolling_max(window).over("symbol")
        position = (col - n_min) / (n_max - n_min + 1e-8)
        name = f"trj_price_pos_{window}d"
        feature_names.append(name)
        exprs.append(position.cast(pl.Float32).alias(name))

    result = df.with_columns(exprs)
    result = result.select(["date", "symbol"] + feature_names)
    result = result.rename({"symbol": "code"})
    return result


def v2_compute_trajectory_features(cs_df: pl.DataFrame) -> pl.DataFrame:
    """因子轨迹 + 股价轨迹 → [date, code, trj_*]"""
    factor_traj = TrajectoryEngine.compute(cs_df)
    price_traj = v2_compute_price_trajectories(cs_df)
    result = factor_traj.join(price_traj, on=["date", "code"], how="left")
    feature_cols = [c for c in result.columns if c.startswith("trj_")]
    fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in feature_cols]
    result = result.with_columns(fill_exprs)
    return result


def v2_trigger_events(traj_df: pl.DataFrame, compute_state_change_events_fn,
                      component_events: set) -> pl.DataFrame:
    """计算 boolean 事件, melt 为 [date, code, event_name]"""
    events_df, _ = compute_state_change_events_fn(traj_df)

    available = [c for c in events_df.columns if c in component_events]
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


# ============== 统一评分 ==============

def score_stocks(events_df: pl.DataFrame, genome: pl.DataFrame) -> pl.DataFrame:
    """根据 genome 评分: score = Σ(triggered_combo × fitness) / Σ(all_combo_fitness) × 100

    关键修复: 用 enumerate 替代 hash() 避免 collision
    """
    if events_df.is_empty():
        return pl.DataFrame()

    events_unique = events_df.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_unique.pivot(on="event_name", index=["date", "code"], values="_active")

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    total_fitness = float(genome["fitness"].sum())
    if total_fitness <= 0:
        return pl.DataFrame()

    combo_exprs = []
    combo_labels = []

    for i, row in enumerate(genome.iter_rows(named=True)):
        sig = row["event_signature"]
        fitness = row["fitness"]
        parts = [p.strip() for p in sig.split("+")]

        missing = [p for p in parts if p not in pivoted.columns]
        if missing:
            continue

        label = f"_combo_{i}"
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        combo_exprs.append((and_expr.cast(pl.Float32) * fitness).alias(label))
        combo_labels.append((sig, fitness, label))

    if not combo_exprs:
        return pl.DataFrame()

    pivoted = pivoted.with_columns(combo_exprs)

    score_expr = pl.sum_horizontal([pl.col(label) for _, _, label in combo_labels]).alias("_raw_score")
    pivoted = pivoted.with_columns(score_expr)
    pivoted = pivoted.with_columns(
        (pl.col("_raw_score") / total_fitness * 100.0).alias("score")
    )

    return pivoted.select([
        pl.col("date"),
        pl.col("code").alias("symbol"),
        pl.col("score"),
    ])


def predict_top20_per_day(scored: pl.DataFrame) -> pl.DataFrame:
    if scored.is_empty():
        return pl.DataFrame()

    scored = scored.sort(["date", "score"], descending=[False, True])
    scored = scored.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").alias("rank")
    )
    top20 = scored.filter(pl.col("rank") <= TOP_N)
    return top20.select(["date", "symbol", "rank", "score"])


# ============== 段处理 ==============

def process_v0_segment(seg_id: str, seg_start: date, seg_end: date,
                       genome: pl.DataFrame, component_events: set,
                       close_df: pl.DataFrame) -> pl.DataFrame:
    """V0 选股: CS → 3 层事件 → 过滤 → 评分 → top20"""
    print(f"\n  V0: {seg_id} ({seg_start} ~ {seg_end})")

    cs_df = load_cs_for_segment(seg_start, seg_end, close_df, WARMUP_DAYS)
    if cs_df.is_empty():
        print(f"    无CS数据, 跳过")
        return pl.DataFrame()
    print(f"    CS(含预热): {len(cs_df)} 行")

    cs_seg = cs_df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    print(f"    段内 CS: {len(cs_seg)} 行, {cs_seg['date'].n_unique()} 天")

    del cs_df
    gc.collect()

    events_df = v0_compute_all_events(cs_seg, component_events)
    del cs_seg
    gc.collect()

    if events_df.is_empty():
        print(f"    无事件, 跳过")
        return pl.DataFrame()

    scored = score_stocks(events_df, genome)
    del events_df
    gc.collect()

    if scored.is_empty():
        return pl.DataFrame()

    top20 = predict_top20_per_day(scored)
    print(f"    V0 top20: {len(top20)} 行, {top20['date'].n_unique()} 天")
    return top20


def process_v2_segment(seg_id: str, seg_start: date, seg_end: date,
                       genome: pl.DataFrame, component_events: set,
                       compute_state_change_events_fn,
                       close_df: pl.DataFrame) -> pl.DataFrame:
    """V2 选股: CS → 轨迹 → state change events → 过滤 → 评分 → top20"""
    print(f"\n  V2: {seg_id} ({seg_start} ~ {seg_end})")

    cs_df = load_cs_for_segment(seg_start, seg_end, close_df, WARMUP_DAYS)
    if cs_df.is_empty():
        print(f"    无CS数据, 跳过")
        return pl.DataFrame()
    print(f"    CS(含预热): {len(cs_df)} 行")

    cs_df = cs_df.sort(["symbol", "date"])

    print(f"    计算轨迹特征 (含预热)...")
    traj_df = v2_compute_trajectory_features(cs_df)
    del cs_df
    gc.collect()

    # 过滤到段内日期 (轨迹已含预热信息)
    traj_df = traj_df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    print(f"    段内轨迹: {len(traj_df)} 行")

    events_df = v2_trigger_events(traj_df, compute_state_change_events_fn, component_events)
    del traj_df
    gc.collect()

    if events_df.is_empty():
        print(f"    无事件, 跳过")
        return pl.DataFrame()

    scored = score_stocks(events_df, genome)
    del events_df
    gc.collect()

    if scored.is_empty():
        return pl.DataFrame()

    top20 = predict_top20_per_day(scored)
    print(f"    V2 top20: {len(top20)} 行, {top20['date'].n_unique()} 天")
    return top20


def main():
    print("=" * 70)
    print(" 阶段04: 统一物种选股 (V0 + V2, 震荡全段 14 段)")
    print("=" * 70)

    # 加载 genomes
    v0_genome = load_v0_genome()
    v0_components = extract_component_events(v0_genome)
    print(f"V0 组件事件: {len(v0_components)} 种")

    v2_genome = load_v2_genome()
    v2_components = extract_component_events(v2_genome)
    print(f"V2 组件事件: {len(v2_components)} 种")

    # 加载 bear 16 模块
    bear16 = load_bear16_module()
    compute_state_change_events = bear16.compute_state_change_events

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    segs = load_segments()
    print(f"段数: {len(segs)}")

    for seg_id, seg_start, seg_end, n_days, split in segs:
        print(f"\n{'='*60}")
        print(f"  段: {seg_id} ({seg_start} ~ {seg_end}) {split} ({n_days}天)")
        print(f"{'='*60}")

        # V0
        v0_top20 = process_v0_segment(
            seg_id, seg_start, seg_end, v0_genome, v0_components, close_df
        )
        if not v0_top20.is_empty():
            v0_path = RANGE_DIR / f"v0_top20_{seg_id}.parquet"
            v0_top20.write_parquet(str(v0_path))
            print(f"  已保存 V0: {v0_path.name} ({len(v0_top20)} 行)")
        else:
            print(f"  V0 无选股结果!")

        gc.collect()

        # V2
        v2_top20 = process_v2_segment(
            seg_id, seg_start, seg_end, v2_genome, v2_components,
            compute_state_change_events, close_df
        )
        if not v2_top20.is_empty():
            v2_path = RANGE_DIR / f"v2_top20_{seg_id}.parquet"
            v2_top20.write_parquet(str(v2_path))
            print(f"  已保存 V2: {v2_path.name} ({len(v2_top20)} 行)")
        else:
            print(f"  V2 无选股结果!")

        gc.collect()

    print(f"\n{'='*70}")
    print(f" 阶段04 完成")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
