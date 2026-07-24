"""
ACOS 3.0 四层Event全流程验证脚本

流程: Event(4层) → 正IC事件筛选 → Combo发现 → Genome → Embryo → Species → Walk-forward验证

使用最近2年CS数据 + raw close价格
"""
import sys
import time
import json
from datetime import datetime, timedelta
from itertools import combinations
from typing import Dict, List, Tuple

import polars as pl
import numpy as np

# 确保项目路径
sys.path.insert(0, "/home/falltree/zt-lab")

from core.path_guard import PathGuard

# ============================================================
# 配置
# ============================================================
IC_THRESHOLD = 0.003
STABILITY_THRESHOLD = 0.45
MIN_SUPPORT = 15
COMBO_IC_THRESHOLD = 0.003
COMBO_LIFT_THRESHOLD = 1.0
WF_TRAIN_DAYS = 500
WF_TEST_DAYS = 60
WF_STEP_DAYS = 60

# 方向推断
_BULL_KW = ["oversold", "bounce", "decel_bull", "div_build_bull", "sync_bull",
            "compression_setup", "expanding", "follower", "leader",
            "positive", "rising", "strong", "bullish", "surge", "above",
            "recovering", "trending"]
_BEAR_KW = ["overbought", "collapse", "decel_bear", "div_build_bear", "sync_bear",
            "negative", "falling", "weak", "bearish", "dry", "below",
            "exhausting", "decline", "extreme_high", "squeeze"]


def infer_direction(name: str) -> str:
    n = name.lower()
    for kw in _BULL_KW:
        if kw in n:
            return "bull"
    for kw in _BEAR_KW:
        if kw in n:
            return "bear"
    return "neutral"


def infer_layer(name: str) -> str:
    if name.startswith("L3_"):
        return "L3"
    if name.startswith("L4_"):
        return "L4"
    return "L1L2"


# ============================================================
# Step 1: 加载数据
# ============================================================
def load_cs_with_close(years: int = 2) -> pl.DataFrame:
    """加载CS数据 + close价格 + 前向收益"""
    print("\n" + "=" * 60)
    print("Step 1: Loading CS data + close prices + forward returns")
    print("=" * 60)

    cs_base = PathGuard.get_cs_path("daily")
    raw_base = PathGuard.get_raw_path("daily")

    cutoff_year = datetime.now().year - years

    # 加载CS数据
    cs_files = sorted(cs_base.glob("**/data.parquet"))
    recent_cs = [f for f in cs_files if _file_year(f) >= cutoff_year]
    print(f"  Loading {len(recent_cs)} CS partitions...")

    cs_dfs = []
    for f in recent_cs:
        try:
            cs_dfs.append(PathGuard.read_parquet(f))
        except Exception as e:
            print(f"  Warning: {e}")

    cs_df = pl.concat(cs_dfs, how="diagonal_relaxed")
    print(f"  CS data: {cs_df.height} rows")

    # 加载close价格
    raw_files = sorted(raw_base.glob("**/data.parquet"))
    recent_raw = [f for f in raw_files if _file_year(f) >= cutoff_year]
    print(f"  Loading {len(recent_raw)} raw partitions for close...")

    close_dfs = []
    for f in recent_raw:
        try:
            close_dfs.append(PathGuard.read_parquet(f, columns=["symbol", "date", "close"]))
        except Exception as e:
            print(f"  Warning: {e}")

    close_df = pl.concat(close_dfs, how="diagonal_relaxed")

    # Join
    cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
    cs_df = cs_df.filter(pl.col("close").is_not_null())

    # 计算前向收益
    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d"),
        (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1).alias("fwd_ret_1d"),
    ])

    date_min = cs_df["date"].min()
    date_max = cs_df["date"].max()
    n_symbols = cs_df["symbol"].n_unique()
    print(f"  Final: {cs_df.height} rows, {n_symbols} symbols, {date_min} ~ {date_max}")

    return cs_df


def _file_year(path) -> int:
    for p in path.parts:
        if p.startswith("year="):
            return int(p.split("=")[1])
    return 0


# ============================================================
# Step 2: 计算4层事件 (宽格式)
# ============================================================
def compute_events_wide(cs_df: pl.DataFrame) -> pl.DataFrame:
    """从CS数据计算4层事件, 输出宽格式"""
    print("\n" + "=" * 60)
    print("Step 2: Computing 4-layer events (wide format)")
    print("=" * 60)

    fragments = []

    # Layer 1+2: State/Transition events
    t0 = time.time()
    l12 = compute_state_events(cs_df)
    if not l12.is_empty():
        fragments.append(l12)
        n_cols = len([c for c in l12.columns if c not in ("date", "code")])
        print(f"  Layer 1+2: {n_cols} event types ({time.time()-t0:.1f}s)")

    # Layer 3: Critical events
    t0 = time.time()
    l3 = compute_critical_events(cs_df)
    if not l3.is_empty():
        fragments.append(l3)
        n_cols = len([c for c in l3.columns if c not in ("date", "code")])
        print(f"  Layer 3: {n_cols} event types ({time.time()-t0:.1f}s)")

    # Layer 4: Propagation events (跳过 - 上次验证IC为0, 且计算极慢)
    # l4 = compute_propagation_events(cs_df)
    # if not l4.is_empty():
    #     fragments.append(l4)
    #     n_cols = len([c for c in l4.columns if c not in ("date", "code")])
    #     print(f"  Layer 4: {n_cols} event types ({time.time()-t0:.1f}s)")
    print("  Layer 4: SKIPPED (IC=0 in previous run, very slow to compute)")

    if not fragments:
        print("  ERROR: No events computed!")
        return pl.DataFrame()

    # Join all layers
    result = fragments[0]
    for frag in fragments[1:]:
        result = result.join(frag, on=["date", "code"], how="left")

    # Fill nulls
    event_cols = [c for c in result.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in event_cols]
    result = result.with_columns(fill_exprs)

    print(f"  Total: {len(event_cols)} event types, {result.height} rows")
    return result


def compute_state_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 1+2: 增强型状态事件 (宽格式) - 使用EnhancedEventEngine"""
    try:
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        result = EnhancedEventEngine.compute_events(cs_df)
        return result
    except Exception as e:
        print(f"  WARNING: EnhancedEventEngine failed: {e}, falling back to SingleEventEngine")
        return _compute_state_events_fallback(cs_df)


def _compute_state_events_fallback(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Fallback: 使用SingleEventEngine计算状态事件"""
    try:
        from trainer.genome.single_event_engine import (
            FACTOR_STATES, _ORDERED_FACTORS, _EXPR_BUILDERS,
        )
    except ImportError:
        return pl.DataFrame()

    available = [f for f in _ORDERED_FACTORS if f in cs_df.columns]
    if not available:
        return pl.DataFrame()

    all_exprs = []
    for factor in available:
        builder = _EXPR_BUILDERS.get(factor)
        if builder is not None:
            all_exprs.extend(builder())

    if not all_exprs:
        return pl.DataFrame()

    df = cs_df.with_columns(all_exprs)

    event_exprs = []
    event_names = []
    for factor in available:
        states = FACTOR_STATES.get(factor, [])
        for si, state_name in enumerate(states):
            ev_name = f"{factor}_{state_name}"
            event_names.append(ev_name)
            event_exprs.append(
                pl.when(pl.col(f"{factor}_state") == si)
                .then(pl.col(f"{factor}_intensity"))
                .otherwise(0.0)
                .cast(pl.Float32).alias(ev_name)
            )

    result = df.with_columns(event_exprs)
    result = result.select(["date", "symbol"] + event_names)
    result = result.rename({"symbol": "code"})
    return result


def compute_critical_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 3: 临界事件 (宽格式)"""
    try:
        from trainer.genome.critical_event_engine import CriticalEventEngine
        critical = CriticalEventEngine.compute_events(cs_df)
    except Exception as e:
        print(f"  WARNING: Critical events failed: {e}")
        return pl.DataFrame()

    if critical.is_empty():
        return pl.DataFrame()

    # 添加L3_前缀
    critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))

    # Pivot
    pivoted = critical.pivot(
        on="event_name",
        index=["date", "code"],
        values="intensity",
        aggregate_function="max",
    )

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    return pivoted


def compute_propagation_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """Layer 4: 传播事件 (宽格式) - 对大数据集分月计算避免OOM"""
    try:
        from trainer.genome.propagation_event_engine import PropagationEventEngine
    except ImportError:
        print("  WARNING: Cannot import PropagationEventEngine")
        return pl.DataFrame()

    # 分月计算避免OOM
    dates = cs_df.select("date").unique().sort("date")
    months = dates.with_columns([
        pl.col("date").dt.year().alias("yr"),
        pl.col("date").dt.month().alias("mo"),
    ]).unique().rows(named=True)

    all_events = []
    for m in months:
        month_cs = cs_df.filter(
            (pl.col("date").dt.year() == m["yr"])
            & (pl.col("date").dt.month() == m["mo"])
        )
        if month_cs.height < 100:
            continue
        try:
            # 需要前一天的close来算pct_change, 加载上月最后一天
            prev_mo = m["mo"] - 1 if m["mo"] > 1 else 12
            prev_yr = m["yr"] if m["mo"] > 1 else m["yr"] - 1
            prev_cs = cs_df.filter(
                (pl.col("date").dt.year() == prev_yr)
                & (pl.col("date").dt.month() == prev_mo)
            )
            month_cs_with_prev = pl.concat([prev_cs, month_cs], how="diagonal_relaxed")

            prop = PropagationEventEngine.compute_events(month_cs_with_prev)
            # 只保留当月事件
            if not prop.is_empty():
                prop = prop.filter(
                    (pl.col("date").dt.year() == m["yr"])
                    & (pl.col("date").dt.month() == m["mo"])
                )
                all_events.append(prop)
            print(f"    Month {m['yr']}-{m['mo']:02d}: {prop.height if not prop.is_empty() else 0} events", flush=True)
        except Exception as e:
            print(f"    Month {m['yr']}-{m['mo']:02d}: FAILED - {e}")
            continue

    if not all_events:
        return pl.DataFrame()

    prop = pl.concat(all_events, how="diagonal_relaxed")

    if prop.is_empty():
        return pl.DataFrame()

    prop = prop.with_columns(("L4_" + pl.col("event_name")).alias("event_name"))

    pivoted = prop.pivot(
        on="event_name",
        index=["date", "code"],
        values="intensity",
        aggregate_function="max",
    )

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    return pivoted


# ============================================================
# Step 3: 计算事件IC
# ============================================================
def compute_event_ic(events_wide: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
    """计算所有事件类型的IC"""
    print("\n" + "=" * 60)
    print("Step 3: Computing event IC")
    print("=" * 60)

    event_cols = [c for c in events_wide.columns if c not in ("date", "code")]
    print(f"  Computing IC for {len(event_cols)} event types...")

    # Join with returns
    cs_ret = cs_df.select([
        pl.col("symbol").alias("code"),
        "date",
        "fwd_ret_5d",
    ])
    joined = events_wide.join(cs_ret, on=["date", "code"], how="inner")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())
    print(f"  Joined: {joined.height} rows")

    results = []
    for i, ev_name in enumerate(event_cols):
        ic, stability, support = _compute_single_ic(joined, ev_name, "fwd_ret_5d")
        direction = infer_direction(ev_name)
        layer = infer_layer(ev_name)
        results.append({
            "event_name": ev_name,
            "ic": round(ic, 6),
            "stability": round(stability, 4),
            "support": support,
            "layer": layer,
            "direction": direction,
        })

    ic_df = pl.DataFrame(results)
    ic_df = ic_df.sort("ic", descending=True)

    # 打印Top 20
    print("\n  Top 20 events by IC:")
    top = ic_df.head(20)
    for row in top.iter_rows(named=True):
        print(f"    {row['event_name']:40s} IC={row['ic']:+.4f}  "
              f"stab={row['stability']:.2f}  sup={row['support']:4d}  "
              f"{row['layer']}  {row['direction']}")

    # 打印各层统计
    for layer in ["L1L2", "L3", "L4"]:
        layer_df = ic_df.filter(pl.col("layer") == layer)
        pos = layer_df.filter(pl.col("ic") > 0).height
        neg = layer_df.filter(pl.col("ic") < 0).height
        print(f"\n  {layer}: {layer_df.height} events, {pos} positive IC, {neg} negative IC")

    return ic_df


def _compute_single_ic(df: pl.DataFrame, ev_col: str, ret_col: str) -> Tuple[float, float, int]:
    """计算单个事件IC"""
    valid = df.filter(
        pl.col(ret_col).is_not_null() & pl.col(ev_col).is_not_null()
    )
    if valid.height == 0:
        return 0.0, 0.0, 0

    daily = (
        valid.group_by("date")
        .agg([
            pl.corr(
                pl.col(ev_col).cast(pl.Float64),
                pl.col(ret_col).cast(pl.Float64),
                method="spearman",
            ).alias("_ic"),
            (pl.col(ev_col) > 0).sum().cast(pl.Int32).alias("_n_active"),
            pl.len().alias("_n_total"),
        ])
        .filter(
            (pl.col("_n_total") >= 30)
            & (pl.col("_n_active") >= 3)
            & pl.col("_ic").is_not_null()
            & pl.col("_ic").is_finite()
        )
    )

    support = daily.height
    if support < 5:
        return 0.0, 0.0, 0

    mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
    stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)

    return mean_ic, stability, support


# ============================================================
# Step 4: 筛选正IC事件
# ============================================================
def screen_positive_ic(ic_df: pl.DataFrame) -> pl.DataFrame:
    """筛选正IC事件"""
    print("\n" + "=" * 60)
    print("Step 4: Screening positive IC events")
    print("=" * 60)

    positive = ic_df.filter(
        (
            # L1L2: 标准阈值
            (pl.col("layer") == "L1L2")
            & (pl.col("ic") > IC_THRESHOLD)
            & (pl.col("stability") > STABILITY_THRESHOLD)
            & (pl.col("support") >= MIN_SUPPORT)
        )
        | (
            # L3/L4: 宽松阈值
            (pl.col("layer") != "L1L2")
            & (pl.col("ic") > IC_THRESHOLD * 0.5)
            & (pl.col("stability") > STABILITY_THRESHOLD * 0.8)
            & (pl.col("support") >= MIN_SUPPORT * 0.5)
        )
    )

    print(f"  Positive IC events: {positive.height}")
    for row in positive.iter_rows(named=True):
        print(f"    {row['event_name']:40s} IC={row['ic']:+.4f}  "
              f"stab={row['stability']:.2f}  sup={row['support']:4d}  "
              f"{row['layer']}  {row['direction']}")

    return positive


# ============================================================
# Step 5: 发现Combo
# ============================================================
def discover_combos(
    positive_ic: pl.DataFrame,
    events_wide: pl.DataFrame,
    cs_df: pl.DataFrame,
) -> pl.DataFrame:
    """发现事件Combo (2事件AND)"""
    print("\n" + "=" * 60)
    print("Step 5: Discovering event combos")
    print("=" * 60)

    if positive_ic.height < 2:
        print("  Not enough positive IC events for combos")
        return pl.DataFrame()

    event_names = positive_ic.select("event_name").to_series().to_list()
    event_ic_map = dict(positive_ic.select("event_name", "ic").iter_rows())

    # 过滤宽表
    available = [c for c in event_names if c in events_wide.columns]
    if len(available) < 2:
        print("  Not enough available event columns for combos")
        return pl.DataFrame()

    # Join with returns
    cs_ret = cs_df.select([
        pl.col("symbol").alias("code"),
        "date",
        "fwd_ret_5d",
    ])
    base_cols = ["date", "code"] + available
    joined = events_wide.select(base_cols).join(cs_ret, on=["date", "code"], how="inner")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

    # 评估2事件Combo
    pairs = list(combinations(available, 2))
    print(f"  Evaluating {len(pairs)} pair combos...")

    results = []
    batch_size = 50
    for batch_start in range(0, len(pairs), batch_size):
        batch = pairs[batch_start:batch_start + batch_size]

        and_exprs = []
        labels = []
        for ev1, ev2 in batch:
            label = f"_combo_{ev1}__{ev2}"
            and_exprs.append(
                pl.min_horizontal([pl.col(ev1), pl.col(ev2)]).alias(label)
            )
            labels.append((ev1, ev2, label))

        if not labels:
            continue

        batch_df = joined.with_columns(and_exprs)

        for ev1, ev2, label in labels:
            ic, stability, support = _compute_single_ic(batch_df, label, "fwd_ret_5d")

            if support < 5 or abs(ic) < COMBO_IC_THRESHOLD:
                continue

            ic1 = abs(event_ic_map.get(ev1, 0.0))
            ic2 = abs(event_ic_map.get(ev2, 0.0))
            avg_single = (ic1 + ic2) / 2.0
            lift = abs(ic) / avg_single if avg_single > 0 else 0.0

            if lift < COMBO_LIFT_THRESHOLD:
                continue

            direction = infer_direction(ev1 + "_" + ev2)
            fitness = (
                0.35 * abs(ic)
                + 0.25 * stability
                + 0.20 * min(support / 500.0, 1.0)
                + 0.20 * min(lift / 2.0, 1.0)
            )

            results.append({
                "event_set": f"{ev1}+{ev2}",
                "ic": round(ic, 6),
                "stability": round(stability, 4),
                "support": support,
                "lift": round(lift, 4),
                "fitness": round(fitness, 6),
                "n_events": 2,
                "direction": direction,
            })

    if not results:
        print("  No significant combos found")
        return pl.DataFrame()

    combo_df = pl.DataFrame(results)
    combo_df = combo_df.sort("fitness", descending=True).head(50)

    print(f"  Combos found: {combo_df.height}")
    for row in combo_df.head(15).iter_rows(named=True):
        print(f"    {row['event_set']:70s} IC={row['ic']:+.4f}  "
              f"lift={row['lift']:.2f}  fit={row['fitness']:.4f}  {row['direction']}")

    return combo_df


# ============================================================
# Step 6: 构建Genome
# ============================================================
def build_genomes(positive_ic: pl.DataFrame, combo_df: pl.DataFrame) -> pl.DataFrame:
    """构建Genome: 正IC事件 + 正IC Combo"""
    print("\n" + "=" * 60)
    print("Step 6: Building genomes")
    print("=" * 60)

    fragments = []

    # 单事件Genome
    if not positive_ic.is_empty():
        single = positive_ic.with_columns([
            pl.col("event_name").alias("event_set"),
            pl.lit(1.0).alias("lift"),
            (
                0.35 * pl.col("ic").abs()
                + 0.25 * pl.col("stability")
                + 0.20 * (pl.col("support").cast(pl.Float64) / 500.0).clip(0.0, 1.0)
                + 0.20 * 0.5
            ).alias("fitness"),
            pl.lit(1).alias("n_events"),
        ]).select(["event_set", "ic", "stability", "support", "lift", "fitness", "n_events", "direction"])
        fragments.append(single)

    # Combo Genome
    if not combo_df.is_empty():
        fragments.append(combo_df.select([
            "event_set", "ic", "stability", "support", "lift", "fitness", "n_events", "direction",
        ]))

    if not fragments:
        return pl.DataFrame()

    genome_df = pl.concat(fragments, how="diagonal_relaxed")
    genome_df = genome_df.sort("fitness", descending=True).head(100)

    # 分配genome_id
    ids = [f"GN_{i:04d}" for i in range(1, genome_df.height + 1)]
    genome_df = genome_df.with_columns(pl.Series("genome_id", ids, dtype=pl.Utf8))

    print(f"  Genomes built: {genome_df.height}")
    for row in genome_df.head(10).iter_rows(named=True):
        print(f"    {row['genome_id']} {row['event_set']:60s} IC={row['ic']:+.4f}  "
              f"fit={row['fitness']:.4f}  {row['direction']}")

    return genome_df


# ============================================================
# Step 7: 构建Embryo
# ============================================================
def build_embryos(genome_df: pl.DataFrame) -> pl.DataFrame:
    """构建Embryo: Genome组合"""
    print("\n" + "=" * 60)
    print("Step 7: Building embryos")
    print("=" * 60)

    if genome_df.height < 1:
        return pl.DataFrame()

    top = genome_df.head(min(30, genome_df.height)).rows(named=True)

    results = []
    # 单Genome Embryo
    for i, g in enumerate(top[:20]):
        regime = _regime_from_dir(g["direction"])
        results.append({
            "embryo_id": f"EM_{i+1:04d}",
            "genome_ids": g["genome_id"],
            "event_union": g["event_set"],
            "combined_ic": g["ic"],
            "regime_affinity": regime,
            "fitness": g["fitness"],
        })

    # 双Genome Embryo
    for g1, g2 in combinations(top[:15], 2):
        events1 = set(g1["event_set"].split("+"))
        events2 = set(g2["event_set"].split("+"))
        event_union = "+".join(sorted(events1 | events2))
        combined_ic = (g1["ic"] + g2["ic"]) / 2.0
        direction = g1["direction"] if g1["direction"] != "neutral" else g2["direction"]
        regime = _regime_from_dir(direction)
        fitness = (
            0.4 * abs(combined_ic)
            + 0.3 * (g1["fitness"] + g2["fitness"]) / 2.0
            + 0.3 * min(len(events1 | events2) / 6.0, 1.0)
        )
        results.append({
            "embryo_id": f"EM_{len(results)+1:04d}",
            "genome_ids": f"{g1['genome_id']}+{g2['genome_id']}",
            "event_union": event_union,
            "combined_ic": combined_ic,
            "regime_affinity": regime,
            "fitness": fitness,
        })

    embryo_df = pl.DataFrame(results)
    embryo_df = embryo_df.sort("fitness", descending=True).head(50)

    print(f"  Embryos built: {embryo_df.height}")
    for row in embryo_df.head(10).iter_rows(named=True):
        print(f"    {row['embryo_id']} regime={row['regime_affinity']:8s}  "
              f"IC={row['combined_ic']:+.4f}  fit={row['fitness']:.4f}  "
              f"events={row['event_union'][:60]}")

    return embryo_df


# ============================================================
# Step 8: 构建Species
# ============================================================
def build_species(embryo_df: pl.DataFrame, event_ic_df: pl.DataFrame) -> pl.DataFrame:
    """构建Species: Embryo + Regime适配"""
    print("\n" + "=" * 60)
    print("Step 8: Building species")
    print("=" * 60)

    if embryo_df.is_empty():
        return pl.DataFrame()

    results = []
    for row in embryo_df.iter_rows(named=True):
        embryo_id = row["embryo_id"]
        event_union = row["event_union"]
        regime_affinity = row["regime_affinity"]

        # 构建event_ic_map
        events = event_union.split("+")
        ic_map = {}
        for ev in events:
            matched = event_ic_df.filter(pl.col("event_name") == ev)
            if not matched.is_empty():
                ic_map[ev] = float(matched.select("ic").item())
            else:
                ic_map[ev] = 0.0

        ic_map_str = json.dumps(ic_map)

        target_regimes = [regime_affinity] if regime_affinity != "all" else ["bull", "bear", "sideways", "volatile"]
        for regime in target_regimes:
            results.append({
                "species_id": f"SP_{len(results)+1:04d}",
                "embryo_id": embryo_id,
                "regime": regime,
                "event_set": event_union,
                "event_ic_map": ic_map_str,
                "survival_score": row["fitness"],
                "performance_score": row["combined_ic"],
                "fitness": row["fitness"],
                "active": True,
            })

    species_df = pl.DataFrame(results)
    species_df = species_df.sort("fitness", descending=True).head(20)

    print(f"  Species built: {species_df.height}")
    for row in species_df.head(10).iter_rows(named=True):
        print(f"    {row['species_id']} regime={row['regime']:8s}  "
              f"fit={row['fitness']:.4f}  events={row['event_set'][:60]}")

    return species_df


# ============================================================
# Step 9: Walk-forward OOS验证
# ============================================================
def walkforward_validate(
    cs_df: pl.DataFrame,
    event_ic_df: pl.DataFrame,
    species_df: pl.DataFrame,
    events_wide: pl.DataFrame,  # 复用已计算的事件
) -> pl.DataFrame:
    """Walk-forward OOS验证事件驱动选股"""
    print("\n" + "=" * 60)
    print("Step 9: Walk-forward OOS validation")
    print("=" * 60)

    if species_df.is_empty():
        print("  No species available for walk-forward")
        return pl.DataFrame()

    # 构建全局event_ic_map from species
    all_event_ic = {}
    for row in species_df.filter(pl.col("active")).iter_rows(named=True):
        try:
            ic_map = json.loads(row["event_ic_map"])
            for ev, ic in ic_map.items():
                if ev not in all_event_ic or abs(ic) > abs(all_event_ic[ev]):
                    all_event_ic[ev] = ic
        except Exception:
            pass

    if not all_event_ic:
        print("  No event IC map available")
        return pl.DataFrame()

    print(f"  Using {len(all_event_ic)} events from species")

    # 获取日期范围
    all_dates = (
        cs_df.select("date").unique().sort("date")
        .to_series().to_list()
    )

    if len(all_dates) < WF_TRAIN_DAYS + WF_TEST_DAYS:
        print(f"  Not enough dates: {len(all_dates)} < {WF_TRAIN_DAYS + WF_TEST_DAYS}")
        return pl.DataFrame()

    # 复用已计算的events_wide (不再重新计算)
    print(f"  Reusing pre-computed events: {events_wide.height} rows")

    # Walk-forward
    results = []
    i = 0
    while i + WF_TRAIN_DAYS + WF_TEST_DAYS <= len(all_dates):
        train_start = all_dates[i]
        train_end = all_dates[i + WF_TRAIN_DAYS - 1]
        test_start = all_dates[i + WF_TRAIN_DAYS]
        test_end_idx = min(i + WF_TRAIN_DAYS + WF_TEST_DAYS - 1, len(all_dates) - 1)
        test_end = all_dates[test_end_idx]

        print(f"\n  WF window: train={train_start}~{train_end}, test={test_start}~{test_end}")

        # 训练: 用训练窗口数据发现事件IC
        train_cs = cs_df.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )
        train_events = events_wide.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )

        # 计算训练窗口事件IC
        train_ic = compute_event_ic_for_wf(train_events, train_cs)

        # 筛选正IC事件
        positive = train_ic.filter(
            (pl.col("ic") > IC_THRESHOLD)
            & (pl.col("stability") > STABILITY_THRESHOLD * 0.8)
            & (pl.col("support") >= MIN_SUPPORT * 0.5)
        )

        if positive.is_empty():
            print(f"    No positive IC events in training window, skip")
            i += WF_STEP_DAYS
            continue

        # 构建训练窗口的event_ic_map
        train_event_ic = dict(positive.select("event_name", "ic").iter_rows())

        # 测试: 在测试窗口用事件驱动选股
        test_events = events_wide.filter(
            (pl.col("date") >= test_start) & (pl.col("date") <= test_end)
        )
        test_cs = cs_df.filter(
            (pl.col("date") >= test_start) & (pl.col("date") <= test_end)
        )

        alpha_rets = []
        random_rets = []

        test_dates_list = (
            test_cs.select("date").unique().sort("date").to_series().to_list()
        )

        for td in test_dates_list:
            day_events = test_events.filter(pl.col("date") == td)
            day_cs = test_cs.filter(pl.col("date") == td)

            if day_events.is_empty() or day_cs.is_empty():
                continue

            # 计算alpha_score
            alpha_df = compute_daily_alpha(day_cs, day_events, train_event_ic)
            if alpha_df.is_empty():
                continue

            # Top20
            top20 = alpha_df.sort("alpha_score", descending=True).head(20)
            random20 = alpha_df.sample(n=min(20, alpha_df.height), seed=42)

            alpha_ret = top20.select(pl.col("next_ret").mean()).item() or 0.0
            random_ret = random20.select(pl.col("next_ret").mean()).item() or 0.0

            alpha_rets.append(alpha_ret)
            random_rets.append(random_ret)

        if alpha_rets:
            alpha_mean = float(np.mean(alpha_rets)) * 100
            random_mean = float(np.mean(random_rets)) * 100
            diff = alpha_mean - random_mean

            results.append({
                "test_start": str(test_start),
                "test_end": str(test_end),
                "alpha_return_pct": round(alpha_mean, 4),
                "random_return_pct": round(random_mean, 4),
                "diff_pct": round(diff, 4),
                "n_days": len(alpha_rets),
                "n_positive_ic": positive.height,
            })

            print(f"    Alpha: {alpha_mean:.4f}%, Random: {random_mean:.4f}%, Diff: {diff:+.4f}%")

        i += WF_STEP_DAYS

    if not results:
        print("\n  No walk-forward results")
        return pl.DataFrame()

    result_df = pl.DataFrame(results)

    print("\n" + "=" * 60)
    print("Walk-forward validation complete!")
    print(f"  Total windows: {result_df.height}")
    print(f"  Mean alpha: {result_df['alpha_return_pct'].mean():.4f}%")
    print(f"  Mean random: {result_df['random_return_pct'].mean():.4f}%")
    print(f"  Mean diff: {result_df['diff_pct'].mean():.4f}%")
    win_rate = (result_df['diff_pct'] > 0).mean() * 100
    print(f"  Win rate: {win_rate:.1f}%")
    print("=" * 60)

    return result_df


def compute_event_ic_for_wf(events_wide: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
    """为walk-forward窗口计算事件IC"""
    event_cols = [c for c in events_wide.columns if c not in ("date", "code")]
    if not event_cols:
        return pl.DataFrame()

    cs_ret = cs_df.select([
        pl.col("symbol").alias("code"),
        "date",
        "fwd_ret_5d",
    ])
    joined = events_wide.join(cs_ret, on=["date", "code"], how="inner")
    joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

    results = []
    for ev_name in event_cols:
        ic, stability, support = _compute_single_ic(joined, ev_name, "fwd_ret_5d")
        results.append({
            "event_name": ev_name,
            "ic": ic,
            "stability": stability,
            "support": support,
        })

    return pl.DataFrame(results)


def compute_daily_alpha(
    day_cs: pl.DataFrame,
    day_events: pl.DataFrame,
    event_ic_map: Dict[str, float],
) -> pl.DataFrame:
    """计算单日alpha_score"""
    available = {
        c: event_ic_map[c]
        for c in day_events.columns
        if c in event_ic_map and c not in ("date", "code")
    }

    if not available:
        return pl.DataFrame()

    score_exprs = []
    for ev_name, ic_val in available.items():
        if ic_val != 0.0:
            score_exprs.append(
                (pl.col(ev_name).fill_null(0.0) * ic_val).alias(f"_score_{ev_name}")
            )

    if not score_exprs:
        return pl.DataFrame()

    scored = day_events.with_columns(score_exprs)
    score_cols = [c for c in scored.columns if c.startswith("_score_")]
    scored = scored.with_columns(
        pl.sum_horizontal(score_cols).alias("alpha_score")
    )

    # Join with CS
    ret_col = "fwd_ret_1d" if "fwd_ret_1d" in day_cs.columns else "fwd_ret_5d"
    result = day_cs.select([
        pl.col("symbol"),
        pl.col(ret_col).alias("next_ret"),
    ]).join(
        scored.select(["code", "alpha_score"]),
        left_on="symbol",
        right_on="code",
        how="left",
    ).with_columns(
        pl.col("alpha_score").fill_null(0.0)
    ).filter(
        pl.col("next_ret").is_not_null()
    )

    return result


def _regime_from_dir(direction: str) -> str:
    if direction == "bull":
        return "bull"
    elif direction == "bear":
        return "bear"
    return "all"


# ============================================================
# Main
# ============================================================
def main():
    t_start = time.time()

    # Step 1: 加载数据
    cs_df = load_cs_with_close(years=2)

    # Step 2: 计算4层事件
    events_wide = compute_events_wide(cs_df)

    if events_wide.is_empty():
        print("FATAL: No events computed, aborting")
        return

    # Step 3: 计算事件IC
    ic_df = compute_event_ic(events_wide, cs_df)

    # Step 4: 筛选正IC事件
    positive_ic = screen_positive_ic(ic_df)

    # Step 5: 发现Combo
    combo_df = discover_combos(positive_ic, events_wide, cs_df)

    # Step 6: 构建Genome
    genome_df = build_genomes(positive_ic, combo_df)

    # Step 7: 构建Embryo
    embryo_df = build_embryos(genome_df)

    # Step 8: 构建Species
    species_df = build_species(embryo_df, ic_df)

    # Step 9: Walk-forward验证
    wf_result = walkforward_validate(cs_df, ic_df, species_df, events_wide)

    # 保存结果
    output_dir = PathGuard.get_project_root() / "sandbox" / "debug"
    PathGuard.ensure_dir(output_dir)

    if not ic_df.is_empty():
        PathGuard.write_parquet(ic_df, output_dir / "acos3_event_ic.parquet")
    if not genome_df.is_empty():
        PathGuard.write_parquet(genome_df, output_dir / "acos3_genomes.parquet")
    if not species_df.is_empty():
        PathGuard.write_parquet(species_df, output_dir / "acos3_species.parquet")
    if not wf_result.is_empty():
        PathGuard.write_parquet(wf_result, output_dir / "acos3_walkforward.parquet")

    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed:.1f}s")
    print("Results saved to sandbox/debug/acos3_*.parquet")


if __name__ == "__main__":
    main()
