"""
ACOS 2.1 因子轨迹实验室 - 内存优化版 v2

核心优化:
  1. CS数据只加载一次，close只加载一次
  2. 事件计算分批，但joined表(事件+收益)共享
  3. 轨迹/Enhanced/Critical IC共享同一个ret_df
  4. Replay按月分块，每月只计算需要的event

内存峰值: ~3GB (2.8M行 × ~50列 × 4字节)
"""
import sys
import gc
import time
import json
from datetime import datetime
from typing import Dict, List, Tuple
from itertools import combinations

import polars as pl
import numpy as np

sys.path.insert(0, "/home/falltree/zt-lab")

from core.path_guard import PathGuard

IC_THRESHOLD = 0.003
STABILITY_THRESHOLD = 0.45
MIN_SUPPORT = 15

_BULL_KW = ["oversold", "bounce", "decel_bull", "div_build_bull", "sync_bull",
            "compression_setup", "positive", "rising", "strong", "bullish", "surge",
            "above", "recovering", "trending", "golden"]
_BEAR_KW = ["overbought", "collapse", "decel_bear", "div_build_bear", "sync_bear",
            "negative", "falling", "weak", "bearish", "dry", "below",
            "exhausting", "decline", "extreme_high", "squeeze", "death"]


def _infer_direction(name):
    n = name.lower()
    for kw in _BULL_KW:
        if kw in n: return "bull"
    for kw in _BEAR_KW:
        if kw in n: return "bear"
    return "neutral"


def _infer_layer(name):
    if name.startswith("L3_"): return "L3"
    if name.startswith("L4_"): return "L4"
    if name.startswith("trj_"): return "TRAJ"
    return "L1L2"


def _file_year(path) -> int:
    for p in path.parts:
        if p.startswith("year="):
            return int(p.split("=")[1])
    return 0


def _compute_ic(df, ev_col, ret_col, min_n=30, min_active=3):
    valid = df.filter(
        pl.col(ret_col).is_not_null()
        & pl.col(ev_col).is_not_null()
        & pl.col(ev_col).is_finite()
    )
    if valid.height == 0:
        return 0.0, 0.0, 0
    daily = (
        valid.group_by("date")
        .agg([
            pl.corr(pl.col(ev_col).cast(pl.Float64), pl.col(ret_col).cast(pl.Float64), method="spearman").alias("_ic"),
            (pl.col(ev_col) > 0).sum().cast(pl.Int32).alias("_n_active"),
            pl.len().alias("_n_total"),
        ])
        .filter((pl.col("_n_total") >= min_n) & (pl.col("_n_active") >= min_active)
                & pl.col("_ic").is_not_null() & pl.col("_ic").is_finite())
    )
    support = daily.height
    if support < 5:
        return 0.0, 0.0, 0
    mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
    stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)
    return mean_ic, stability, support


def _compute_ic_batch(joined, event_cols, ret_col="fwd_ret_5d", min_active=3):
    """批量计算IC，返回结果列表"""
    results = []
    for ev in event_cols:
        ic, stability, support = _compute_ic(joined, ev, ret_col, min_active=min_active)
        if abs(ic) > 0.0005:
            results.append({
                "event_name": ev, "ic": round(ic, 6),
                "stability": round(stability, 4), "support": support,
                "layer": _infer_layer(ev), "direction": _infer_direction(ev),
            })
    return results


# ============================================================
# Step 1: 加载数据 (一次)
# ============================================================
def load_cs_with_close(years: int = 2) -> pl.DataFrame:
    print("\n" + "=" * 60)
    print("Step 1: Loading CS data + close + forward returns")
    print("=" * 60)

    cs_base = PathGuard.get_cs_path("daily")
    raw_base = PathGuard.get_raw_path("daily")
    cutoff_year = datetime.now().year - years

    cs_files = sorted(cs_base.glob("**/data.parquet"))
    recent_cs = [f for f in cs_files if _file_year(f) >= cutoff_year]
    print(f"  Loading {len(recent_cs)} CS partitions...")
    cs_dfs = [PathGuard.read_parquet(f) for f in recent_cs]
    cs_df = pl.concat(cs_dfs, how="diagonal_relaxed")
    del cs_dfs; gc.collect()

    raw_files = sorted(raw_base.glob("**/data.parquet"))
    recent_raw = [f for f in raw_files if _file_year(f) >= cutoff_year]
    print(f"  Loading {len(recent_raw)} raw partitions for close...")
    close_dfs = [PathGuard.read_parquet(f, columns=["symbol", "date", "close"]) for f in recent_raw]
    close_df = pl.concat(close_dfs, how="diagonal_relaxed")
    del close_dfs; gc.collect()

    cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
    del close_df; gc.collect()

    cs_df = cs_df.filter(pl.col("close").is_not_null())
    cs_df = cs_df.sort(["symbol", "date"])
    cs_df = cs_df.with_columns([
        (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1).alias("fwd_ret_5d"),
        (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1).alias("fwd_ret_1d"),
    ])

    print(f"  Final: {cs_df.height:,} rows, {cs_df['symbol'].n_unique()} symbols, "
          f"{cs_df['date'].min()} ~ {cs_df['date'].max()}")
    return cs_df


# ============================================================
# Step 2: 分阶段计算IC - 共享ret_df，分批join
# ============================================================
def compute_all_ic(cs_df: pl.DataFrame) -> pl.DataFrame:
    print("\n" + "=" * 60)
    print("Step 2: Computing event IC (memory-efficient)")
    print("=" * 60)

    # 共享的returns表
    ret_df = cs_df.select([
        pl.col("symbol").alias("code"), "date", "fwd_ret_5d"
    ]).filter(pl.col("fwd_ret_5d").is_not_null())

    all_ic = []

    # ---- Phase A: 轨迹特征IC (分批) ----
    print("\n  Phase A: Trajectory feature IC...")
    t0 = time.time()
    from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
    traj = TrajectoryEngine.compute(cs_df)
    feat_cols = [c for c in traj.columns if c not in ("date", "code")]
    print(f"    {len(feat_cols)} trajectory features computed")

    batch_size = 50
    for bs in range(0, len(feat_cols), batch_size):
        batch = feat_cols[bs:bs+batch_size]
        batch_traj = traj.select(["date", "code"] + batch)
        joined = batch_traj.join(ret_df, on=["date", "code"], how="inner")
        del batch_traj
        all_ic.extend(_compute_ic_batch(joined, batch, min_active=0))
        del joined; gc.collect()
        if (bs // batch_size) % 4 == 0:
            print(f"    Progress: {bs+len(batch)}/{len(feat_cols)}")

    del traj; gc.collect()
    print(f"    Trajectory IC: {sum(1 for r in all_ic if r['layer']=='TRAJ')} features ({time.time()-t0:.1f}s)")

    # ---- Phase B: Enhanced事件IC (分批) ----
    print("\n  Phase B: Enhanced event IC...")
    t0 = time.time()
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    events = EnhancedEventEngine.compute_events(cs_df)
    event_cols = [c for c in events.columns if c not in ("date", "code")]
    print(f"    {len(event_cols)} enhanced events computed")

    for bs in range(0, len(event_cols), batch_size):
        batch = event_cols[bs:bs+batch_size]
        batch_events = events.select(["date", "code"] + batch)
        joined = batch_events.join(ret_df, on=["date", "code"], how="inner")
        del batch_events
        all_ic.extend(_compute_ic_batch(joined, batch))
        del joined; gc.collect()
        if (bs // batch_size) % 3 == 0:
            print(f"    Progress: {bs+len(batch)}/{len(event_cols)}")

    del events; gc.collect()
    print(f"    Enhanced IC: {sum(1 for r in all_ic if r['layer']=='L1L2')} events ({time.time()-t0:.1f}s)")

    # ---- Phase C: Critical事件IC ----
    print("\n  Phase C: Critical event IC...")
    t0 = time.time()
    from trainer.genome.critical_event_engine import CriticalEventEngine
    critical = CriticalEventEngine.compute_events(cs_df)
    if not critical.is_empty():
        critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))
        pivoted = critical.pivot(on="event_name", index=["date", "code"],
                                values="intensity", aggregate_function="max")
        ev_cols = [c for c in pivoted.columns if c not in ("date", "code")]
        pivoted = pivoted.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
        joined = pivoted.join(ret_df, on=["date", "code"], how="inner")
        del pivoted; gc.collect()
        all_ic.extend(_compute_ic_batch(joined, ev_cols))
        del joined; gc.collect()
    del critical; gc.collect()
    print(f"    Critical IC: {sum(1 for r in all_ic if r['layer']=='L3')} events ({time.time()-t0:.1f}s)")

    if not all_ic:
        return pl.DataFrame()

    ic_df = pl.DataFrame(all_ic).sort("ic", descending=True)

    print("\n  Top 20 events by IC:")
    for row in ic_df.head(20).iter_rows(named=True):
        print(f"    {row['event_name']:50s} IC={row['ic']:+.4f}  "
              f"stab={row['stability']:.2f}  sup={row['support']:4d}  "
              f"{row['layer']}  {row['direction']}")

    for layer in ["L1L2", "L3", "TRAJ"]:
        layer_df = ic_df.filter(pl.col("layer") == layer)
        pos = layer_df.filter(pl.col("ic") > 0).height
        print(f"\n  {layer}: {layer_df.height} events, {pos} positive IC")

    return ic_df


# ============================================================
# Step 3: Genome → Embryo → Species
# ============================================================
def build_pipeline(ic_df, cs_df):
    print("\n" + "=" * 60)
    print("Step 3: Building Genome → Embryo → Species")
    print("=" * 60)

    positive = ic_df.filter(
        ((pl.col("layer") == "L1L2") & (pl.col("ic") > IC_THRESHOLD) & (pl.col("stability") > STABILITY_THRESHOLD) & (pl.col("support") >= MIN_SUPPORT))
        | ((pl.col("layer") == "L3") & (pl.col("ic") > IC_THRESHOLD * 0.5) & (pl.col("stability") > STABILITY_THRESHOLD * 0.8) & (pl.col("support") >= MIN_SUPPORT * 0.5))
        | ((pl.col("layer") == "TRAJ") & (pl.col("ic") > IC_THRESHOLD * 0.5) & (pl.col("stability") > STABILITY_THRESHOLD * 0.8) & (pl.col("support") >= MIN_SUPPORT * 0.5))
    )
    print(f"  Positive IC events: {positive.height}")

    combo_df = _discover_combos(positive, cs_df)
    print(f"  Combos: {combo_df.height}")

    genome_df = _build_genomes(positive, combo_df)
    print(f"  Genomes: {genome_df.height}")

    embryo_df = _build_embryos(genome_df)
    print(f"  Embryos: {embryo_df.height}")

    species_df = _build_species(embryo_df, ic_df)
    print(f"  Species: {species_df.height}")

    return positive, combo_df, genome_df, embryo_df, species_df


def _discover_combos(positive, cs_df):
    if positive.height < 2: return pl.DataFrame()
    event_ic_map = dict(positive.select("event_name", "ic").iter_rows())
    top_names = positive.sort("ic", descending=True).head(30).select("event_name").to_series().to_list()

    print(f"  Computing combo for top {len(top_names)} events...")
    ret_df = cs_df.select([pl.col("symbol").alias("code"), "date", "fwd_ret_5d"]).filter(pl.col("fwd_ret_5d").is_not_null())

    # 分3类计算宽表
    wide_fragments = []

    traj_names = [n for n in top_names if n.startswith("trj_")]
    if traj_names:
        from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
        traj = TrajectoryEngine.compute(cs_df)
        cols = ["date", "code"] + [c for c in traj_names if c in traj.columns]
        wide_fragments.append(traj.select(cols))
        del traj; gc.collect()

    enhanced_names = [n for n in top_names if not n.startswith("trj_") and not n.startswith("L3_")]
    if enhanced_names:
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        enhanced = EnhancedEventEngine.compute_events(cs_df)
        cols = ["date", "code"] + [c for c in enhanced_names if c in enhanced.columns]
        wide_fragments.append(enhanced.select(cols))
        del enhanced; gc.collect()

    critical_names = [n for n in top_names if n.startswith("L3_")]
    if critical_names:
        from trainer.genome.critical_event_engine import CriticalEventEngine
        critical = CriticalEventEngine.compute_events(cs_df)
        critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))
        pivoted = critical.pivot(on="event_name", index=["date", "code"], values="intensity", aggregate_function="max")
        ev_cols = [c for c in pivoted.columns if c not in ("date", "code")]
        pivoted = pivoted.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
        cols = ["date", "code"] + [c for c in critical_names if c in pivoted.columns]
        wide_fragments.append(pivoted.select(cols))
        del critical, pivoted; gc.collect()

    if not wide_fragments: return pl.DataFrame()

    wide = wide_fragments[0]
    for frag in wide_fragments[1:]:
        wide = wide.join(frag, on=["date", "code"], how="left")
    del wide_fragments; gc.collect()

    ev_cols = [c for c in wide.columns if c not in ("date", "code")]
    wide = wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])

    joined = wide.join(ret_df, on=["date", "code"], how="inner")
    del wide; gc.collect()

    available = [c for c in ev_cols if c in joined.columns]
    pairs = list(combinations(available, 2))
    print(f"  Evaluating {len(pairs)} combo pairs...")

    results = []
    batch_size = 20
    for bs in range(0, len(pairs), batch_size):
        batch = pairs[bs:bs+batch_size]
        and_exprs, labels = [], []
        for ev1, ev2 in batch:
            label = f"_combo_{ev1}__{ev2}"
            and_exprs.append(pl.min_horizontal([pl.col(ev1), pl.col(ev2)]).alias(label))
            labels.append((ev1, ev2, label))
        if not labels: continue
        batch_df = joined.with_columns(and_exprs)
        for ev1, ev2, label in labels:
            ic, stab, sup = _compute_ic(batch_df, label, "fwd_ret_5d", min_active=1)
            if sup < 5 or abs(ic) < IC_THRESHOLD: continue
            ic1, ic2 = abs(event_ic_map.get(ev1, 0)), abs(event_ic_map.get(ev2, 0))
            avg = (ic1 + ic2) / 2
            lift = abs(ic) / avg if avg > 0 else 0
            if lift < 1.0: continue
            results.append({
                "event_set": f"{ev1}+{ev2}", "ic": round(ic, 6),
                "stability": round(stab, 4), "support": sup,
                "lift": round(lift, 4), "n_events": 2,
                "direction": _infer_direction(ev1 + ev2),
                "fitness": round(0.35*abs(ic) + 0.25*stab + 0.20*min(sup/500,1) + 0.20*min(lift/2,1), 6),
            })

    del joined; gc.collect()
    if not results: return pl.DataFrame()
    return pl.DataFrame(results).sort("fitness", descending=True).head(50)


def _build_genomes(positive, combo_df):
    fragments = []
    if not positive.is_empty():
        single = positive.with_columns([
            pl.col("event_name").alias("event_set"), pl.lit(1.0).alias("lift"),
            (0.35*pl.col("ic").abs() + 0.25*pl.col("stability") + 0.20*(pl.col("support").cast(pl.Float64)/500).clip(0,1) + 0.20*0.5).alias("fitness"),
            pl.lit(1).alias("n_events"),
        ]).select(["event_set","ic","stability","support","lift","fitness","n_events","direction"])
        fragments.append(single)
    if not combo_df.is_empty():
        fragments.append(combo_df.select(["event_set","ic","stability","support","lift","fitness","n_events","direction"]))
    if not fragments: return pl.DataFrame()
    g = pl.concat(fragments, how="diagonal_relaxed").sort("fitness", descending=True).head(100)
    g = g.with_columns(pl.Series("genome_id", [f"GN_{i:04d}" for i in range(1, g.height+1)]))
    return g


def _build_embryos(genome_df):
    if genome_df.height < 1: return pl.DataFrame()
    top = genome_df.head(20).rows(named=True)
    results = []
    for i, g in enumerate(top):
        regime = "bull" if g["direction"]=="bull" else "bear" if g["direction"]=="bear" else "all"
        results.append({"embryo_id": f"EM_{i+1:04d}", "genome_ids": g["genome_id"],
                       "event_union": g["event_set"], "combined_ic": g["ic"],
                       "regime_affinity": regime, "fitness": g["fitness"]})
    for g1, g2 in list(combinations(top[:12], 2))[:30]:
        e1, e2 = set(g1["event_set"].split("+")), set(g2["event_set"].split("+"))
        eu = "+".join(sorted(e1|e2))
        ci = (g1["ic"]+g2["ic"])/2
        d = g1["direction"] if g1["direction"]!="neutral" else g2["direction"]
        regime = "bull" if d=="bull" else "bear" if d=="bear" else "all"
        fit = 0.4*abs(ci) + 0.3*(g1["fitness"]+g2["fitness"])/2 + 0.3*min(len(e1|e2)/6,1)
        results.append({"embryo_id": f"EM_{len(results)+1:04d}", "genome_ids": f"{g1['genome_id']}+{g2['genome_id']}",
                       "event_union": eu, "combined_ic": ci, "regime_affinity": regime, "fitness": fit})
    return pl.DataFrame(results).sort("fitness", descending=True).head(50)


def _build_species(embryo_df, ic_df):
    if embryo_df.is_empty(): return pl.DataFrame()
    results = []
    for row in embryo_df.iter_rows(named=True):
        events = row["event_union"].split("+")
        ic_map = {}
        for ev in events:
            m = ic_df.filter(pl.col("event_name")==ev)
            if not m.is_empty(): ic_map[ev] = float(m.select("ic").item())
        regimes = [row["regime_affinity"]] if row["regime_affinity"]!="all" else ["bull","bear","sideways","volatile"]
        for regime in regimes:
            results.append({"species_id": f"SP_{len(results)+1:04d}", "embryo_id": row["embryo_id"],
                          "regime": regime, "event_set": row["event_union"],
                          "event_ic_map": json.dumps(ic_map), "survival_score": row["fitness"],
                          "performance_score": row["combined_ic"], "fitness": row["fitness"], "active": True})
    return pl.DataFrame(results).sort("fitness", descending=True).head(20)


# ============================================================
# Step 4: Replay 2022-2026 (按月分块)
# ============================================================
def replay(species_df, ic_df, cs_df, start_year=2022, end_year=2026):
    print("\n" + "=" * 60)
    print(f"Step 4: Replay {start_year}-{end_year}")
    print("=" * 60)

    if species_df.is_empty():
        print("  No species for replay")
        return pl.DataFrame()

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
        print("  No event IC map")
        return pl.DataFrame()

    print(f"  Using {len(all_event_ic)} events from species")

    regime_map = _compute_regime_map(cs_df)

    all_dates = (
        cs_df.select("date").unique().sort("date")
        .filter((pl.col("date").dt.year() >= start_year) & (pl.col("date").dt.year() <= end_year))
        .to_series().to_list()
    )
    print(f"  Replay dates: {len(all_dates)} days")

    months = sorted(set((d.year, d.month) for d in all_dates))
    daily_results = []

    for yr, mo in months:
        try:
            month_result = _replay_month(yr, mo, cs_df, all_event_ic, regime_map, species_df)
            if not month_result.is_empty():
                daily_results.append(month_result)
        except Exception as e:
            print(f"  Month {yr}-{mo:02d}: FAILED - {e}")
            continue

        if mo % 3 == 0 and daily_results:
            all_so_far = pl.concat(daily_results, how="diagonal_relaxed")
            print(f"  Through {yr}-{mo:02d}: {all_so_far.height}d, mean diff = {all_so_far['diff'].mean():+.4f}%")
            del all_so_far

    if not daily_results:
        return pl.DataFrame()

    result_df = pl.concat(daily_results, how="diagonal_relaxed")

    print("\n" + "=" * 60)
    print("Replay Results:")
    print("=" * 60)
    print(f"  Total days: {result_df.height}")
    print(f"  Mean alpha: {result_df['alpha_ret'].mean():.4f}%")
    print(f"  Mean random: {result_df['random_ret'].mean():.4f}%")
    print(f"  Mean diff: {result_df['diff'].mean():.4f}%")
    win_rate = (result_df['diff'] > 0).mean() * 100
    print(f"  Win rate: {win_rate:.1f}%")

    for regime in ["bull", "bear", "sideways", "volatile"]:
        regime_df = result_df.filter(pl.col("regime") == regime)
        if regime_df.height > 0:
            print(f"  {regime}: {regime_df.height}d, diff={regime_df['diff'].mean():.4f}%, "
                  f"win={((regime_df['diff']>0).mean()*100):.1f}%")

    result_df = result_df.with_columns(pl.col("date").str.slice(0, 4).alias("year"))
    for year in sorted(result_df["year"].unique().to_list()):
        year_df = result_df.filter(pl.col("year") == year)
        print(f"  {year}: {year_df.height}d, diff={year_df['diff'].mean():.4f}%, "
              f"win={((year_df['diff']>0).mean()*100):.1f}%")

    return result_df


def _replay_month(yr, mo, cs_df, event_ic_map, regime_map, species_df):
    """按月replay - 加载当月+上月缓冲"""
    prev_mo = mo - 1 if mo > 1 else 12
    prev_yr = yr if mo > 1 else yr - 1

    month_cs = cs_df.filter(
        ((pl.col("date").dt.year() == yr) & (pl.col("date").dt.month() == mo))
        | ((pl.col("date").dt.year() == prev_yr) & (pl.col("date").dt.month() == prev_mo))
    )
    if month_cs.height == 0:
        return pl.DataFrame()

    needed_events = set(event_ic_map.keys())
    wide_fragments = []

    traj_names = [n for n in needed_events if n.startswith("trj_")]
    if traj_names:
        from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
        traj = TrajectoryEngine.compute(month_cs)
        traj = traj.filter((pl.col("date").dt.year() == yr) & (pl.col("date").dt.month() == mo))
        cols = ["date", "code"] + [c for c in traj_names if c in traj.columns]
        wide_fragments.append(traj.select(cols))
        del traj; gc.collect()

    enhanced_names = [n for n in needed_events if not n.startswith("trj_") and not n.startswith("L3_")]
    if enhanced_names:
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        enhanced = EnhancedEventEngine.compute_events(month_cs)
        enhanced = enhanced.filter((pl.col("date").dt.year() == yr) & (pl.col("date").dt.month() == mo))
        cols = ["date", "code"] + [c for c in enhanced_names if c in enhanced.columns]
        wide_fragments.append(enhanced.select(cols))
        del enhanced; gc.collect()

    critical_names = [n for n in needed_events if n.startswith("L3_")]
    if critical_names:
        from trainer.genome.critical_event_engine import CriticalEventEngine
        critical = CriticalEventEngine.compute_events(month_cs)
        critical = critical.filter((pl.col("date").dt.year() == yr) & (pl.col("date").dt.month() == mo))
        critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))
        pivoted = critical.pivot(on="event_name", index=["date", "code"], values="intensity", aggregate_function="max")
        ev_cols = [c for c in pivoted.columns if c not in ("date", "code")]
        pivoted = pivoted.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
        cols = ["date", "code"] + [c for c in critical_names if c in pivoted.columns]
        wide_fragments.append(pivoted.select(cols))
        del critical, pivoted; gc.collect()

    month_cs = month_cs.filter((pl.col("date").dt.year() == yr) & (pl.col("date").dt.month() == mo))

    if not wide_fragments:
        return pl.DataFrame()

    wide = wide_fragments[0]
    for frag in wide_fragments[1:]:
        wide = wide.join(frag, on=["date", "code"], how="left")
    del wide_fragments; gc.collect()

    ev_cols = [c for c in wide.columns if c not in ("date", "code")]
    wide = wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])

    dates = month_cs.select("date").unique().sort("date").to_series().to_list()
    results = []

    for dt in dates:
        day_cs = month_cs.filter(pl.col("date") == dt)
        day_events = wide.filter(pl.col("date") == dt)
        if day_cs.is_empty() or day_events.is_empty(): continue

        regime = regime_map.get(str(dt)[:7], "sideways")
        active = species_df.filter(pl.col("active") & (pl.col("regime") == regime))
        if active.is_empty():
            active = species_df.filter(pl.col("active"))
        if active.is_empty(): continue

        day_ic = {}
        for row in active.iter_rows(named=True):
            try:
                ic_map = json.loads(row["event_ic_map"])
                for ev, ic in ic_map.items():
                    if ev not in day_ic or abs(ic) > abs(day_ic[ev]):
                        day_ic[ev] = ic
            except Exception:
                pass
        if not day_ic: day_ic = event_ic_map

        available = {c: day_ic[c] for c in day_events.columns if c in day_ic and c not in ("date", "code")}
        if not available: continue

        score_exprs = [(pl.col(ev).fill_null(0.0) * ic).alias(f"_s_{ev}") for ev, ic in available.items() if ic != 0]
        if not score_exprs: continue

        scored = day_events.with_columns(score_exprs)
        sc = [c for c in scored.columns if c.startswith("_s_")]
        scored = scored.with_columns(pl.sum_horizontal(sc).alias("alpha_score"))

        alpha_df = day_cs.select([pl.col("symbol"), pl.col("fwd_ret_1d").alias("next_ret")]).join(
            scored.select(["code", "alpha_score"]), left_on="symbol", right_on="code", how="left"
        ).with_columns(pl.col("alpha_score").fill_null(0.0)).filter(pl.col("next_ret").is_not_null())

        if alpha_df.height < 20: continue

        top20 = alpha_df.sort("alpha_score", descending=True).head(20)
        random20 = alpha_df.sample(n=min(20, alpha_df.height), seed=42)
        alpha_ret = float(top20.select(pl.col("next_ret").mean()).item() or 0)
        random_ret = float(random20.select(pl.col("next_ret").mean()).item() or 0)

        results.append({
            "date": str(dt), "regime": regime,
            "alpha_ret": round(alpha_ret * 100, 4),
            "random_ret": round(random_ret * 100, 4),
            "diff": round((alpha_ret - random_ret) * 100, 4),
        })

    del wide; gc.collect()
    return pl.DataFrame(results) if results else pl.DataFrame()


def _compute_regime_map(cs_df):
    mkt_ret = (
        cs_df.sort(["symbol", "date"])
        .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
        .filter(pl.col("daily_ret").is_not_null())
        .group_by("date")
        .agg([pl.col("daily_ret").mean().alias("mkt_ret"), pl.col("daily_ret").std().alias("mkt_vol")])
        .sort("date")
    )
    regime_map = {}
    months = mkt_ret.with_columns([
        pl.col("date").dt.year().alias("yr"), pl.col("date").dt.month().alias("mo"),
    ]).group_by(["yr", "mo"]).agg([
        pl.col("mkt_ret").mean().alias("mean_ret"), pl.col("mkt_vol").mean().alias("mean_vol"),
    ])
    for row in months.iter_rows(named=True):
        key = f"{row['yr']}-{row['mo']:02d}"
        mr, mv = row["mean_ret"], row["mean_vol"]
        if mv and mv > 0.02: regime_map[key] = "volatile"
        elif mr and mr > 0.001: regime_map[key] = "bull"
        elif mr and mr < -0.001: regime_map[key] = "bear"
        else: regime_map[key] = "sideways"
    del mkt_ret; gc.collect()
    return regime_map


# ============================================================
# Main
# ============================================================
def main():
    t_start = time.time()

    # Step 1: 加载2年数据用于IC发现
    cs_df = load_cs_with_close(years=2)

    # Step 2: 分阶段计算IC
    ic_df = compute_all_ic(cs_df)

    # Step 3: 构建Genome → Embryo → Species
    positive, combo_df, genome_df, embryo_df, species_df = build_pipeline(ic_df, cs_df)

    # Step 4: Replay - 释放2年数据，加载5年数据
    del cs_df; gc.collect()
    cs_df_full = load_cs_with_close(years=5)
    replay_df = replay(species_df, ic_df, cs_df_full, 2022, 2026)

    # 保存
    output_dir = PathGuard.get_project_root() / "sandbox" / "debug"
    PathGuard.ensure_dir(output_dir)
    if not ic_df.is_empty():
        PathGuard.write_parquet(ic_df, output_dir / "full_event_ic.parquet")
    if not species_df.is_empty():
        PathGuard.write_parquet(species_df, output_dir / "full_species.parquet")
    if not replay_df.is_empty():
        PathGuard.write_parquet(replay_df, output_dir / "replay_2022_2026.parquet")

    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
