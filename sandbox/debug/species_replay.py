"""
ACOS 2.1 Genome-Embryo-Species v3 + Conditional IC Replay

核心改进:
  1. 用条件IC(regime-specific IC)分配species, 替代direction推断
  2. 每个事件在bull/bear/sideways/volatile下分别计算IC
  3. Species = 在特定regime下条件IC最高的事件集合
  4. Replay: 每日识别regime → 选择适配species → alpha = Σ(cond_ic × intensity)

流程:
  Genome = 正IC单事件 + 正IC combo事件
  Embryo = 按条件IC互补性分组的事件集合
  Species = 适配特定regime的Embryo, 用条件IC权重
"""
import sys
import gc
import time
import json
from itertools import combinations
from typing import Dict, List, Tuple

from pathlib import Path as _Path

import polars as pl
import numpy as np

sys.path.insert(0, "/home/falltree/zt-lab")

from core.path_guard import PathGuard

CACHE_DIR = PathGuard.get_project_root() / "sandbox" / "debug" / "event_cache"
OUTPUT_DIR = PathGuard.get_project_root() / "sandbox" / "debug"

REGIMES = ["bull", "bear", "sideways", "volatile"]
BATCH_SIZE = 40
COND_IC_MIN_SUPPORT = 5  # 条件IC最少需要5个交易日

# 名称缓存
_name_map_cache = None

def _load_name_map():
    """从通达信日线txt文件构建代码→名称映射"""
    global _name_map_cache
    if _name_map_cache is not None:
        return _name_map_cache

    name_map = {}
    raw_dir = _Path("/home/falltree/tdxraw/daily")
    if not raw_dir.exists():
        _name_map_cache = name_map
        return name_map

    for f in raw_dir.glob("*.txt"):
        try:
            fname = f.stem
            code = fname.split("#")[-1] if "#" in fname else ""
            if not code:
                continue
            with open(str(f), 'r', encoding='gbk', errors='ignore') as fh:
                first_line = fh.readline().strip()
                parts = first_line.split()
                if len(parts) >= 2:
                    name_map[code] = parts[1]
        except Exception:
            continue

    _name_map_cache = name_map
    return name_map


def _file_year(path) -> int:
    for p in path.parts:
        if p.startswith("year="):
            return int(p.split("=")[1])
    return 0


def _infer_layer(name):
    if name.startswith("L3_"):
        return "L3"
    if name.startswith("trj_"):
        return "TRAJ"
    return "L1L2"


def _compute_ic(df, ev_col, ret_col="fwd_ret_5d", min_n=20):
    """计算截面IC (Spearman rank correlation, 按日平均)"""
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
            pl.corr(pl.col(ev_col).cast(pl.Float64), pl.col(ret_col).cast(pl.Float64),
                    method="spearman").alias("_ic"),
            pl.len().alias("_n"),
        ])
        .filter(pl.col("_ic").is_not_null() & pl.col("_ic").is_finite() & (pl.col("_n") >= min_n))
    )
    support = daily.height
    if support < 3:
        return 0.0, 0.0, 0
    mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
    stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)
    return mean_ic, stability, support


# ============================================================
# Step 1: Build event pool (Genome)
# ============================================================
def build_event_pool():
    """从IC和Combo结果构建统一事件池 (Genome)"""
    print("\n" + "=" * 60)
    print("Step 1: Building event pool (Genome)")
    print("=" * 60)

    ic_df = PathGuard.read_parquet(OUTPUT_DIR / "synergy_event_ic.parquet")
    combo_df = PathGuard.read_parquet(OUTPUT_DIR / "synergy_combos.parquet")

    # 正IC单事件
    pos_singles = ic_df.filter(pl.col("ic") > 0.001).select([
        pl.col("event_name").alias("event"),
        pl.col("ic").alias("event_ic"),
        pl.col("stability"),
        pl.col("support"),
        pl.col("layer"),
        pl.lit("single").alias("source"),
    ])

    # 正IC combo (作为整体事件)
    pos_combos = combo_df.filter(pl.col("combo_ic") > 0.001)
    combo_events = []
    for row in pos_combos.iter_rows(named=True):
        combo_events.append({
            "event": f"{row['event_a']}+{row['event_b']}",
            "event_ic": row["combo_ic"],
            "stability": row["combo_stability"],
            "support": row["combo_support"],
            "layer": row["cross_layer"],
            "source": "combo",
            "event_a": row["event_a"],
            "event_b": row["event_b"],
        })

    combo_events_df = pl.DataFrame(combo_events) if combo_events else pl.DataFrame()

    if not combo_events_df.is_empty():
        pool = pl.concat([pos_singles, combo_events_df], how="diagonal_relaxed")
    else:
        pool = pos_singles

    pool = pool.sort("event_ic", descending=True)

    n_singles = pos_singles.height
    n_combos = combo_events_df.height if not combo_events_df.is_empty() else 0
    print(f"  Positive singles (IC>0.001): {n_singles}")
    print(f"  Positive combos (IC>0.001): {n_combos}")
    print(f"  Total genome pool: {pool.height}")

    # IC分布
    for threshold in [0.005, 0.01, 0.02, 0.05]:
        n = pool.filter(pl.col("event_ic") > threshold).height
        print(f"    IC>{threshold}: {n}")

    return pool, ic_df, combo_df


# ============================================================
# Step 2: Compute regime labels from cached data
# ============================================================
def compute_regime_labels():
    """从缓存的ret_df计算市场regime标签"""
    print("\n" + "=" * 60)
    print("Step 2: Computing regime labels")
    print("=" * 60)

    ret_df = PathGuard.read_parquet(CACHE_DIR / "ret_df.parquet")
    print(f"  ret_df: {ret_df.height:,} rows, {ret_df['date'].n_unique()} dates")

    # 市场日级统计
    mkt_daily = (
        ret_df.group_by("date")
        .agg([
            pl.col("fwd_ret_5d").mean().alias("mkt_ret"),
            pl.col("fwd_ret_5d").std().alias("mkt_vol"),
            pl.len().alias("n_stocks"),
        ])
        .sort("date")
    )

    # 滚动20日平滑
    mkt_daily = mkt_daily.with_columns([
        pl.col("mkt_ret").rolling_mean(20).alias("mkt_ret_smooth"),
        pl.col("mkt_vol").rolling_mean(20).alias("mkt_vol_smooth"),
    ])

    # 分位数阈值
    vol_q75 = mkt_daily.select(pl.col("mkt_vol_smooth").quantile(0.75)).item() or 0.02
    ret_q75 = mkt_daily.select(pl.col("mkt_ret_smooth").quantile(0.75)).item() or 0.001
    ret_q25 = mkt_daily.select(pl.col("mkt_ret_smooth").quantile(0.25)).item() or -0.001

    print(f"  Thresholds: vol_q75={vol_q75:.4f}, ret_q75={ret_q75:.4f}, ret_q25={ret_q25:.4f}")

    # 分类
    regime_df = mkt_daily.with_columns(
        pl.when(pl.col("mkt_vol_smooth") > vol_q75).then(pl.lit("volatile"))
        .when(pl.col("mkt_ret_smooth") > ret_q75).then(pl.lit("bull"))
        .when(pl.col("mkt_ret_smooth") < ret_q25).then(pl.lit("bear"))
        .otherwise(pl.lit("sideways"))
        .alias("regime")
    ).select(["date", "regime"])

    # 分布
    counts = regime_df.group_by("regime").len().sort("regime")
    for row in counts.iter_rows(named=True):
        print(f"    {row['regime']}: {row['len']} days")

    del ret_df, mkt_daily; gc.collect()
    return regime_df


# ============================================================
# Step 3: Compute conditional IC for each event under each regime
# ============================================================
def compute_conditional_ic(pool, regime_df):
    """计算每个事件在每个regime下的条件IC"""
    print("\n" + "=" * 60)
    print("Step 3: Computing conditional IC")
    print("=" * 60)

    # 加载ret_df + regime标签
    ret_df = PathGuard.read_parquet(CACHE_DIR / "ret_df.parquet")
    ret_with_regime = ret_df.join(regime_df, on="date", how="inner")
    del ret_df; gc.collect()

    # 收集所有需要的独立事件名 (单事件 + combo的子事件)
    single_events = pool.filter(pl.col("source") == "single")["event"].to_list()

    combo_events = pool.filter(pl.col("source") == "combo")
    individual_from_combos = set()
    if not combo_events.is_empty() and "event_a" in combo_events.columns:
        for row in combo_events.iter_rows(named=True):
            individual_from_combos.add(row["event_a"])
            individual_from_combos.add(row["event_b"])

    all_individual = list(set(single_events) | individual_from_combos)
    print(f"  Total individual events to compute: {len(all_individual)}")

    # 按层分类
    traj_events = [e for e in all_individual if e.startswith("trj_")]
    l12_events = [e for e in all_individual if not e.startswith("trj_") and not e.startswith("L3_")]
    l3_events = [e for e in all_individual if e.startswith("L3_")]
    print(f"  TRAJ: {len(traj_events)}, L1L2: {len(l12_events)}, L3: {len(l3_events)}")

    cond_ic_results = []

    # 处理TRAJ (从traj_discrete.parquet)
    if traj_events:
        _compute_cond_ic_batched(
            CACHE_DIR / "traj_discrete.parquet",
            traj_events, ret_with_regime, cond_ic_results, "TRAJ"
        )

    # 处理L1L2 (从enhanced.parquet)
    if l12_events:
        _compute_cond_ic_batched(
            CACHE_DIR / "enhanced.parquet",
            l12_events, ret_with_regime, cond_ic_results, "L1L2"
        )

    # 处理L3 (从critical.parquet)
    if l3_events:
        _compute_cond_ic_batched(
            CACHE_DIR / "critical.parquet",
            l3_events, ret_with_regime, cond_ic_results, "L3"
        )

    del ret_with_regime; gc.collect()

    if not cond_ic_results:
        print("  No conditional IC results!")
        return pl.DataFrame()

    cond_ic_df = pl.DataFrame(cond_ic_results)

    print(f"\n  Conditional IC computed for {cond_ic_df.height} events")
    for regime in REGIMES:
        col = f"ic_{regime}"
        if col in cond_ic_df.columns:
            pos = cond_ic_df.filter(pl.col(col) > 0).height
            top3 = cond_ic_df.sort(col, descending=True).head(3)
            print(f"  {regime}: {pos} events with positive cond IC")
            for row in top3.iter_rows(named=True):
                print(f"    {row['event']}: {row[col]:.4f}")

    return cond_ic_df


def _compute_cond_ic_batched(cache_path, event_names, ret_with_regime, results, layer_name):
    """从缓存文件分批计算条件IC"""
    import pyarrow.parquet as pq
    try:
        schema = pq.read_schema(cache_path)
        available = set(schema.names)
    except Exception:
        print(f"    Cannot read schema from {cache_path}")
        return

    valid_events = [e for e in event_names if e in available]
    print(f"  {layer_name}: {len(valid_events)}/{len(event_names)} events available in cache")

    if not valid_events:
        return

    for bs in range(0, len(valid_events), BATCH_SIZE):
        batch = valid_events[bs:bs + BATCH_SIZE]
        batch_df = PathGuard.read_parquet(cache_path, columns=["date", "code"] + batch)
        joined = batch_df.join(ret_with_regime, on=["date", "code"], how="inner")
        del batch_df; gc.collect()

        for ev in batch:
            row = {"event": ev, "layer": layer_name}
            for regime in REGIMES:
                regime_data = joined.filter(pl.col("regime") == regime)
                n_dates = regime_data.select(pl.col("date").n_unique()).item()
                if n_dates < COND_IC_MIN_SUPPORT:
                    row[f"ic_{regime}"] = 0.0
                    row[f"sup_{regime}"] = 0
                else:
                    ic, stab, sup = _compute_ic(regime_data, ev, "fwd_ret_5d", min_n=10)
                    row[f"ic_{regime}"] = round(ic, 6)
                    row[f"sup_{regime}"] = sup
            results.append(row)

        del joined; gc.collect()

        if (bs // BATCH_SIZE) % 3 == 0:
            print(f"    Progress: {bs + len(batch)}/{len(valid_events)}")


# ============================================================
# Step 4: Build Species using conditional IC
# ============================================================
def build_species(pool, cond_ic_df, combo_df):
    """用条件IC构建Species

    策略:
    - 对每个regime, 选条件IC最高的事件
    - 考虑regime affinity: ic_target - mean(ic_other)
    - 单事件用条件IC权重, combo用整体combo IC
    """
    _SPECIES_NAMES = {
        "bull": "牛市猎手", "bear": "熊市守护",
        "sideways": "震荡适应", "volatile": "波动收割",
        "all": "通用物种",
    }
    _STRATEGY_TYPES = {
        "bull": "Hunter", "bear": "Guardian",
        "sideways": "Citizen", "volatile": "Explorer",
        "all": "Citizen",
    }

    print("\n" + "=" * 60)
    print("Step 4: Building Species with conditional IC")
    print("=" * 60)

    if cond_ic_df.is_empty():
        print("  No conditional IC data, falling back to overall IC")
        return _build_species_fallback(pool)

    # 计算regime affinity
    affinity_rows = []
    for row in cond_ic_df.iter_rows(named=True):
        ev = row["event"]
        ics = {}
        for r in REGIMES:
            ics[r] = row.get(f"ic_{r}", 0) or 0

        best_regime = max(ics, key=ics.get)
        best_ic = ics[best_regime]
        other_ics = [ics[r] for r in REGIMES if r != best_regime]
        mean_other = np.mean(other_ics) if other_ics else 0
        affinity = best_ic - mean_other  # 特异性: 目标regime IC - 其他regime平均IC

        affinity_rows.append({
            "event": ev,
            "best_regime": best_regime,
            "best_ic": best_ic,
            "affinity": round(affinity, 6),
            **{f"ic_{r}": ics[r] for r in REGIMES},
        })

    affinity_df = pl.DataFrame(affinity_rows)

    # 构建combo的条件IC映射
    # combo的条件IC = 其子事件在目标regime下条件IC的平均 (近似)
    combo_cond_ic = {}
    if not combo_df.is_empty() and "event_a" in combo_df.columns:
        ic_lookup = dict(zip(affinity_df["event"].to_list(),
                             {r: affinity_df[f"ic_{r}"].to_list() for r in REGIMES}))
        # Build event -> {regime: ic} map
        ev_regime_ic = {}
        for row in affinity_df.iter_rows(named=True):
            ev_regime_ic[row["event"]] = {r: row[f"ic_{r}"] for r in REGIMES}

        for row in combo_df.filter(pl.col("combo_ic") > 0.005).iter_rows(named=True):
            combo_name = f"{row['event_a']}+{row['event_b']}"
            a_ic = ev_regime_ic.get(row["event_a"], {r: 0 for r in REGIMES})
            b_ic = ev_regime_ic.get(row["event_b"], {r: 0 for r in REGIMES})
            combo_cond_ic[combo_name] = {
                r: (a_ic.get(r, 0) + b_ic.get(r, 0)) / 2 for r in REGIMES
            }

    # 构建species
    SPECIES_SIZE = 15  # 每个species最多15个单事件 (精简, 减少噪音)
    IC_THRESHOLD = 0.005  # 条件IC最低阈值 (提高, 过滤弱事件)
    MAX_COMBOS = 5  # 每个species最多5个combo
    species_list = []

    for regime in REGIMES:
        ic_col = f"ic_{regime}"

        # 选择在该regime下条件IC最高的事件
        candidates = affinity_df.filter(
            pl.col(ic_col) > IC_THRESHOLD
        ).sort(ic_col, descending=True)

        # 优先选affinity > 0的事件 (对该regime有特异性)
        specific = candidates.filter(pl.col("affinity") > 0)
        general = candidates.filter(pl.col("affinity") <= 0)

        # 先选特异性事件, 再补充通用事件
        selected = specific.head(SPECIES_SIZE)
        if selected.height < SPECIES_SIZE:
            remaining = general.head(SPECIES_SIZE - selected.height)
            if remaining.height > 0:
                selected = pl.concat([selected, remaining], how="diagonal_relaxed")

        if selected.height == 0:
            # 放宽: 选top by conditional IC regardless of threshold
            selected = affinity_df.sort(ic_col, descending=True).head(10)

        # 构建event_ic_map (单事件用条件IC)
        ev_ic = {}
        ev_overall_ic = {}  # 整体IC, 用于blended weight
        combo_members = {}  # combo_name -> [event_a, event_b]
        for row in selected.iter_rows(named=True):
            ev_ic[row["event"]] = row[ic_col]
            # 整体IC = 4个regime条件IC的加权平均
            ev_overall_ic[row["event"]] = np.mean([row.get(f"ic_{r}", 0) or 0 for r in REGIMES])

        # 添加适配该regime的combo事件
        n_combos_added = 0
        for combo_name, regime_ics in combo_cond_ic.items():
            if regime_ics.get(regime, 0) > IC_THRESHOLD and n_combos_added < MAX_COMBOS:
                # combo权重用整体combo IC (更准确)
                combo_row = combo_df.filter(
                    (pl.col("event_a") + pl.lit("+") + pl.col("event_b")) == pl.lit(combo_name)
                )
                if not combo_row.is_empty():
                    combo_ic_val = combo_row.select("combo_ic").item()
                    ev_ic[combo_name] = combo_ic_val
                    # 记录combo的子事件
                    ea = combo_row.select("event_a").item()
                    eb = combo_row.select("event_b").item()
                    combo_members[combo_name] = [ea, eb]
                    n_combos_added += 1

        species_list.append({
            "species_id": f"SP_{regime.upper()}",
            "species_name": _SPECIES_NAMES.get(regime, regime),
            "strategy_type": _STRATEGY_TYPES.get(regime, "balanced"),
            "regime": regime,
            "event_ic_map": json.dumps(ev_ic),
            "event_overall_ic_map": json.dumps(ev_overall_ic),
            "combo_members": json.dumps(combo_members),
            "genome_ids": ",".join(list(ev_ic.keys())[:5]),
            "n_events": len(ev_ic),
            "n_singles": len(ev_ic) - len(combo_members),
            "n_combos": len(combo_members),
            "mean_ic": np.mean(list(ev_ic.values())) if ev_ic else 0,
            "top_events": "+".join(list(ev_ic.keys())[:5]),
        })

    # Universal species: 用各regime下最好的事件
    all_best = {}
    for regime in REGIMES:
        ic_col = f"ic_{regime}"
        top = affinity_df.sort(ic_col, descending=True).head(8)
        for row in top.iter_rows(named=True):
            ev = row["event"]
            ic_val = row[ic_col]
            if ev not in all_best or ic_val > all_best[ev]:
                all_best[ev] = ic_val

    # 按IC排序取top
    sorted_best = sorted(all_best.items(), key=lambda x: x[1], reverse=True)[:SPECIES_SIZE]
    ev_ic_univ = dict(sorted_best)
    ev_overall_ic_univ = {ev: ic for ev, ic in ev_ic_univ.items()}  # universal用自身IC

    species_list.append({
        "species_id": "SP_UNIVERSAL",
        "species_name": "通用物种",
        "strategy_type": "Citizen",
        "regime": "all",
        "event_ic_map": json.dumps(ev_ic_univ),
        "event_overall_ic_map": json.dumps(ev_overall_ic_univ),
        "combo_members": json.dumps({}),
        "genome_ids": ",".join(list(ev_ic_univ.keys())[:5]),
        "n_events": len(ev_ic_univ),
        "n_singles": len(ev_ic_univ),
        "n_combos": 0,
        "mean_ic": np.mean(list(ev_ic_univ.values())) if ev_ic_univ else 0,
        "top_events": "+".join(list(ev_ic_univ.keys())[:5]),
    })

    species_df = pl.DataFrame(species_list)

    print(f"\n  Total species: {species_df.height}")
    for row in species_df.iter_rows(named=True):
        print(f"  {row['species_id']}: regime={row['regime']}, "
              f"{row['n_singles']} singles + {row['n_combos']} combos = {row['n_events']} events, "
              f"mean_ic={row['mean_ic']:.4f}")
        print(f"    Top: {row['top_events'][:120]}")

    return species_df


def _build_species_fallback(pool):
    """当没有条件IC时, 用全局IC回退"""
    print("  Using fallback: overall IC based species")

    top_events = pool.filter(pl.col("event_ic") > 0.005).sort("event_ic", descending=True).head(30)
    ev_ic = dict(zip(top_events["event"].to_list(), top_events["event_ic"].to_list()))

    species_df = pl.DataFrame([{
        "species_id": "SP_FALLBACK",
        "regime": "all",
        "event_ic_map": json.dumps(ev_ic),
        "event_overall_ic_map": json.dumps(ev_ic),
        "combo_members": json.dumps({}),
        "n_events": len(ev_ic),
        "n_singles": len(ev_ic),
        "n_combos": 0,
        "mean_ic": np.mean(list(ev_ic.values())) if ev_ic else 0,
        "top_events": "+".join(list(ev_ic.keys())[:5]),
    }])

    return species_df


# ============================================================
# Step 5: Regime-Aware Replay 2022-2026
# ============================================================
def replay(species_df, start_year=2022, end_year=2026):
    print("\n" + "=" * 60)
    print(f"Step 5: Regime-Aware Replay {start_year}-{end_year}")
    print("=" * 60)

    if species_df.is_empty():
        print("  No species!")
        return pl.DataFrame()

    # 收集所有需要的事件
    all_event_ic = {}
    all_event_overall_ic = {}
    all_combo_members = {}
    for row in species_df.iter_rows(named=True):
        try:
            ev_map = json.loads(row["event_ic_map"])
            for ev, ic_val in ev_map.items():
                if ev not in all_event_ic or abs(ic_val) > abs(all_event_ic[ev]):
                    all_event_ic[ev] = ic_val
        except Exception:
            pass
        try:
            ov_map = json.loads(row["event_overall_ic_map"])
            for ev, ic_val in ov_map.items():
                if ev not in all_event_overall_ic or abs(ic_val) > abs(all_event_overall_ic[ev]):
                    all_event_overall_ic[ev] = ic_val
        except Exception:
            pass
        try:
            cm = json.loads(row["combo_members"])
            all_combo_members.update(cm)
        except Exception:
            pass

    # 收集所有独立事件名 (combo拆开)
    individual_events = set()
    for ev in all_event_ic:
        if ev in all_combo_members:
            individual_events.update(all_combo_members[ev])
        else:
            individual_events.add(ev)

    print(f"  Total events in species: {len(all_event_ic)} ({len(individual_events)} individual)")

    # 按regime分组species
    regime_species = {}
    for row in species_df.iter_rows(named=True):
        r = row["regime"]
        if r not in regime_species:
            regime_species[r] = []
        regime_species[r].append(row)

    # 逐年处理
    daily_results = []
    top20_details = []  # 每日top20选股明细

    for year in range(start_year, end_year + 1):
        print(f"\n  Processing year {year}...")
        t0 = time.time()

        cs_base = PathGuard.get_cs_path("daily")
        raw_base = PathGuard.get_raw_path("daily")
        cs_files = sorted(cs_base.glob("**/data.parquet"))
        raw_files = sorted(raw_base.glob("**/data.parquet"))

        year_cs = [f for f in cs_files if _file_year(f) == year]
        year_raw = [f for f in raw_files if _file_year(f) == year]

        if not year_cs:
            continue

        cs_dfs = [PathGuard.read_parquet(f) for f in year_cs]
        cs_df = pl.concat(cs_dfs, how="diagonal_relaxed")
        del cs_dfs; gc.collect()

        raw_dfs = [PathGuard.read_parquet(f, columns=["symbol", "date", "close"]) for f in year_raw]
        close_df = pl.concat(raw_dfs, how="diagonal_relaxed")
        del raw_dfs; gc.collect()

        cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
        del close_df; gc.collect()
        cs_df = cs_df.filter(pl.col("close").is_not_null())
        cs_df = cs_df.sort(["symbol", "date"])
        cs_df = cs_df.with_columns([
            (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1).alias("fwd_ret_1d"),
        ])

        # 计算独立事件宽表
        event_wide = _compute_events_for_replay(cs_df, individual_events)
        if event_wide.is_empty():
            del cs_df; gc.collect()
            continue

        # 添加combo列: min(A, B)
        combo_cols = []
        for combo_name, members in all_combo_members.items():
            if combo_name in all_event_ic and len(members) == 2:
                a, b = members
                if a in event_wide.columns and b in event_wide.columns:
                    event_wide = event_wide.with_columns(
                        pl.min_horizontal([pl.col(a), pl.col(b)]).cast(pl.Float32).alias(combo_name)
                    )
                    combo_cols.append(combo_name)

        print(f"    Event wide: {event_wide.height:,} rows, {len(event_wide.columns)} cols "
              f"({len(combo_cols)} combos)")

        # Regime识别 (滚动20日)
        mkt_daily = (
            cs_df.sort(["symbol", "date"])
            .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
            .filter(pl.col("daily_ret").is_not_null())
            .group_by("date")
            .agg([
                pl.col("daily_ret").mean().alias("mkt_ret"),
                pl.col("daily_ret").std().alias("mkt_vol"),
            ])
            .sort("date")
        )

        mkt_daily = mkt_daily.with_columns([
            pl.col("mkt_ret").rolling_mean(20).alias("mkt_ret_smooth"),
            pl.col("mkt_vol").rolling_mean(20).alias("mkt_vol_smooth"),
        ])

        vol_q75 = mkt_daily.select(pl.col("mkt_vol_smooth").quantile(0.75)).item() or 0.02
        ret_q75 = mkt_daily.select(pl.col("mkt_ret_smooth").quantile(0.75)).item() or 0.001
        ret_q25 = mkt_daily.select(pl.col("mkt_ret_smooth").quantile(0.25)).item() or -0.001

        regime_map = {}
        regime_counts = {"bull": 0, "bear": 0, "sideways": 0, "volatile": 0}
        for row in mkt_daily.iter_rows(named=True):
            dt = str(row["date"])
            mr = row["mkt_ret_smooth"]
            mv = row["mkt_vol_smooth"]
            if mr is None or mv is None:
                regime_map[dt] = "sideways"
                regime_counts["sideways"] += 1
                continue
            if mv > vol_q75:
                regime_map[dt] = "volatile"
                regime_counts["volatile"] += 1
            elif mr > ret_q75:
                regime_map[dt] = "bull"
                regime_counts["bull"] += 1
            elif mr < ret_q25:
                regime_map[dt] = "bear"
                regime_counts["bear"] += 1
            else:
                regime_map[dt] = "sideways"
                regime_counts["sideways"] += 1

        print(f"    Regime: {regime_counts}")
        del mkt_daily; gc.collect()

        # 每日replay
        all_dates = (
            cs_df.select("date").unique().sort("date")
            .filter(pl.col("date").dt.year() == year)
            .to_series().to_list()
        )

        # 上榜天数追踪: symbol → {dates_in_top20}
        top20_history = {}  # symbol → set of date strings

        for dt in all_dates:
            dt_str = str(dt)
            day_cs = cs_df.filter(pl.col("date") == dt)
            day_ev = event_wide.filter(pl.col("date") == dt)
            if day_cs.is_empty() or day_ev.is_empty():
                continue

            regime = regime_map.get(dt_str, "sideways")

            # 选择适配物种: regime-specific + universal (始终合并)
            # 但bull regime只用universal (bull-specific事件太弱, 引入噪音)
            if regime == "bull":
                active_species = list(regime_species.get("all", []))
            else:
                active_species = list(regime_species.get(regime, []))
                universal_sp = regime_species.get("all", [])
                active_species.extend(universal_sp)
            if not active_species:
                for sp_list in regime_species.values():
                    active_species.extend(sp_list)

            # 合并活跃物种的事件IC (blended: 0.5×条件IC + 0.5×整体IC)
            day_cond_ic = {}
            day_overall_ic = {}
            for sp in active_species:
                try:
                    ev_map = json.loads(sp["event_ic_map"])
                    for ev, ic_val in ev_map.items():
                        if ev not in day_cond_ic or abs(ic_val) > abs(day_cond_ic[ev]):
                            day_cond_ic[ev] = ic_val
                except Exception:
                    pass
                try:
                    ov_map = json.loads(sp["event_overall_ic_map"])
                    for ev, ic_val in ov_map.items():
                        if ev not in day_overall_ic or abs(ic_val) > abs(day_overall_ic[ev]):
                            day_overall_ic[ev] = ic_val
                except Exception:
                    pass

            # Blended weight: 0.5 × conditional_ic + 0.5 × overall_ic
            day_ic = {}
            for ev in set(list(day_cond_ic.keys()) + list(day_overall_ic.keys())):
                cond = day_cond_ic.get(ev, 0)
                overall = day_overall_ic.get(ev, 0)
                day_ic[ev] = 0.5 * cond + 0.5 * overall

            if not day_ic:
                day_ic = all_event_ic

            # 计算alpha_score = Σ(ic × intensity)
            avail = {c: day_ic[c] for c in day_ev.columns
                     if c in day_ic and c not in ("date", "code")}
            if not avail:
                continue

            score_exprs = [
                (pl.col(ev).fill_null(0.0) * ic_val).alias(f"_s_{ev}")
                for ev, ic_val in avail.items() if ic_val != 0
            ]
            if not score_exprs:
                continue

            scored = day_ev.with_columns(score_exprs)
            sc = [c for c in scored.columns if c.startswith("_s_")]
            scored = scored.with_columns(pl.sum_horizontal(sc).alias("alpha_score"))

            alpha_df = day_cs.select([
                pl.col("symbol"), pl.col("fwd_ret_1d").alias("next_ret")
            ]).join(
                scored.select(["code", "alpha_score"]),
                left_on="symbol", right_on="code", how="left"
            ).with_columns(
                pl.col("alpha_score").fill_null(0.0)
            ).filter(pl.col("next_ret").is_not_null())

            if alpha_df.height < 20:
                continue

            top20 = alpha_df.sort("alpha_score", descending=True).head(20)
            random20 = alpha_df.sample(n=min(20, alpha_df.height), seed=42)
            a_ret = float(top20.select(pl.col("next_ret").mean()).item() or 0)
            r_ret = float(random20.select(pl.col("next_ret").mean()).item() or 0)

            daily_results.append({
                "date": dt_str, "regime": regime,
                "alpha_ret": round(a_ret * 100, 4),
                "random_ret": round(r_ret * 100, 4),
                "diff": round((a_ret - r_ret) * 100, 4),
                "n_events": len(avail),
                "species_used": regime,
            })

            # 更新上榜历史
            top20_syms = top20["symbol"].to_list()
            for sym in top20_syms:
                if sym not in top20_history:
                    top20_history[sym] = set()
                top20_history[sym].add(dt_str)

            # 计算上榜天数 (consecutive_days, total_days, is_new)
            # 近20个交易日内: consecutive=连续上榜天数, total=总上榜天数
            recent_dates = [str(d) for d in all_dates if str(d) <= dt_str][-20:]
            is_new_list = []
            consecutive_list = []
            total_list = []
            for sym in top20_syms:
                hist = top20_history.get(sym, set())
                # 近20日总上榜天数
                total = sum(1 for d in recent_dates if d in hist)
                # 连续上榜天数 (从当前日往前数)
                consecutive = 0
                for d in reversed(recent_dates):
                    if d in hist:
                        consecutive += 1
                    else:
                        break
                is_new_list.append(total == 1)
                consecutive_list.append(consecutive)
                total_list.append(total)

            # 输出每日top20选股明细
            _SPECIES_NAMES = {
                "bull": "牛市猎手", "bear": "熊市守护",
                "sideways": "震荡适应", "volatile": "波动收割",
            }
            sp_display = _SPECIES_NAMES.get(regime, regime)
            sp_id = f"SP_{regime.upper()}"

            top20_rows = top20.select([
                pl.lit(dt_str).alias("date"),
                pl.col("symbol").alias("symbol"),
                pl.col("alpha_score").alias("score"),
                pl.col("next_ret").alias("fwd_ret_1d"),
            ]).with_columns([
                (pl.arange(1, pl.len() + 1)).alias("rank"),
                pl.lit(regime).alias("regime"),
                pl.lit(sp_id).alias("species_id"),
                pl.lit(sp_display).alias("species_name"),
                pl.lit(f'["{sp_id}"]').alias("contributing_species"),
                pl.Series("is_new", is_new_list),
                pl.Series("consecutive_days", consecutive_list),
                pl.Series("total_days", total_list),
            ])

            # 添加股票名称
            name_map = _load_name_map()
            if name_map:
                syms = top20_rows["symbol"].to_list()
                names = [name_map.get(s, "") for s in syms]
                top20_rows = top20_rows.with_columns(pl.Series("name", names))

            top20_details.append(top20_rows)

        del cs_df, event_wide; gc.collect()

        year_diffs = [r["diff"] for r in daily_results if r["date"].startswith(str(year))]
        if year_diffs:
            print(f"    {year}: {len(year_diffs)}d, diff={np.mean(year_diffs):+.4f}% "
                  f"win={sum(1 for d in year_diffs if d > 0) / len(year_diffs) * 100:.1f}% "
                  f"({time.time() - t0:.1f}s)")

    if not daily_results:
        return pl.DataFrame()

    result_df = pl.DataFrame(daily_results)

    print("\n" + "=" * 60)
    print("Replay Results:")
    print("=" * 60)
    print(f"  Total days: {result_df.height}")
    print(f"  Mean alpha: {result_df['alpha_ret'].mean():.4f}%")
    print(f"  Mean random: {result_df['random_ret'].mean():.4f}%")
    print(f"  Mean diff: {result_df['diff'].mean():.4f}%")
    print(f"  Win rate: {(result_df['diff'] > 0).mean() * 100:.1f}%")

    print("\n  By Regime:")
    for regime in REGIMES:
        rd = result_df.filter(pl.col("regime") == regime)
        if rd.height > 0:
            print(f"    {regime}: {rd.height}d, diff={rd['diff'].mean():.4f}%, "
                  f"win={(rd['diff'] > 0).mean() * 100:.1f}%")

    print("\n  By Year:")
    result_df = result_df.with_columns(pl.col("date").str.slice(0, 4).alias("year"))
    for year in sorted(result_df["year"].unique().to_list()):
        yd = result_df.filter(pl.col("year") == year)
        print(f"    {year}: {yd.height}d, diff={yd['diff'].mean():.4f}%, "
              f"win={(yd['diff'] > 0).mean() * 100:.1f}%")

    # 合并top20明细
    top20_df = pl.DataFrame()
    if top20_details:
        top20_df = pl.concat(top20_details, how="diagonal_relaxed")
        print(f"\n  Top20 details: {top20_df.height} rows, {top20_df['date'].n_unique()} dates")

    return result_df, top20_df


def _compute_events_for_replay(cs_df, individual_events):
    """为replay计算独立事件宽表"""
    need_traj = any(e.startswith("trj_") for e in individual_events)
    need_enhanced = any(not e.startswith("trj_") and not e.startswith("L3_") for e in individual_events)
    need_critical = any(e.startswith("L3_") for e in individual_events)

    wide_frags = []

    if need_traj:
        try:
            from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
            traj = TrajectoryEngine.compute(cs_df)

            # 需要的列: 原始连续特征 + HI/LO离散化
            for ev in list(individual_events):
                if ev.endswith("_HI") or ev.endswith("_LO"):
                    orig = ev.replace("_HI", "").replace("_LO", "")
                    if orig in traj.columns and ev not in traj.columns:
                        q75 = traj.select(pl.col(orig).quantile(0.75)).item()
                        q25 = traj.select(pl.col(orig).quantile(0.25)).item()
                        if q75 is not None and q25 is not None and q75 != q25:
                            if ev.endswith("_HI"):
                                traj = traj.with_columns(
                                    pl.when(pl.col(orig) > q75).then(1.0).otherwise(0.0)
                                    .cast(pl.Float32).alias(ev))
                            else:
                                traj = traj.with_columns(
                                    pl.when(pl.col(orig) < q25).then(1.0).otherwise(0.0)
                                    .cast(pl.Float32).alias(ev))

            avail_traj = [c for c in individual_events if c in traj.columns]
            if avail_traj:
                wide_frags.append(traj.select(["date", "code"] + avail_traj))
            del traj; gc.collect()
        except Exception as e:
            print(f"    Trajectory failed: {e}")

    if need_enhanced:
        try:
            from trainer.genome.enhanced_event_engine import EnhancedEventEngine
            events = EnhancedEventEngine.compute_events(cs_df)
            avail_ev = [c for c in individual_events if c in events.columns]
            if avail_ev:
                wide_frags.append(events.select(["date", "code"] + avail_ev))
            del events; gc.collect()
        except Exception as e:
            print(f"    Enhanced failed: {e}")

    if need_critical:
        try:
            from trainer.genome.critical_event_engine import CriticalEventEngine
            critical = CriticalEventEngine.compute_events(cs_df)
            if not critical.is_empty():
                critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))
                pivoted = critical.pivot(on="event_name", index=["date", "code"],
                                        values="intensity", aggregate_function="max")
                avail_crit = [c for c in individual_events if c in pivoted.columns]
                if avail_crit:
                    wide_frags.append(pivoted.select(["date", "code"] + avail_crit))
                del pivoted; gc.collect()
            del critical; gc.collect()
        except Exception as e:
            print(f"    Critical failed: {e}")

    if not wide_frags:
        return pl.DataFrame()

    wide = wide_frags[0]
    for frag in wide_frags[1:]:
        wide = wide.join(frag, on=["date", "code"], how="left")
    del wide_frags; gc.collect()

    ev_cols = [c for c in wide.columns if c not in ("date", "code")]
    wide = wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])

    return wide


# ============================================================
# Main
# ============================================================
def main():
    t_start = time.time()

    # Step 1: 构建事件池 (Genome)
    pool, ic_df, combo_df = build_event_pool()

    # Step 2: 计算regime标签
    regime_df = compute_regime_labels()

    # Step 3: 计算条件IC
    cond_ic_df = compute_conditional_ic(pool, regime_df)

    # 保存条件IC
    if not cond_ic_df.is_empty():
        PathGuard.ensure_dir(OUTPUT_DIR)
        PathGuard.write_parquet(cond_ic_df, OUTPUT_DIR / "acos21_cond_ic_v3.parquet")

    # Step 4: 构建Species
    species_df = build_species(pool, cond_ic_df, combo_df)

    # 保存Species
    PathGuard.ensure_dir(OUTPUT_DIR)
    PathGuard.write_parquet(species_df, OUTPUT_DIR / "acos21_species_v3.parquet")

    # Step 5: Replay
    replay_df, top20_df = replay(species_df, 2022, 2026)

    if not replay_df.is_empty():
        PathGuard.write_parquet(replay_df, OUTPUT_DIR / "acos21_replay_v3.parquet")

    # 保存top20明细到标准格式 (web服务读取)
    PRED_DIR = PathGuard.get_project_root() / "storage" / "predictions"
    ACOS_DIR = PRED_DIR / "acos21"
    if not top20_df.is_empty():
        # 保存全量明细 (web服务用)
        PathGuard.ensure_dir(ACOS_DIR)
        PathGuard.write_parquet(top20_df, ACOS_DIR / "top20_all.parquet")

        # 按日期分目录保存到acos21/子目录
        for dt_str in top20_df["date"].unique().to_list():
            day_data = top20_df.filter(pl.col("date") == dt_str)
            dt_clean = dt_str.replace("-", "")
            day_dir = ACOS_DIR / dt_clean
            PathGuard.ensure_dir(day_dir)
            PathGuard.write_parquet(day_data, day_dir / "top20.parquet")

        print(f"\n  Top20 saved: {top20_df['date'].n_unique()} dates to {ACOS_DIR}")

    # 保存每日汇总 (web服务用)
    if not replay_df.is_empty():
        PathGuard.write_parquet(replay_df, ACOS_DIR / "daily_summary.parquet")

    # 保存species定义 (web服务用)
    if not species_df.is_empty():
        PathGuard.write_parquet(species_df, ACOS_DIR / "species_registry.parquet")

    elapsed = time.time() - t_start
    print(f"\nTotal time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
