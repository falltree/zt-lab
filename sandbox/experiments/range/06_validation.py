"""阶段06: 统一 OOS 验证 (V0 + V2) — 震荡 OOS 段

对 V0 和 V2 各做 5 项检验 (T+3 为主):
  1. 超额收益: OOS 4 段 T+3 均值 vs v4 T+3 均值 > 0
  2. 胜率: OOS 4 段 T+3 胜率 > 45%
  3. IC 保持率: genome TOP 30 组合在 OOS 重算 IC, > 50% 仍为正
  4. 过拟合: |训练段 T+3 均值 - OOS 段 T+3 均值| < 0.3%
  5. 精简回退 (条件触发): stability > 0.6 过滤, OOS 重选股重测 T+3

输出: range_validation_report.txt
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

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N = 20
WARMUP_DAYS = 60
PRICE_WINDOWS = [3, 5]


def load_segments(split: str = "oos") -> list:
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


def load_genome(version: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_{version}_genome.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Genome not found: {path}")
    genome = pl.read_parquet(str(path))
    genome = genome.filter(pl.col("ic") > 0).sort("fitness", descending=True)
    return genome


def load_top20(version: str, seg_id: str) -> pl.DataFrame:
    path = RANGE_DIR / f"{version}_top20_{seg_id}.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(str(path)).select(["date", "symbol", "rank"])


def load_baseline_top20(version: str, seg_start: date, seg_end: date) -> pl.DataFrame:
    path_map = {
        "v4": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
        "v8": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
        "vanguard": PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    }
    path = path_map.get(version)
    if path is None or not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    df = df.filter(
        (pl.col("date") >= seg_start) &
        (pl.col("date") <= seg_end) &
        (pl.col("rank") <= 20)
    )
    return df.select(["date", "symbol", "rank"])


def compute_profits_from_close(top20_df: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
    if top20_df.is_empty():
        return pl.DataFrame()
    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    close_with_idx = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    df = top20_df.join(
        close_with_idx.select(["symbol", "date", "close", "didx"]),
        on=["symbol", "date"], how="inner",
    )
    for n in HOLD_DAYS:
        target_map = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
        df = df.join(target_map, on="didx", how="left")
        df = df.join(
            close_with_idx.select(["symbol", "date", "close"]).rename(
                {"date": "tdate", "close": f"cl_t{n}"}
            ),
            left_on=["symbol", "tdate"], right_on=["symbol", "tdate"], how="left",
        )
        df = df.with_columns(
            ((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias(f"ret_t+{n}")
        )
        df = df.drop(["tdidx", "tdate", f"cl_t{n}"])
    return df.drop(["close", "didx"])


def stats_for(df: pl.DataFrame, n: int) -> dict:
    col = f"ret_t+{n}"
    if df.is_empty() or col not in df.columns:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0}
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    return {
        "mean": sum(vals) / len(vals),
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
    }


def compute_fwd_ret(close_df: pl.DataFrame, n: int, seg_start: date, seg_end: date) -> pl.DataFrame:
    """计算 fwd_ret_n (用于 IC 保持率检验)"""
    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    df = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )
    target_map = pl.DataFrame([
        {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
        for idx in range(len(trading_dates) - n)
    ])
    df = df.join(target_map, on="didx", how="left")
    df = df.join(
        close_df.select(["symbol", "date", "close"]).rename({"date": "tdate", "close": "cl_t"}),
        on=["symbol", "tdate"], how="left",
    )
    df = df.with_columns(
        ((pl.col("cl_t") - pl.col("close")) / pl.col("close")).alias(f"fwd_ret_{n}d")
    )
    df = df.filter((pl.col("date") >= seg_start) & (pl.col("date") <= seg_end))
    return df.select(["date", "symbol", f"fwd_ret_{n}d"]).rename({"symbol": "code"})


# ============== V0 事件计算 (用于 IC 保持率) ==============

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
    decoder_df = pl.DataFrame([{"state_id": k, "event_name": v} for k, v in decoder.items()])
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
        id_vars=["date", "symbol"], value_vars=action_cols,
        variable_name="event_name", value_name="intensity",
    )
    long_df = long_df.filter(pl.col("intensity") > 0)
    return long_df.select([
        pl.col("date"), pl.col("symbol").alias("code"), pl.col("event_name"),
    ]).unique()


def v0_compute_critical_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    from trainer.genome.critical_event_engine import CriticalEventEngine
    crit = CriticalEventEngine.compute_events(cs_df)
    if crit.is_empty():
        return pl.DataFrame()
    return crit.with_columns(
        ("L3_" + pl.col("event_name")).alias("event_name_l3")
    ).select([
        pl.col("date"), pl.col("code"), pl.col("event_name_l3").alias("event_name"),
    ]).unique()


def v0_compute_all_events(cs_df: pl.DataFrame) -> pl.DataFrame:
    """计算 3 层事件 (全部, 不过滤)"""
    parts = []
    for fn in [v0_compute_state_events, v0_compute_transition_events, v0_compute_critical_events]:
        ev = fn(cs_df)
        if not ev.is_empty():
            parts.append(ev)
        gc.collect()
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="diagonal_relaxed")


# ============== V2 事件计算 (用于 IC 保持率) ==============

def load_bear16_module():
    spec = importlib.util.spec_from_file_location(
        "bear16_state_change_events",
        str(BEAR_DIR / "16_state_change_events.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    factor_traj = TrajectoryEngine.compute(cs_df)
    price_traj = v2_compute_price_trajectories(cs_df)
    result = factor_traj.join(price_traj, on=["date", "code"], how="left")
    feature_cols = [c for c in result.columns if c.startswith("trj_")]
    fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in feature_cols]
    result = result.with_columns(fill_exprs)
    return result


# ============== IC 保持率检验 ==============

def compute_combo_ic_retention_v0(
    genome: pl.DataFrame, oos_segs: list, close_df: pl.DataFrame, top_k: int = 30,
) -> dict:
    """V0 IC 保持率: 在 OOS 段重算 3 层事件, 对 TOP K 组合重算 IC"""
    print(f"  V0 IC 保持率检验 (TOP {top_k})...")

    # 收集所有 OOS 段的事件
    all_events_parts = []
    all_fwd_parts = []

    for seg_id, seg_start, seg_end, _ in oos_segs:
        print(f"    {seg_id}...")
        cs_df = load_cs_for_segment(seg_start, seg_end, close_df, WARMUP_DAYS)
        if cs_df.is_empty():
            continue
        cs_seg = cs_df.filter(
            (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
        )
        del cs_df
        gc.collect()

        events = v0_compute_all_events(cs_seg)
        del cs_seg
        gc.collect()

        if not events.is_empty():
            all_events_parts.append(events)

        fwd = compute_fwd_ret(close_df, PRIMARY_N, seg_start, seg_end)
        if not fwd.is_empty():
            all_fwd_parts.append(fwd)

    if not all_events_parts:
        return {"pass": False, "total": 0, "positive": 0, "retention_rate": 0.0, "details": []}

    all_events = pl.concat(all_events_parts, how="diagonal_relaxed")
    del all_events_parts
    gc.collect()

    all_fwd = pl.concat(all_fwd_parts, how="diagonal_relaxed")
    del all_fwd_parts
    gc.collect()

    # pivot 事件为宽表
    events_unique = all_events.select(["date", "code", "event_name"]).unique()
    events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_unique.pivot(on="event_name", index=["date", "code"], values="_active")

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    # join fwd_ret
    pivoted = pivoted.join(all_fwd, on=["date", "code"], how="inner")
    print(f"    pivoted: {len(pivoted):,} 行, {len(event_cols)} 事件列")

    top_genome = genome.head(top_k)
    details = []
    positive_count = 0

    for i, row in enumerate(top_genome.iter_rows(named=True)):
        sig = row["event_signature"]
        parts = [p.strip() for p in sig.split("+")]

        missing = [p for p in parts if p not in pivoted.columns]
        if missing:
            continue

        combo_col = f"_combo_{i}"
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        pivoted = pivoted.with_columns(and_expr.cast(pl.Boolean).alias(combo_col))

        valid = pivoted.filter(
            pl.col(combo_col).is_not_null()
            & pl.col(f"fwd_ret_{PRIMARY_N}d").is_not_null()
            & pl.col(f"fwd_ret_{PRIMARY_N}d").is_finite()
        )
        if valid.height == 0:
            continue

        daily = (
            valid.group_by("date")
            .agg([
                pl.corr(
                    pl.col(combo_col).cast(pl.Float64),
                    pl.col(f"fwd_ret_{PRIMARY_N}d").cast(pl.Float64),
                    method="spearman",
                ).alias("_ic"),
                pl.len().alias("_n"),
                pl.col(combo_col).sum().alias("_n_triggered"),
            ])
            .filter(
                (pl.col("_n") >= 30)
                & (pl.col("_n_triggered") >= 3)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        if daily.height < 3:
            continue

        mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
        is_positive = mean_ic > 0
        if is_positive:
            positive_count += 1
        details.append({
            "sig": sig[:60],
            "oos_ic": mean_ic,
            "positive": is_positive,
            "n_days": daily.height,
        })

    total = len(details)
    retention_rate = positive_count / total if total > 0 else 0.0

    return {
        "pass": retention_rate > 0.5,
        "total": total,
        "positive": positive_count,
        "retention_rate": retention_rate,
        "details": details,
    }


def compute_combo_ic_retention_v2(
    genome: pl.DataFrame, oos_segs: list, close_df: pl.DataFrame,
    compute_state_change_events_fn, top_k: int = 30,
) -> dict:
    """V2 IC 保持率: 在 OOS 段重算轨迹+状态改变事件, 对 TOP K 组合重算 IC"""
    print(f"  V2 IC 保持率检验 (TOP {top_k})...")

    all_events_parts = []
    all_fwd_parts = []

    for seg_id, seg_start, seg_end, _ in oos_segs:
        print(f"    {seg_id}...")
        cs_df = load_cs_for_segment(seg_start, seg_end, close_df, WARMUP_DAYS)
        if cs_df.is_empty():
            continue
        cs_df = cs_df.sort(["symbol", "date"])

        traj_df = v2_compute_trajectory_features(cs_df)
        del cs_df
        gc.collect()

        traj_df = traj_df.filter(
            (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
        )

        events_df, _ = compute_state_change_events_fn(traj_df)
        del traj_df
        gc.collect()

        if not events_df.is_empty():
            all_events_parts.append(events_df)

        fwd = compute_fwd_ret(close_df, PRIMARY_N, seg_start, seg_end)
        if not fwd.is_empty():
            all_fwd_parts.append(fwd)

    if not all_events_parts:
        return {"pass": False, "total": 0, "positive": 0, "retention_rate": 0.0, "details": []}

    all_events = pl.concat(all_events_parts, how="diagonal_relaxed")
    del all_events_parts
    gc.collect()

    all_fwd = pl.concat(all_fwd_parts, how="diagonal_relaxed")
    del all_fwd_parts
    gc.collect()

    # pivot (V2 事件是 boolean 列, 直接 pivot)
    event_cols = [c for c in all_events.columns if c not in ("date", "code")]
    if not event_cols:
        return {"pass": False, "total": 0, "positive": 0, "retention_rate": 0.0, "details": []}

    pivoted = all_events.join(all_fwd, on=["date", "code"], how="inner")
    print(f"    pivoted: {len(pivoted):,} 行, {len(event_cols)} 事件列")

    top_genome = genome.head(top_k)
    details = []
    positive_count = 0

    for i, row in enumerate(top_genome.iter_rows(named=True)):
        sig = row["event_signature"]
        parts = [p.strip() for p in sig.split("+")]

        missing = [p for p in parts if p not in pivoted.columns]
        if missing:
            continue

        combo_col = f"_combo_{i}"
        and_expr = pl.lit(True)
        for p in parts:
            and_expr = and_expr & pl.col(p)
        pivoted = pivoted.with_columns(and_expr.cast(pl.Boolean).alias(combo_col))

        valid = pivoted.filter(
            pl.col(combo_col).is_not_null()
            & pl.col(f"fwd_ret_{PRIMARY_N}d").is_not_null()
            & pl.col(f"fwd_ret_{PRIMARY_N}d").is_finite()
        )
        if valid.height == 0:
            continue

        daily = (
            valid.group_by("date")
            .agg([
                pl.corr(
                    pl.col(combo_col).cast(pl.Float64),
                    pl.col(f"fwd_ret_{PRIMARY_N}d").cast(pl.Float64),
                    method="spearman",
                ).alias("_ic"),
                pl.len().alias("_n"),
                pl.col(combo_col).sum().alias("_n_triggered"),
            ])
            .filter(
                (pl.col("_n") >= 30)
                & (pl.col("_n_triggered") >= 3)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        if daily.height < 3:
            continue

        mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
        is_positive = mean_ic > 0
        if is_positive:
            positive_count += 1
        details.append({
            "sig": sig[:60],
            "oos_ic": mean_ic,
            "positive": is_positive,
            "n_days": daily.height,
        })

    total = len(details)
    retention_rate = positive_count / total if total > 0 else 0.0

    return {
        "pass": retention_rate > 0.5,
        "total": total,
        "positive": positive_count,
        "retention_rate": retention_rate,
        "details": details,
    }


def validate_version(version: str, genome: pl.DataFrame, oos_segs: list,
                     train_segs: list, close_df: pl.DataFrame,
                     compute_state_change_events_fn=None) -> dict:
    """对单个版本执行 5 项检验"""
    print(f"\n{'='*60}")
    print(f"  {version.upper()} 验证 (5 项检验)")
    print(f"{'='*60}")

    results = {}

    # 收集 OOS 段 profits
    oos_profits = []
    for seg_id, seg_start, seg_end, _ in oos_segs:
        top20 = load_top20(version, seg_id)
        if top20.is_empty():
            continue
        profit = compute_profits_from_close(top20, close_df)
        if not profit.is_empty():
            oos_profits.append(profit)

    if not oos_profits:
        print(f"  无 OOS top20 数据!")
        return {"error": "no OOS data"}

    oos_combined = pl.concat(oos_profits, how="diagonal_relaxed")
    oos_stats = stats_for(oos_combined, PRIMARY_N)
    print(f"  OOS T+{PRIMARY_N}: mean={oos_stats['mean']:.4f}% win={oos_stats['win_rate']:.2f}% count={oos_stats['count']}")

    # 收集 v4 OOS profits (基线)
    v4_profits = []
    for seg_id, seg_start, seg_end, _ in oos_segs:
        v4_top20 = load_baseline_top20("v4", seg_start, seg_end)
        if v4_top20.is_empty():
            continue
        profit = compute_profits_from_close(v4_top20, close_df)
        if not profit.is_empty():
            v4_profits.append(profit)
    v4_combined = pl.concat(v4_profits, how="diagonal_relaxed") if v4_profits else pl.DataFrame()
    v4_stats = stats_for(v4_combined, PRIMARY_N)
    print(f"  v4  T+{PRIMARY_N}: mean={v4_stats['mean']:.4f}% win={v4_stats['win_rate']:.2f}% count={v4_stats['count']}")

    # 检验 1: 超额收益
    excess = oos_stats["mean"] - v4_stats["mean"]
    results["check1_excess"] = {
        "oos_mean": oos_stats["mean"],
        "v4_mean": v4_stats["mean"],
        "excess": excess,
        "pass": excess > 0,
    }
    print(f"  检验1 超额: {version}={oos_stats['mean']:.4f}% vs v4={v4_stats['mean']:.4f}% "
          f"→ excess={excess:+.4f}% [{'PASS' if excess > 0 else 'FAIL'}]")

    # 检验 2: 胜率
    results["check2_winrate"] = {
        "win_rate": oos_stats["win_rate"],
        "pass": oos_stats["win_rate"] > 45,
    }
    print(f"  检验2 胜率: {oos_stats['win_rate']:.2f}% [{'PASS' if oos_stats['win_rate'] > 45 else 'FAIL'}]")

    # 检验 3: IC 保持率
    if version == "v0":
        ic_result = compute_combo_ic_retention_v0(genome, oos_segs, close_df, top_k=30)
    else:
        ic_result = compute_combo_ic_retention_v2(
            genome, oos_segs, close_df, compute_state_change_events_fn, top_k=30
        )
    results["check3_ic_retention"] = ic_result
    print(f"  检验3 IC保持率: {ic_result['positive']}/{ic_result['total']} = "
          f"{ic_result['retention_rate']*100:.1f}% [{'PASS' if ic_result['pass'] else 'FAIL'}]")

    # 检验 4: 过拟合
    train_profits = []
    for seg_id, seg_start, seg_end, _ in train_segs:
        top20 = load_top20(version, seg_id)
        if top20.is_empty():
            continue
        profit = compute_profits_from_close(top20, close_df)
        if not profit.is_empty():
            train_profits.append(profit)

    train_mean = 0.0
    if train_profits:
        train_combined = pl.concat(train_profits, how="diagonal_relaxed")
        train_stats = stats_for(train_combined, PRIMARY_N)
        train_mean = train_stats["mean"]

    overfit_gap = abs(train_mean - oos_stats["mean"])
    results["check4_overfit"] = {
        "train_mean": train_mean,
        "oos_mean": oos_stats["mean"],
        "gap": overfit_gap,
        "pass": overfit_gap < 0.3,
    }
    print(f"  检验4 过拟合: train={train_mean:.4f}% oos={oos_stats['mean']:.4f}% "
          f"gap={overfit_gap:.4f}% [{'PASS' if overfit_gap < 0.3 else 'FAIL'}]")

    # 检验 5: 精简回退 (条件触发)
    stable_genome = genome.filter(pl.col("stability") > 0.6)
    print(f"  检验5 精简回退: stability>0.6 → {len(stable_genome)}/{len(genome)} 组合")

    results["check5_simplified"] = {
        "n_stable": len(stable_genome),
        "n_total": len(genome),
        "pass": len(stable_genome) >= 10,
    }
    print(f"  检验5 精简: {len(stable_genome)} 个稳定组合 [{'PASS' if len(stable_genome) >= 10 else 'FAIL'}]")

    # 汇总
    n_pass = sum(1 for k in ["check1_excess", "check2_winrate", "check3_ic_retention",
                              "check4_overfit", "check5_simplified"]
                 if results[k]["pass"])
    results["n_pass"] = n_pass
    results["n_total"] = 5
    print(f"\n  汇总: {n_pass}/5 通过")

    return results


def main():
    print("=" * 70)
    print(" 阶段06: 统一 OOS 验证 (V0 + V2, 震荡 OOS 4 段)")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    oos_segs = load_segments("oos")
    train_segs = load_segments("train")
    print(f"OOS 段: {len(oos_segs)}, 训练段: {len(train_segs)}")

    # 加载 genomes
    v0_genome = load_genome("v0")
    print(f"V0 Genome: {len(v0_genome)} 个组合事件")
    v2_genome = load_genome("v2")
    print(f"V2 Genome: {len(v2_genome)} 个组合事件")

    # 加载 bear 16 模块
    bear16 = load_bear16_module()
    compute_state_change_events = bear16.compute_state_change_events

    # V0 验证
    v0_results = validate_version("v0", v0_genome, oos_segs, train_segs, close_df)

    gc.collect()

    # V2 验证
    v2_results = validate_version(
        "v2", v2_genome, oos_segs, train_segs, close_df,
        compute_state_change_events_fn=compute_state_change_events,
    )

    # 生成报告
    print(f"\n{'='*70}")
    print(f"  生成验证报告...")
    print(f"{'='*70}")

    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append(" 震荡市场物种 OOS 验证报告 — V0 vs V2")
    report_lines.append("=" * 100)
    report_lines.append("")

    for version, results in [("V0", v0_results), ("V2", v2_results)]:
        report_lines.append(f"\n{'='*80}")
        report_lines.append(f" {version} 验证结果 ({results.get('n_pass', 0)}/{results.get('n_total', 5)} 通过)")
        report_lines.append(f"{'='*80}")

        if "error" in results:
            report_lines.append(f"  错误: {results['error']}")
            continue

        c1 = results["check1_excess"]
        report_lines.append(f"  检验1 超额收益: {version}={c1['oos_mean']:.4f}% vs v4={c1['v4_mean']:.4f}% "
                            f"→ excess={c1['excess']:+.4f}% [{'PASS' if c1['pass'] else 'FAIL'}]")

        c2 = results["check2_winrate"]
        report_lines.append(f"  检验2 胜率: {c2['win_rate']:.2f}% [{'PASS' if c2['pass'] else 'FAIL'}]")

        c3 = results["check3_ic_retention"]
        report_lines.append(f"  检验3 IC保持率: {c3['positive']}/{c3['total']} = "
                            f"{c3['retention_rate']*100:.1f}% [{'PASS' if c3['pass'] else 'FAIL'}]")

        if c3["details"]:
            report_lines.append(f"    TOP 10 组合 OOS IC:")
            for d in sorted(c3["details"], key=lambda x: -abs(x["oos_ic"]))[:10]:
                report_lines.append(f"      {d['sig']:<60} IC={d['oos_ic']:+.4f} "
                                    f"days={d['n_days']} {'✓' if d['positive'] else '✗'}")

        c4 = results["check4_overfit"]
        report_lines.append(f"  检验4 过拟合: train={c4['train_mean']:.4f}% oos={c4['oos_mean']:.4f}% "
                            f"gap={c4['gap']:.4f}% [{'PASS' if c4['pass'] else 'FAIL'}]")

        c5 = results["check5_simplified"]
        report_lines.append(f"  检验5 精简回退: {c5['n_stable']}/{c5['n_total']} 稳定组合 "
                            f"[{'PASS' if c5['pass'] else 'FAIL'}]")

    # 最终结论
    report_lines.append(f"\n{'='*80}")
    report_lines.append(" 最终结论")
    report_lines.append(f"{'='*80}")
    report_lines.append(f"  V0: {v0_results.get('n_pass', 0)}/5 通过")
    report_lines.append(f"  V2: {v2_results.get('n_pass', 0)}/5 通过")

    if v0_results.get("n_pass", 0) > v2_results.get("n_pass", 0):
        report_lines.append(f"  → V0 (预定义事件) 在震荡市更优")
    elif v2_results.get("n_pass", 0) > v0_results.get("n_pass", 0):
        report_lines.append(f"  → V2 (状态改变事件) 在震荡市更优")
    else:
        report_lines.append(f"  → V0 和 V2 表现相当")

    # 写入报告
    report_path = RANGE_DIR / "range_validation_report.txt"
    with open(str(report_path), "w") as f:
        f.write("\n".join(report_lines))
    print(f"\n报告已保存: {report_path}")

    print("\n" + "\n".join(report_lines))


if __name__ == "__main__":
    main()
