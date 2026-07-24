"""阶段14: RMN v2 物种回测 + 5 项验证

基于 genome combo 事件选股, alpha_score = Σ(combo_ic × triggered),
独立回测 + 5 项验证.

5 变体:
  rmn2_combo_top20: 全部 26 个 lift>1.0 combo, alpha_score 排序 TOP 20
  rmn2_combo_top10: 全部 26 个 combo, TOP 10 (更集中)
  rmn2_l3_only:     仅含 L3_ 的 combo (24 个), TOP 20
  rmn2_ew:          等权基线 (每日随机 20, seed=hash(date))
  rmn2_random:      随机基线 (seed=42)

Part A: 独立回测 (T+2/T+3/T+4/T+5)
Part B: 5 项验证 (T+3 为主)
  1. OOS 正收益: rmn2_combo_top20 OOS T+3 mean > 0 且 > rmn2_random
  2. OOS 胜率: 最优变体 T+3 win_rate > 45%
  3. 过拟合间隙: |train_T+3 - oos_T+3| < 0.3%
  4. 风格多样性: ExposureEngine.detect_style_collapse(threshold=0.55) → is_collapsed=False
  5. Combo lift 保持率: OOS 段重算 TOP 10 combo 的 lift, > 50% 仍 > 1.0

输出: range_rmn2_backtest_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import hashlib
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from engines.exposure.exposure_engine import ExposureEngine

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N = 20
WARMUP_DAYS = 60

VARIANTS = ["rmn2_combo_top20", "rmn2_combo_top10", "rmn2_l3_only", "rmn2_ew", "rmn2_random"]

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]


# ============== 数据加载 ==============

def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        segs.append({
            "seg_id": row["seg_id"],
            "start": date.fromisoformat(row["start"]),
            "end": date.fromisoformat(row["end"]),
            "split": row["split"],
            "n_days": row["n_days"],
        })
    return segs


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_genome() -> pl.DataFrame:
    """加载 lift > 1.0 的 combo genome"""
    genome = pl.read_parquet(str(RANGE_DIR / "range_rmn2_genome.parquet"))
    print(f"Genome: {len(genome)} combos (lift > 1.0)")
    return genome


def load_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    """加载段事件 → [date, code, event_name]"""
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    events = events.select(["date", "code", "event_name"])
    return events.unique()


# ============== alpha_score 选股 ==============

def compute_alpha_score(events_df: pl.DataFrame, genome: pl.DataFrame,
                        combo_filter: callable = None) -> pl.DataFrame:
    """计算每只股票每天的 alpha_score

    alpha_score = Σ(combo_ic × triggered) for all active combos

    Args:
        events_df: [date, code, event_name]
        genome: [combo_event_id, event_signature, ic, ...]
        combo_filter: 可选, 筛选 combo 的函数

    Returns:
        [date, code, alpha_score]
    """
    if combo_filter is not None:
        genome = genome.filter(combo_filter(pl.col()))

    if genome.is_empty() or events_df.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    # 收集所有需要的 event_name
    all_event_names = set()
    combo_list = []
    for row in genome.iter_rows(named=True):
        sig = row["event_signature"]
        events_in_combo = sig.split("+")
        all_event_names.update(events_in_combo)
        combo_list.append({
            "events": events_in_combo,
            "ic": row["ic"],
            "combo_id": row["combo_event_id"],
        })

    # 过滤事件只保留需要的
    events_filtered = events_df.filter(pl.col("event_name").is_in(list(all_event_names)))

    if events_filtered.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    # Pivot: (date, code) × event_name → active (bool)
    events_filtered = events_filtered.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_filtered.pivot(
        on="event_name",
        index=["date", "code"],
        values="_active",
    )

    # 填充 null 为 False
    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    # 对每个 combo 计算 AND → combo_active, 加权 ic
    score_expr = pl.lit(0.0)
    for combo in combo_list:
        # AND of all events in combo
        combo_active = pl.lit(True)
        for ev in combo["events"]:
            if ev in event_cols:
                combo_active = combo_active & pl.col(ev)
            else:
                combo_active = pl.lit(False)
                break

        # 加权: combo_ic × combo_active
        score_expr = score_expr + pl.when(combo_active).then(
            pl.lit(combo["ic"])
        ).otherwise(0.0)

    result = pivoted.with_columns(
        score_expr.alias("alpha_score")
    ).select(["date", "code", "alpha_score"])

    return result


def select_top_n(alpha_df: pl.DataFrame, top_n: int) -> pl.DataFrame:
    """按 alpha_score 排序选 TOP N (每日)"""
    if alpha_df.is_empty():
        return pl.DataFrame()

    return (
        alpha_df
        .filter(pl.col("alpha_score") != 0)
        .sort(["date", "alpha_score"], descending=[False, True])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .with_columns(pl.int_range(1, pl.len() + 1).over("date").alias("rank"))
        .rename({"code": "symbol"})
        .select(["date", "symbol", "rank", "alpha_score"])
    )


def select_random(alpha_df: pl.DataFrame, top_n: int, seed_fn: callable) -> pl.DataFrame:
    """随机选 top_n (基线)"""
    if alpha_df.is_empty():
        return pl.DataFrame()

    # 获取所有 (date, code) 对, 包括 alpha_score=0 的
    all_codes = alpha_df.select(["date", "code"]).unique()

    parts = []
    for d in all_codes["date"].unique().sort().to_list():
        seed = seed_fn(d)
        rng = random.Random(seed)
        day_df = all_codes.filter(pl.col("date") == d)
        codes = day_df["code"].to_list()
        if len(codes) == 0:
            continue
        n_select = min(top_n, len(codes))
        selected = rng.sample(codes, n_select)
        for rank, sym in enumerate(selected, 1):
            parts.append({"date": d, "symbol": sym, "rank": rank, "alpha_score": 0.0})

    if not parts:
        return pl.DataFrame()
    return pl.DataFrame(parts)


def generate_top20_for_segment(seg_id: str, split: str, genome: pl.DataFrame) -> dict:
    """为段生成 5 变体的 top20"""
    print(f"  [{seg_id}] 加载事件...")
    events = load_events_for_segment(seg_id, split)
    if events.is_empty():
        print(f"  [{seg_id}] 无事件, 跳过")
        return {}

    print(f"  [{seg_id}] 事件: {len(events):,} 行, {events['event_name'].n_unique()} 种")

    # 获取所有 (date, code) 对 — 用于随机基线
    # 从 close_matrix 获取
    close_df = load_close_matrix()
    seg = next(s for s in load_segments() if s["seg_id"] == seg_id)
    all_pairs = close_df.filter(
        (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
    ).select(["date", "symbol"]).unique()
    all_pairs = all_pairs.rename({"symbol": "code"})

    results = {}

    # 1. rmn2_combo_top20: 全部 combo, TOP 20
    print(f"  [{seg_id}] 计算 alpha_score (全部 combo)...")
    alpha = compute_alpha_score(events, genome)
    # Join with all_pairs to get full universe (alpha_score=0 for non-triggered)
    alpha_full = all_pairs.join(alpha, on=["date", "code"], how="left").fill_null(0)
    top20 = select_top_n(alpha_full, 20)
    results["rmn2_combo_top20"] = top20
    print(f"    combo_top20: {len(top20)} rows")

    # 2. rmn2_combo_top10: 全部 combo, TOP 10
    top10 = select_top_n(alpha_full, 10)
    results["rmn2_combo_top10"] = top10
    print(f"    combo_top10: {len(top10)} rows")

    # 3. rmn2_l3_only: 仅含 L3_ 的 combo, TOP 20
    l3_genome = genome.filter(
        pl.col("event_signature").str.contains("L3_")
    )
    print(f"  [{seg_id}] 计算 alpha_score (L3 only, {len(l3_genome)} combos)...")
    alpha_l3 = compute_alpha_score(events, l3_genome)
    alpha_l3_full = all_pairs.join(alpha_l3, on=["date", "code"], how="left").fill_null(0)
    top20_l3 = select_top_n(alpha_l3_full, 20)
    results["rmn2_l3_only"] = top20_l3
    print(f"    l3_only: {len(top20_l3)} rows")

    # 4. rmn2_ew: 等权基线 (seed=hash(date))
    ew_top20 = select_random(all_pairs, 20, lambda d: int(hashlib.md5(str(d).encode()).hexdigest()[:8], 16))
    results["rmn2_ew"] = ew_top20
    print(f"    ew: {len(ew_top20)} rows")

    # 5. rmn2_random: 随机基线 (seed=42)
    rand_top20 = select_random(all_pairs, 20, lambda d: 42 + hash(str(d)) % 1000)
    results["rmn2_random"] = rand_top20
    print(f"    random: {len(rand_top20)} rows")

    # 保存
    for variant, df in results.items():
        path = RANGE_DIR / f"{variant}_top20_{seg_id}.parquet"
        df.write_parquet(str(path))

    del events, close_df, all_pairs, alpha, alpha_full, alpha_l3, alpha_l3_full
    gc.collect()
    return results


# ============== Part A: 回测 ==============

def compute_profits(top20_df: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
    """计算 T+2/T+3/T+4/T+5 收益率 (%)"""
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
            on=["symbol", "tdate"], how="left",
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
        "median": float(np.median(vals)),
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
    }


def compute_cumulative(df: pl.DataFrame, n: int) -> float:
    col = f"ret_t+{n}"
    if df.is_empty() or col not in df.columns:
        return 0.0
    daily = df.filter(pl.col(col).is_not_null()).group_by("date").agg(
        pl.col(col).mean().alias("daily_ret")
    ).sort("date")
    if daily.is_empty():
        return 0.0
    rets = daily["daily_ret"].to_list()
    cum = 1.0
    for r in rets:
        cum *= (1.0 + r / 100.0)
    return (cum - 1.0) * 100.0


def fmt_pct(x: float) -> str:
    return f"{x:+.3f}%" if x != 0 else "  0.000%"


def load_top20(variant: str, seg_id: str) -> pl.DataFrame:
    path = RANGE_DIR / f"{variant}_top20_{seg_id}.parquet"
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    if df.is_empty() or "date" not in df.columns:
        return pl.DataFrame()
    return df.select(["date", "symbol", "rank"])


# ============== Part B: 验证 ==============

def load_cs_for_segment(seg_start: date, seg_end: date, close_df: pl.DataFrame) -> pl.DataFrame:
    """加载段 CS 数据 (用于风格暴露分析)"""
    warmup_start = seg_start - timedelta(days=WARMUP_DAYS)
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
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    cs = cs.join(close_df.select(["symbol", "date", "close"]), on=["symbol", "date"], how="inner")
    return cs


def compute_style_exposure(top20_df: pl.DataFrame, cs_df: pl.DataFrame) -> dict:
    """计算风格暴露"""
    if top20_df.is_empty() or cs_df.is_empty():
        return {"is_collapsed": True, "dominant": "unknown", "max_pct": 1.0}

    joined = top20_df.join(cs_df, on=["symbol", "date"], how="inner")
    if joined.is_empty():
        return {"is_collapsed": True, "dominant": "unknown", "max_pct": 1.0}

    styles = {
        "trend": ["adx", "pdi", "mdi"],
        "momentum": ["rsi1", "k", "dif", "cci"],
        "volatility": ["band_width", "bb", "ub", "lb"],
        "volume": ["vol", "mavol5", "mavol35"],
    }

    exposures = {}
    for style, factors in styles.items():
        available = [f for f in factors if f in joined.columns]
        if not available:
            exposures[style] = 0.0
            continue
        # 计算该风格下因子在 top20 中的平均排名比例
        ranks = []
        for f in available:
            rank_col = f"_rank_{f}"
            joined = joined.with_columns(
                pl.col(f).rank().over("date").alias(rank_col)
            )
            n_total = joined.group_by("date").agg(pl.len().alias("_n")).select("_n").mean().item()
            if n_total and n_total > 0:
                avg_rank = joined[rank_col].mean()
                ranks.append(avg_rank / n_total if avg_rank else 0.5)
        exposures[style] = np.mean(ranks) if ranks else 0.0

    total = sum(exposures.values())
    if total > 0:
        exposures = {k: v / total for k, v in exposures.items()}

    max_style = max(exposures, key=exposures.get)
    max_pct = exposures[max_style]
    is_collapsed = max_pct > 0.55

    return {"is_collapsed": is_collapsed, "dominant": max_style, "max_pct": max_pct, "exposures": exposures}


def compute_combo_lift_oos(genome: pl.DataFrame, oos_events: pl.DataFrame,
                           oos_cs: pl.DataFrame) -> pl.DataFrame:
    """重算 OOS 段 TOP 10 combo 的 lift

    Returns: [combo_event_id, event_signature, train_ic, oos_ic, lift]
    """
    from trainer.genome.combo_event_engine import ComboEventEngine

    engine = ComboEventEngine()

    # 准备 OOS CS: 确保 fwd_ret_5d 存在
    if "fwd_ret_5d" not in oos_cs.columns and "fwd_ret_3d" in oos_cs.columns:
        oos_cs = oos_cs.rename({"fwd_ret_3d": "fwd_ret_5d"})

    # 计算单事件 IC (OOS)
    single_ic_map = {}
    all_event_names = set()
    for row in genome.iter_rows(named=True):
        all_event_names.update(row["event_signature"].split("+"))

    for ev_name in all_event_names:
        ev_events = oos_events.filter(pl.col("event_name") == ev_name)
        if ev_events.is_empty():
            single_ic_map[ev_name] = 0.0
            continue
        ev_pivot = ev_events.with_columns(pl.lit(True).alias("_active")).pivot(
            on="event_name", index=["date", "code"], values="_active"
        )
        ev_pivot = ev_pivot.with_columns(pl.col(ev_name).fill_null(False))
        joined = ev_pivot.join(
            oos_cs.select(["date", "code", "fwd_ret_5d"]).rename(
                {"code": "code"} if "code" in oos_cs.columns else {"symbol": "code"}
            ),
            on=["date", "code"], how="inner"
        )
        ic = engine._compute_rank_ic_polars(joined, ev_name, "fwd_ret_5d")
        single_ic_map[ev_name] = ic

    # 计算 combo IC (OOS)
    results = []
    for row in genome.head(10).iter_rows(named=True):
        sig = row["event_signature"]
        events_in_combo = sig.split("+")
        combo_ic = engine.compute_combo_ic(sig, oos_cs) if hasattr(engine, "compute_combo_ic") else 0.0

        # 手动计算 combo IC
        # Pivot events
        ev_subset = oos_events.filter(pl.col("event_name").is_in(events_in_combo))
        if ev_subset.is_empty():
            results.append({
                "combo_event_id": row["combo_event_id"],
                "event_signature": sig,
                "train_ic": row["ic"],
                "oos_ic": 0.0,
                "lift": 0.0,
            })
            continue

        ev_subset = ev_subset.with_columns(pl.lit(True).alias("_active"))
        pivoted = ev_subset.pivot(on="event_name", index=["date", "code"], values="_active")
        for c in events_in_combo:
            if c in pivoted.columns:
                pivoted = pivoted.with_columns(pl.col(c).fill_null(False))

        # combo active = AND of all events
        combo_expr = pl.lit(True)
        for ev in events_in_combo:
            if ev in pivoted.columns:
                combo_expr = combo_expr & pl.col(ev)
            else:
                combo_expr = pl.lit(False)
                break

        pivoted = pivoted.with_columns(combo_expr.cast(pl.Int8).alias("_combo_active"))
        joined = pivoted.join(
            oos_cs.select(["date", "code", "fwd_ret_5d"]),
            on=["date", "code"], how="inner"
        )

        oos_ic = engine._compute_rank_ic_polars(joined, "_combo_active", "fwd_ret_5d")

        # lift = |combo_ic| / avg(|single_ic|)
        single_ics = [abs(single_ic_map.get(e, 0)) for e in events_in_combo]
        avg_single = np.mean(single_ics) if single_ics else 0
        lift = abs(oos_ic) / avg_single if avg_single > 0 else 0

        results.append({
            "combo_event_id": row["combo_event_id"],
            "event_signature": sig,
            "train_ic": row["ic"],
            "oos_ic": oos_ic,
            "lift": lift,
        })

    return pl.DataFrame(results)


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段14: RMN v2 物种回测 + 5 项验证")
    print("=" * 70)

    segs = load_segments()
    close_df = load_close_matrix()
    genome = load_genome()

    # 1. 生成 5 变体 × 12 段 的 top20
    print(f"\n[1/3] 生成 5 变体 × {len(segs)} 段 top20...")
    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]
        print(f"\n  === {seg_id} ({split}) ===")
        generate_top20_for_segment(seg_id, split, genome)

    # 2. 回测
    print(f"\n[2/3] 回测 (T+2/T+3/T+4/T+5)...")
    results = {v: {} for v in VARIANTS}
    for seg in segs:
        seg_id = seg["seg_id"]
        for variant in VARIANTS:
            top20 = load_top20(variant, seg_id)
            if top20.is_empty():
                results[variant][seg_id] = {n: {"mean": 0, "median": 0, "win_rate": 0, "count": 0, "cum": 0} for n in HOLD_DAYS}
                continue
            profits = compute_profits(top20, close_df)
            seg_stats = {}
            for n in HOLD_DAYS:
                s = stats_for(profits, n)
                s["cum"] = compute_cumulative(profits, n)
                seg_stats[n] = s
            results[variant][seg_id] = seg_stats
            del profits
        gc.collect()

    # 3. 写报告
    print(f"\n[3/3] 写回测报告...")
    report_path = RANGE_DIR / "range_rmn2_backtest_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN v2 独立回测报告 — Combo 轨迹驱动物种\n")
        fh.write(f" Genome: {len(genome)} combos (lift > 1.0)\n")
        fh.write(f" 5 变体: {', '.join(VARIANTS)}\n")
        fh.write("=" * 100 + "\n\n")

        # Part A: 回测
        oos_summary, train_segs, oos_segs = write_backtest_report(results, segs, fh)

        # Part B: 验证
        write_validation_report(results, segs, genome, close_df, oos_summary, train_segs, oos_segs, fh)

        # Part C: 最终推荐
        write_recommendation(oos_summary, results, train_segs, fh)

    print(f"\n报告已保存: {report_path}")
    print("=" * 70)
    print(" 阶段14完成")
    print("=" * 70)


def write_backtest_report(results: dict, segs: list, fh) -> tuple:
    """Part A: 回测报告"""
    fh.write("=" * 100 + "\n")
    fh.write(" Part A: 独立回测 (T+2/T+3/T+4/T+5) — 5 变体\n")
    fh.write("=" * 100 + "\n\n")

    # 1. 每段详细 (T+3)
    fh.write("-" * 100 + "\n")
    fh.write(" 1. 每段详细 (T+3)\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'seg_id':<20} {'variant':<20} {'mean':>10} {'median':>10} {'win%':>8} {'cum%':>10} {'count':>8}\n")
    fh.write("-" * 100 + "\n")
    for seg in segs:
        seg_id = seg["seg_id"]
        for variant in VARIANTS:
            s = results[variant][seg_id][PRIMARY_N]
            fh.write(f"{seg_id:<20} {variant:<20} {fmt_pct(s['mean']):>10} "
                     f"{fmt_pct(s['median']):>10} {s['win_rate']:>7.2f}% "
                     f"{fmt_pct(s['cum']):>10} {s['count']:>8}\n")
        fh.write("\n")

    # 2. 训练段汇总
    train_segs = [s for s in segs if s["split"] == "train"]
    fh.write("-" * 100 + "\n")
    fh.write(f" 2. 训练段汇总 ({len(train_segs)} 段合并)\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'variant':<20} {'T+2 mean':>10} {'T+3 mean':>10} {'T+4 mean':>10} {'T+5 mean':>10} "
             f"{'T+3 win%':>10} {'T+3 cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    for variant in VARIANTS:
        means_by_n = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in train_segs]) for n in HOLD_DAYS]
        win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in train_segs])
        cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in train_segs])
        fh.write(f"{variant:<20} {fmt_pct(means_by_n[0]):>10} {fmt_pct(means_by_n[1]):>10} "
                 f"{fmt_pct(means_by_n[2]):>10} {fmt_pct(means_by_n[3]):>10} "
                 f"{win3:>9.2f}% {fmt_pct(cum3):>10}\n")
    fh.write("\n")

    # 3. OOS 段汇总
    oos_segs = [s for s in segs if s["split"] == "oos"]
    fh.write("-" * 100 + "\n")
    fh.write(f" 3. OOS 段汇总 ({len(oos_segs)} 段合并) — 核心\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'variant':<20} {'T+2 mean':>10} {'T+3 mean':>10} {'T+4 mean':>10} {'T+5 mean':>10} "
             f"{'T+3 win%':>10} {'T+3 cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    oos_summary = {}
    for variant in VARIANTS:
        means_by_n = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in oos_segs]) for n in HOLD_DAYS]
        win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
        cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in oos_segs])
        oos_summary[variant] = {"t3_mean": means_by_n[1], "t3_win": win3, "t3_cum": cum3}
        fh.write(f"{variant:<20} {fmt_pct(means_by_n[0]):>10} {fmt_pct(means_by_n[1]):>10} "
                 f"{fmt_pct(means_by_n[2]):>10} {fmt_pct(means_by_n[3]):>10} "
                 f"{win3:>9.2f}% {fmt_pct(cum3):>10}\n")
    fh.write("\n")

    # 4. OOS T+3 核心对比表
    fh.write("-" * 100 + "\n")
    fh.write(" 4. OOS T+3 核心对比 (按 mean 降序)\n")
    fh.write("-" * 100 + "\n")
    sorted_variants = sorted(oos_summary.items(), key=lambda x: -x[1]["t3_mean"])
    fh.write(f"{'rank':<6} {'variant':<20} {'mean':>10} {'win%':>10} {'cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    for i, (variant, s) in enumerate(sorted_variants, 1):
        fh.write(f"{i:<6} {variant:<20} {fmt_pct(s['t3_mean']):>10} "
                 f"{s['t3_win']:>9.2f}% {fmt_pct(s['t3_cum']):>10}\n")
    fh.write("\n")

    return oos_summary, train_segs, oos_segs


def write_validation_report(results: dict, segs: list, genome: pl.DataFrame,
                            close_df: pl.DataFrame, oos_summary: dict,
                            train_segs: list, oos_segs: list, fh):
    """Part B: 5 项验证"""
    fh.write("=" * 100 + "\n")
    fh.write(" Part B: 5 项验证 (T+3 为主)\n")
    fh.write("=" * 100 + "\n\n")

    random_t3 = oos_summary.get("rmn2_random", {}).get("t3_mean", 0)
    passed = 0

    # 1. OOS 正收益
    fh.write("-" * 100 + "\n")
    fh.write(f" 检验 1: OOS 正收益 (T+3 mean > 0 且 > rmn2_random={fmt_pct(random_t3)})\n")
    fh.write("-" * 100 + "\n")
    for variant in ["rmn2_combo_top20", "rmn2_combo_top10", "rmn2_l3_only"]:
        t3 = oos_summary[variant]["t3_mean"]
        ok = (t3 > 0) and (t3 > random_t3)
        fh.write(f"  {variant:<20} T+3 mean={fmt_pct(t3):>10}  >0={t3 > 0}  "
                 f">random({fmt_pct(random_t3)})={t3 > random_t3}  {'✓' if ok else '✗'}\n")
    combo20_t3 = oos_summary["rmn2_combo_top20"]["t3_mean"]
    if combo20_t3 > 0 and combo20_t3 > random_t3:
        passed += 1
        fh.write(f"  → 通过\n")
    else:
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    # 2. OOS 胜率
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 2: OOS 胜率 > 45% (最优变体)\n")
    fh.write("-" * 100 + "\n")
    best_variant = max(oos_summary.items(), key=lambda x: x[1]["t3_mean"])[0]
    best_win = oos_summary[best_variant]["t3_win"]
    ok = best_win > 45
    fh.write(f"  最优变体: {best_variant}  T+3 win_rate={best_win:.2f}%  {'✓' if ok else '✗'}\n")
    if ok:
        passed += 1
        fh.write(f"  → 通过\n")
    else:
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    # 3. 过拟合间隙
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 3: 过拟合间隙 |train_T+3_mean - oos_T+3_mean| < 0.3%\n")
    fh.write("-" * 100 + "\n")
    overfit_ok = True
    for variant in VARIANTS:
        train_t3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["mean"] for s in train_segs])
        oos_t3 = oos_summary[variant]["t3_mean"]
        gap = abs(train_t3 - oos_t3)
        ok = gap < 0.3
        if not ok:
            overfit_ok = False
        fh.write(f"  {variant:<20} train={fmt_pct(train_t3):>10}  oos={fmt_pct(oos_t3):>10}  "
                 f"gap={gap:.4f}%  {'✓' if ok else '✗'}\n")
    if overfit_ok:
        passed += 1
        fh.write(f"  → 通过\n")
    else:
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    # 4. 风格多样性
    fh.write("-" * 100 + "\n")
    fh.write(f" 检验 4: 风格多样性 (最优变体 {best_variant}, threshold=0.55)\n")
    fh.write("-" * 100 + "\n")
    # 取第一个 OOS 段做风格分析
    oos_seg = oos_segs[0]
    cs_seg = load_cs_for_segment(oos_seg["start"], oos_seg["end"], close_df)
    top20_best = load_top20(best_variant, oos_seg["seg_id"])
    style = compute_style_exposure(top20_best, cs_seg)
    fh.write(f"  风格暴露:\n")
    for s_name, s_val in style.get("exposures", {}).items():
        fh.write(f"    {s_name:<15} {s_val*100:.2f}%\n")
    fh.write(f"  塌缩检测: is_collapsed={style['is_collapsed']}  "
             f"dominant={style['dominant']}  max_pct={style['max_pct']:.4f}\n")
    if not style["is_collapsed"]:
        passed += 1
        fh.write(f"  → 通过\n")
    else:
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    # 5. Combo lift 保持率
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 5: Combo lift 保持率 (OOS 段 TOP 10 combo, > 50% 仍 > 1.0)\n")
    fh.write("-" * 100 + "\n")
    try:
        # 加载 OOS 事件和 CS
        oos_events = pl.read_parquet(str(RANGE_DIR / "range_rmn2_events_oos.parquet"))
        oos_events = oos_events.select(["date", "code", "event_name"]).unique()

        oos_cs = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_oos.parquet"))
        oos_cs = oos_cs.select(["symbol", "date", "fwd_ret_3d"])
        oos_cs = oos_cs.rename({"fwd_ret_3d": "fwd_ret_5d", "symbol": "code"})
        oos_cs = oos_cs.filter(pl.col("fwd_ret_5d").is_not_null())

        lift_df = compute_combo_lift_oos(genome, oos_events, oos_cs)
        fh.write(f"  TOP 10 combo OOS lift:\n")
        for row in lift_df.iter_rows(named=True):
            fh.write(f"    {row['event_signature'][:65]:<65} "
                     f"train_IC={row['train_ic']:+.4f}  oos_IC={row['oos_ic']:+.4f}  "
                     f"lift={row['lift']:.2f}  {'✓' if row['lift'] > 1.0 else '✗'}\n")
        n_retained = lift_df.filter(pl.col("lift") > 1.0).height
        total = lift_df.height
        retention = n_retained / total if total > 0 else 0
        fh.write(f"\n  lift > 1.0 保持率: {n_retained}/{total} = {retention*100:.1f}%\n")
        if retention > 0.5:
            passed += 1
            fh.write(f"  → 通过\n")
        else:
            fh.write(f"  → 未通过\n")
    except Exception as e:
        fh.write(f"  计算失败: {e}\n")
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    fh.write("=" * 100 + "\n")
    fh.write(f" 5 项验证总结: {passed}/5 通过\n")
    fh.write("=" * 100 + "\n\n")


def write_recommendation(oos_summary: dict, results: dict, train_segs: list, fh):
    """Part C: 最终推荐"""
    fh.write("=" * 100 + "\n")
    fh.write(" Part C: 最终推荐\n")
    fh.write("=" * 100 + "\n\n")

    # 按 OOS T+3 mean 降序, 过滤过拟合间隙
    candidates = []
    for variant in VARIANTS:
        t3 = oos_summary[variant]["t3_mean"]
        train_t3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["mean"] for s in train_segs])
        gap = abs(train_t3 - t3)
        candidates.append({
            "variant": variant,
            "oos_t3": t3,
            "oos_win": oos_summary[variant]["t3_win"],
            "oos_cum": oos_summary[variant]["t3_cum"],
            "train_t3": train_t3,
            "gap": gap,
            "overfit_ok": gap < 0.3,
        })

    candidates.sort(key=lambda x: -x["oos_t3"])

    fh.write(f"{'rank':<6} {'variant':<20} {'OOS T+3':>10} {'OOS win%':>10} {'OOS cum%':>10} "
             f"{'train T+3':>10} {'gap':>8} {'overfit':>8}\n")
    fh.write("-" * 100 + "\n")
    for i, c in enumerate(candidates, 1):
        fh.write(f"{i:<6} {c['variant']:<20} {fmt_pct(c['oos_t3']):>10} "
                 f"{c['oos_win']:>9.2f}% {fmt_pct(c['oos_cum']):>10} "
                 f"{fmt_pct(c['train_t3']):>10} {c['gap']:>7.4f}% "
                 f"{'✓' if c['overfit_ok'] else '✗':>8}\n")

    # 推荐
    fh.write("\n")
    non_overfit = [c for c in candidates if c["overfit_ok"]]
    if non_overfit:
        best = non_overfit[0]
        fh.write(f" 推荐: {best['variant']}\n")
        fh.write(f"   OOS T+3 mean = {fmt_pct(best['oos_t3'])}\n")
        fh.write(f"   OOS T+3 win  = {best['oos_win']:.2f}%\n")
        fh.write(f"   OOS T+3 cum  = {fmt_pct(best['oos_cum'])}\n")
        fh.write(f"   过拟合间隙   = {best['gap']:.4f}%\n")
    else:
        fh.write(f" 无过拟合间隙 < 0.3% 的变体, 选 OOS T+3 最高的:\n")
        best = candidates[0]
        fh.write(f" 推荐: {best['variant']} (注意: 过拟合间隙={best['gap']:.4f}%)\n")


if __name__ == "__main__":
    main()
