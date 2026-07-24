"""阶段16: RMN v2 Soft Combo + Walkforward — 解决 hard-AND 共现率过低问题

v2.5 发现: hard-AND combo 在短段(17-40天)共现率≈0, TOP 10 combo IC 全为 0.
根因: 3 个事件在同一天同一股票同时触发概率极低, hard-AND 退化为噪声.

本脚本用 soft scoring 替代 hard AND:
  alpha_score = Σ(walkforward_ic_i × event_i_triggered)
  → 即使只有 1 个事件触发, 也有信号 (非零 score)
  → 多事件触发 → 更高 score (梯度信号)
  → walkforward IC 自动适应方向 (前段 IC>0 选 TOP, 前段 IC<0 选 BOTTOM)

3 变体:
  rmn2_soft_all:     全部 100 screened 事件, walkforward IC 加权, TOP 20
  rmn2_soft_pos:     仅 walkforward IC > 0 的事件 (只做多), TOP 20
  rmn2_soft_top30:   仅 IC 绝对值 TOP 30 事件 (聚焦最强信号), TOP 20
  + rmn2_random 基线

输入:
  range_rmn2_screened_singles.parquet (100 screened 事件)
  range_rmn2_events_{train,oos}.parquet
  range_rmn_features_{train,oos}.parquet

输出:
  range_rmn2_single_ic_matrix.parquet (100 × 14 单事件 IC 矩阵)
  range_rmn2_soft_combo_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import random
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3

VARIANTS = ["rmn2_soft_all", "rmn2_soft_pos", "rmn2_soft_top30", "rmn2_random"]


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
        })
    return segs


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_close_matrix.parquet"))


def load_screened_events() -> pl.DataFrame:
    """加载 100 个 screened 单事件"""
    df = pl.read_parquet(str(RANGE_DIR / "range_rmn2_screened_singles.parquet"))
    print(f"Screened events: {len(df)} 个")
    return df


def load_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


def load_cs_for_segment(seg: dict) -> pl.DataFrame:
    if seg["split"] == "train":
        cs = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_train.parquet"))
    else:
        cs = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_oos.parquet"))
    cs = cs.select(["symbol", "date", "fwd_ret_3d"])
    cs = cs.rename({"fwd_ret_3d": "fwd_ret_5d"})
    cs = cs.filter(
        (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
    )
    cs = cs.filter(pl.col("fwd_ret_5d").is_not_null())
    return cs


# ============== Phase A: 单事件 per-segment IC 矩阵 ==============

def compute_single_event_ic_matrix(screened: pl.DataFrame, segs: list) -> pl.DataFrame:
    """计算 100 单事件 × 14 段 的 IC 矩阵"""
    from trainer.genome.combo_event_engine import ComboEventEngine
    engine = ComboEventEngine()

    event_names = screened.select("event_name").to_series().to_list()
    print(f"\n计算单事件 IC 矩阵: {len(event_names)} events × {len(segs)} segments...")

    # 预加载所有段的 events + cs
    seg_data = {}
    for seg in segs:
        seg_id = seg["seg_id"]
        events = load_events_for_segment(seg_id, seg["split"])
        cs = load_cs_for_segment(seg)
        seg_data[seg_id] = (events, cs)
        print(f"  {seg_id}: {len(events):,} events, {len(cs):,} cs rows")

    results = []
    for i, ev_name in enumerate(event_names):
        ic_per_seg = {"event_name": ev_name}
        for seg in segs:
            seg_id = seg["seg_id"]
            events, cs = seg_data[seg_id]

            ev = events.filter(pl.col("event_name") == ev_name)
            if ev.is_empty():
                ic_per_seg[seg_id] = 0.0
                continue

            ev = ev.with_columns(pl.lit(True).alias("_active"))
            pivoted = ev.pivot(on="event_name", index=["date", "code"], values="_active")
            if ev_name not in pivoted.columns:
                ic_per_seg[seg_id] = 0.0
                continue
            pivoted = pivoted.with_columns(pl.col(ev_name).fill_null(False))
            pivoted = pivoted.with_columns(pl.col(ev_name).cast(pl.Int8).alias("_ev_active"))

            joined = pivoted.join(
                cs.select(["symbol", "date", "fwd_ret_5d"]).rename({"symbol": "code"}),
                on=["date", "code"], how="inner",
            )
            if joined.is_empty() or joined["_ev_active"].sum() == 0:
                ic_per_seg[seg_id] = 0.0
                continue

            ic = engine._compute_rank_ic_polars(joined, "_ev_active", "fwd_ret_5d")
            ic_per_seg[seg_id] = ic

        results.append(ic_per_seg)
        if (i + 1) % 20 == 0:
            print(f"  进度: {i+1}/{len(event_names)}")

    ic_matrix = pl.DataFrame(results)

    # 添加统计
    train_segs = [s["seg_id"] for s in segs if s["split"] == "train"]
    oos_segs = [s["seg_id"] for s in segs if s["split"] == "oos"]

    ic_matrix = ic_matrix.with_columns(
        pl.sum_horizontal([pl.when(pl.col(s) > 0).then(1).otherwise(0) for s in train_segs]).alias("n_pos_train"),
        pl.sum_horizontal([pl.when(pl.col(s) > 0).then(1).otherwise(0) for s in oos_segs]).alias("n_pos_oos"),
        pl.sum_horizontal([pl.col(s) for s in train_segs]).alias("sum_ic_train"),
        pl.sum_horizontal([pl.col(s) for s in oos_segs]).alias("sum_ic_oos"),
    )
    ic_matrix = ic_matrix.with_columns(
        (pl.col("sum_ic_train") / len(train_segs)).alias("avg_ic_train"),
        (pl.col("sum_ic_oos") / len(oos_segs)).alias("avg_ic_oos"),
        (pl.col("n_pos_train") + pl.col("n_pos_oos")).alias("n_pos_total"),
    )

    return ic_matrix


# ============== Phase B: Soft Combo 选股 ==============

def compute_soft_alpha_score(events_df: pl.DataFrame, event_names: list,
                              ic_map: dict, positive_only: bool = False) -> pl.DataFrame:
    """Soft scoring: alpha_score = Σ(walkforward_ic × event_triggered)

    Args:
        events_df: 段事件 [date, code, event_name]
        event_names: 参与的事件列表
        ic_map: {event_name: ic_weight} — 来自前一段的 IC
        positive_only: 仅使用 IC > 0 的事件
    """
    if not event_names or events_df.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    if positive_only:
        event_names = [e for e in event_names if ic_map.get(e, 0) > 0]

    if not event_names:
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    events_filtered = events_df.filter(pl.col("event_name").is_in(event_names))
    if events_filtered.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    # 对每个事件, 加上其 IC 权重
    weighted_parts = []
    for ev_name in event_names:
        ic = ic_map.get(ev_name, 0.0)
        if abs(ic) < 1e-8:
            continue
        ev_subset = events_filtered.filter(pl.col("event_name") == ev_name)
        if ev_subset.is_empty():
            continue
        weighted = ev_subset.with_columns(
            pl.lit(ic).cast(pl.Float64).alias("_contribution")
        ).select(["date", "code", "_contribution"])
        weighted_parts.append(weighted)

    if not weighted_parts:
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    # 按汇总 alpha_score
    all_contrib = pl.concat(weighted_parts, how="diagonal_relaxed")
    alpha = all_contrib.group_by(["date", "code"]).agg(
        pl.col("_contribution").sum().alias("alpha_score")
    )
    return alpha


def select_top_n(alpha_df: pl.DataFrame, all_pairs: pl.DataFrame, top_n: int = 20) -> pl.DataFrame:
    """按 alpha_score 排序选 TOP N (绝对值排序 — 自动适应方向)"""
    if alpha_df.is_empty():
        return pl.DataFrame()

    # Join with all_pairs to get full universe
    alpha_full = all_pairs.join(alpha_df, on=["date", "code"], how="left").fill_null(0)

    # 按 |alpha_score| 排序 (绝对值最大 = 最强信号, 无论方向)
    # 但如果 walkforward IC 是正的, 选 TOP (做多); 如果是负的, 选 BOTTOM (做空)
    # → 直接按 alpha_score 排序 (正 IC 贡献正值, 负 IC 贡献负值, score 高 = 多个正 IC 事件触发)
    return (
        alpha_full
        .filter(pl.col("alpha_score") != 0)
        .sort(["date", "alpha_score"], descending=[False, True])
        .group_by("date", maintain_order=True)
        .head(top_n)
        .with_columns(pl.int_range(1, pl.len() + 1).over("date").alias("rank"))
        .rename({"code": "symbol"})
        .select(["date", "symbol", "rank", "alpha_score"])
    )


def select_random(all_pairs: pl.DataFrame, top_n: int, seed_fn) -> pl.DataFrame:
    if all_pairs.is_empty():
        return pl.DataFrame()
    parts = []
    for d in all_pairs["date"].unique().sort().to_list():
        seed = seed_fn(d)
        rng = random.Random(seed)
        day_df = all_pairs.filter(pl.col("date") == d)
        codes = day_df["code"].to_list()
        if not codes:
            continue
        n_select = min(top_n, len(codes))
        selected = rng.sample(codes, n_select)
        for rank, sym in enumerate(selected, 1):
            parts.append({"date": d, "symbol": sym, "rank": rank, "alpha_score": 0.0})
    if not parts:
        return pl.DataFrame()
    return pl.DataFrame(parts)


def generate_soft_top20(segs: list, screened: pl.DataFrame,
                         ic_matrix: pl.DataFrame, close_df: pl.DataFrame):
    """生成 4 变体 × 14 段 top20"""
    print(f"\n生成 soft combo top20: {VARIANTS}")

    event_names = screened.select("event_name").to_series().to_list()

    # TOP 30 by |avg_ic_train|
    top30_events = ic_matrix.with_columns(
        pl.col("avg_ic_train").abs().alias("abs_ic")
    ).sort("abs_ic", descending=True).head(30).select("event_name").to_series().to_list()

    print(f"  全部事件: {len(event_names)}")
    print(f"  TOP 30 事件: {len(top30_events)}")

    # Walkforward IC map: 每段用前一段的 IC
    seg_order = [s["seg_id"] for s in segs]
    walkforward_ic = {}  # {seg_id: {event_name: ic}}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        if i == 0:
            for ev_name in event_names:
                row = ic_matrix.filter(pl.col("event_name") == ev_name)
                walkforward_ic.setdefault(seg_id, {})[ev_name] = row["avg_ic_train"][0] if not row.is_empty() else 0.0
        else:
            prev_seg_id = seg_order[i - 1]
            for ev_name in event_names:
                row = ic_matrix.filter(pl.col("event_name") == ev_name)
                walkforward_ic.setdefault(seg_id, {})[ev_name] = row[prev_seg_id][0] if not row.is_empty() else 0.0

    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]
        print(f"\n  === {seg_id} ({split}) ===")

        events = load_events_for_segment(seg_id, split)
        if events.is_empty():
            print(f"    无事件, 跳过")
            continue
        print(f"    事件: {len(events):,}")

        all_pairs = close_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol"]).unique().rename({"symbol": "code"})

        wf_ic = walkforward_ic.get(seg_id, {})

        # 1. rmn2_soft_all: 全部 100 事件, walkforward IC 加权
        alpha_all = compute_soft_alpha_score(events, event_names, wf_ic)
        top20_all = select_top_n(alpha_all, all_pairs, 20)
        path = RANGE_DIR / f"rmn2_soft_all_top20_{seg_id}.parquet"
        if not top20_all.is_empty():
            top20_all.write_parquet(str(path))
        print(f"    soft_all: {len(top20_all)} rows")

        # 2. rmn2_soft_pos: 仅 walkforward IC > 0 的事件
        alpha_pos = compute_soft_alpha_score(events, event_names, wf_ic, positive_only=True)
        top20_pos = select_top_n(alpha_pos, all_pairs, 20)
        path = RANGE_DIR / f"rmn2_soft_pos_top20_{seg_id}.parquet"
        if not top20_pos.is_empty():
            top20_pos.write_parquet(str(path))
        print(f"    soft_pos: {len(top20_pos)} rows")

        # 3. rmn2_soft_top30: 仅 TOP 30 by |IC| 事件
        alpha_top30 = compute_soft_alpha_score(events, top30_events, wf_ic)
        top20_top30 = select_top_n(alpha_top30, all_pairs, 20)
        path = RANGE_DIR / f"rmn2_soft_top30_top20_{seg_id}.parquet"
        if not top20_top30.is_empty():
            top20_top30.write_parquet(str(path))
        print(f"    soft_top30: {len(top20_top30)} rows")

        # 4. rmn2_random
        rand_top20 = select_random(all_pairs, 20, lambda d: 42 + hash(str(d)) % 1000)
        path = RANGE_DIR / f"rmn2_random_top20_{seg_id}.parquet"
        if not rand_top20.is_empty():
            rand_top20.write_parquet(str(path))
        print(f"    random: {len(rand_top20)} rows")

        del events, all_pairs
        gc.collect()


# ============== 回测 ==============

def compute_profits(top20_df: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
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
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    valid = df.filter(pl.col(col).is_not_null())
    if len(valid) == 0:
        return {"mean": 0.0, "median": 0.0, "win_rate": 0.0, "count": 0, "cum": 0.0}
    vals = valid[col].to_list()
    wins = sum(1 for v in vals if v > 0)
    daily = valid.group_by("date").agg(pl.col(col).mean().alias("dr")).sort("date")
    rets = daily["dr"].to_list()
    cum = 1.0
    for r in rets:
        cum *= (1.0 + r / 100.0)
    return {
        "mean": sum(vals) / len(vals),
        "median": float(np.median(vals)),
        "win_rate": wins / len(vals) * 100,
        "count": len(vals),
        "cum": (cum - 1.0) * 100.0,
    }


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


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段16: RMN v2 Soft Combo + Walkforward")
    print("=" * 70)

    segs = load_segments()
    close_df = load_close_matrix()
    screened = load_screened_events()

    # Phase A: 单事件 IC 矩阵
    print(f"\n[Phase A] 计算单事件 per-segment IC 矩阵...")
    ic_matrix_path = RANGE_DIR / "range_rmn2_single_ic_matrix.parquet"
    if ic_matrix_path.exists():
        ic_matrix = pl.read_parquet(str(ic_matrix_path))
        print(f"  已加载缓存: {ic_matrix.height} events × {len(segs)} segments")
    else:
        ic_matrix = compute_single_event_ic_matrix(screened, segs)
        ic_matrix.write_parquet(str(ic_matrix_path))
        print(f"  IC 矩阵已保存: {ic_matrix_path}")

    # 分析
    print(f"\n[Phase A] 单事件 IC 分析:")
    train_segs = [s for s in segs if s["split"] == "train"]
    oos_segs = [s for s in segs if s["split"] == "oos"]

    print(f"  TOP 15 单事件 (by |avg_ic_train|):")
    for row in ic_matrix.with_columns(
        pl.col("avg_ic_train").abs().alias("abs_ic")
    ).sort("abs_ic", descending=True).head(15).iter_rows(named=True):
        tag = "L3" if row["event_name"].startswith("L3_") else "L2"
        print(f"    [{tag}] {row['event_name'][:50]:<50} "
              f"train_IC={row['avg_ic_train']:+.4f}  oos_IC={row['avg_ic_oos']:+.4f}  "
              f"n_pos_train={row['n_pos_train']}/{len(train_segs)}  "
              f"n_pos_oos={row['n_pos_oos']}/{len(oos_segs)}")

    # Phase B: 生成 top20
    print(f"\n[Phase B] 生成 soft combo top20...")
    generate_soft_top20(segs, screened, ic_matrix, close_df)

    # Phase C: 回测
    print(f"\n[Phase C] 回测...")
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
                seg_stats[n] = stats_for(profits, n)
            results[variant][seg_id] = seg_stats
            del profits
        gc.collect()

    # 写报告
    print(f"\n写报告...")
    report_path = RANGE_DIR / "range_rmn2_soft_combo_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN v2 Soft Combo 报告 — Walkforward 单事件加权\n")
        fh.write(f" 4 变体: {', '.join(VARIANTS)}\n")
        fh.write("=" * 100 + "\n\n")

        write_ic_analysis(ic_matrix, segs, fh)
        oos_summary = write_backtest(results, segs, fh)
        write_validation(results, segs, oos_summary, train_segs, oos_segs, fh)
        write_comparison(oos_summary, fh)

    print(f"\n报告已保存: {report_path}")
    print("=" * 70)
    print(" 阶段16完成")
    print("=" * 70)


def write_ic_analysis(ic_matrix: pl.DataFrame, segs: list, fh):
    fh.write("=" * 100 + "\n")
    fh.write(" Part A: 单事件 per-segment IC 分析\n")
    fh.write("=" * 100 + "\n\n")

    train_segs = [s for s in segs if s["split"] == "train"]
    oos_segs = [s for s in segs if s["split"] == "oos"]

    fh.write("-" * 100 + "\n")
    fh.write(f" TOP 30 单事件 (by |avg_ic_train|)\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'event_name':<55} {'avg_train':>10} {'avg_oos':>10} {'n+train':>8} {'n+oos':>6}\n")
    fh.write("-" * 100 + "\n")
    for row in ic_matrix.with_columns(
        pl.col("avg_ic_train").abs().alias("abs_ic")
    ).sort("abs_ic", descending=True).head(30).iter_rows(named=True):
        fh.write(f"{row['event_name'][:54]:<55} {row['avg_ic_train']:>+10.4f} "
                 f"{row['avg_ic_oos']:>+10.4f} {row['n_pos_train']:>5}/{len(train_segs):<2} "
                 f"{row['n_pos_oos']:>3}/{len(oos_segs):<2}\n")
    fh.write("\n")

    # IC 稳定性统计
    n_stable_pos = ic_matrix.filter(
        (pl.col("n_pos_train") >= 6) & (pl.col("n_pos_oos") >= 2)
    ).height
    n_stable_neg = ic_matrix.filter(
        (pl.col("n_pos_train") <= 2) & (pl.col("n_pos_oos") <= 2)
    ).height
    n_flip = ic_matrix.filter(
        ((pl.col("n_pos_train") >= 6) & (pl.col("n_pos_oos") <= 1)) |
        ((pl.col("n_pos_train") <= 2) & (pl.col("n_pos_oos") >= 2))
    ).height
    fh.write(f"  稳定正 (train≥6 AND oos≥2): {n_stable_pos}\n")
    fh.write(f"  稳定负 (train≤2 AND oos≤2): {n_stable_neg}\n")
    fh.write(f"  方向反转: {n_flip}\n")
    fh.write(f"  总事件: {ic_matrix.height}\n\n")


def write_backtest(results: dict, segs: list, fh) -> dict:
    fh.write("=" * 100 + "\n")
    fh.write(" Part B: 回测 (T+2/T+3/T+4/T+5)\n")
    fh.write("=" * 100 + "\n\n")

    train_segs = [s for s in segs if s["split"] == "train"]
    oos_segs = [s for s in segs if s["split"] == "oos"]

    # 训练段
    fh.write("-" * 100 + "\n")
    fh.write(f" 1. 训练段汇总 ({len(train_segs)} 段)\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'variant':<22} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'T+3 win%':>10} {'T+3 cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    for variant in VARIANTS:
        means = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in train_segs]) for n in HOLD_DAYS]
        win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in train_segs])
        cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in train_segs])
        fh.write(f"{variant:<22} {fmt_pct(means[0]):>10} {fmt_pct(means[1]):>10} "
                 f"{fmt_pct(means[2]):>10} {fmt_pct(means[3]):>10} {win3:>9.2f}% {fmt_pct(cum3):>10}\n")
    fh.write("\n")

    # OOS 段
    fh.write("-" * 100 + "\n")
    fh.write(f" 2. OOS 段汇总 ({len(oos_segs)} 段) — 核心\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'variant':<22} {'T+2':>10} {'T+3':>10} {'T+4':>10} {'T+5':>10} {'T+3 win%':>10} {'T+3 cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    oos_summary = {}
    for variant in VARIANTS:
        means = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in oos_segs]) for n in HOLD_DAYS]
        win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
        cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in oos_segs])
        oos_summary[variant] = {"t3_mean": means[1], "t3_win": win3, "t3_cum": cum3,
                                "t2_mean": means[0], "t4_mean": means[2], "t5_mean": means[3]}
        fh.write(f"{variant:<22} {fmt_pct(means[0]):>10} {fmt_pct(means[1]):>10} "
                 f"{fmt_pct(means[2]):>10} {fmt_pct(means[3]):>10} {win3:>9.2f}% {fmt_pct(cum3):>10}\n")
    fh.write("\n")

    # OOS 每段详细
    fh.write("-" * 100 + "\n")
    fh.write(" 3. OOS 每段详细 (T+3)\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'seg_id':<20} {'variant':<22} {'mean':>10} {'win%':>8} {'cum%':>10} {'count':>8}\n")
    fh.write("-" * 100 + "\n")
    for seg in oos_segs:
        seg_id = seg["seg_id"]
        for variant in VARIANTS:
            s = results[variant][seg_id][PRIMARY_N]
            fh.write(f"{seg_id:<20} {variant:<22} {fmt_pct(s['mean']):>10} "
                     f"{s['win_rate']:>7.2f}% {fmt_pct(s['cum']):>10} {s['count']:>8}\n")
        fh.write("\n")

    # 排名
    fh.write("-" * 100 + "\n")
    fh.write(" 4. OOS T+3 核心对比 (按 mean 降序)\n")
    fh.write("-" * 100 + "\n")
    sorted_v = sorted(oos_summary.items(), key=lambda x: -x[1]["t3_mean"])
    fh.write(f"{'rank':<6} {'variant':<22} {'mean':>10} {'win%':>10} {'cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    for i, (variant, s) in enumerate(sorted_v, 1):
        fh.write(f"{i:<6} {variant:<22} {fmt_pct(s['t3_mean']):>10} "
                 f"{s['t3_win']:>9.2f}% {fmt_pct(s['t3_cum']):>10}\n")
    fh.write("\n")

    return oos_summary


def write_validation(results: dict, segs: list, oos_summary: dict,
                     train_segs: list, oos_segs: list, fh):
    fh.write("=" * 100 + "\n")
    fh.write(" Part C: 验证\n")
    fh.write("=" * 100 + "\n\n")

    random_t3 = oos_summary.get("rmn2_random", {}).get("t3_mean", 0)
    passed = 0

    # 1. OOS 正收益
    fh.write("-" * 100 + "\n")
    fh.write(f" 检验 1: OOS 正收益 (T+3 mean > 0 且 > random={fmt_pct(random_t3)})\n")
    fh.write("-" * 100 + "\n")
    for variant in ["rmn2_soft_all", "rmn2_soft_pos", "rmn2_soft_top30"]:
        t3 = oos_summary[variant]["t3_mean"]
        ok = (t3 > 0) and (t3 > random_t3)
        fh.write(f"  {variant:<22} T+3={fmt_pct(t3):>10}  >0={t3 > 0}  "
                 f">random={t3 > random_t3}  {'✓' if ok else '✗'}\n")
    best_combo = max([oos_summary[v]["t3_mean"] for v in ["rmn2_soft_all", "rmn2_soft_pos", "rmn2_soft_top30"]])
    if best_combo > 0 and best_combo > random_t3:
        passed += 1
        fh.write(f"  → 通过\n")
    else:
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    # 2. 胜率
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 2: OOS 胜率 > 45%\n")
    fh.write("-" * 100 + "\n")
    best_variant = max(oos_summary.items(), key=lambda x: x[1]["t3_mean"])[0]
    best_win = oos_summary[best_variant]["t3_win"]
    ok = best_win > 45
    fh.write(f"  最优: {best_variant}  win={best_win:.2f}%  {'✓' if ok else '✗'}\n")
    if ok:
        passed += 1
        fh.write(f"  → 通过\n")
    else:
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    # 3. 过拟合
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 3: 过拟合间隙 < 0.3%\n")
    fh.write("-" * 100 + "\n")
    overfit_ok = True
    for variant in VARIANTS:
        train_t3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["mean"] for s in train_segs])
        oos_t3 = oos_summary[variant]["t3_mean"]
        gap = abs(train_t3 - oos_t3)
        ok = gap < 0.3
        if not ok:
            overfit_ok = False
        fh.write(f"  {variant:<22} train={fmt_pct(train_t3):>10}  oos={fmt_pct(oos_t3):>10}  "
                 f"gap={gap:.4f}%  {'✓' if ok else '✗'}\n")
    if overfit_ok:
        passed += 1
        fh.write(f"  → 通过\n")
    else:
        fh.write(f"  → 未通过\n")
    fh.write("\n")

    fh.write("=" * 100 + "\n")
    fh.write(f" 验证总结: {passed}/3 通过\n")
    fh.write("=" * 100 + "\n\n")


def write_comparison(oos_summary: dict, fh):
    fh.write("=" * 100 + "\n")
    fh.write(" Part D: 全版本对比\n")
    fh.write("=" * 100 + "\n\n")

    all_versions = {
        "v1": {"rmn_best_family": -0.138, "rmn_ew": -0.153, "rmn_random": +0.045},
        "v2": {"rmn2_combo_top20": -0.261, "rmn2_l3_only": -0.149, "rmn2_random": -0.058},
        "v2.5": {"rmn2_walkforward": +0.003, "rmn2_stable_pos": -0.057, "rmn2_random": -0.068},
        "v3": {},
    }
    for variant, s in oos_summary.items():
        all_versions["v3"][variant] = s["t3_mean"]

    fh.write(f"{'version':<8} {'variant':<22} {'OOS T+3':>10}\n")
    fh.write("-" * 50 + "\n")
    for ver, variants in all_versions.items():
        for v, t3 in variants.items():
            fh.write(f"{ver:<8} {v:<22} {fmt_pct(t3):>10}\n")
        fh.write("-" * 50 + "\n")

    # 最优
    best_overall = max(
        [(v, t3) for ver_variants in all_versions.values() for v, t3 in ver_variants.items() if v != "rmn2_random" and "random" not in v],
        key=lambda x: x[1]
    )
    fh.write(f"\n 全局最优: {best_overall[0]} = {fmt_pct(best_overall[1])}\n")


if __name__ == "__main__":
    main()
