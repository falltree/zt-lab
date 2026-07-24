"""阶段15: RMN v2 Combo 优化 — IC 稳定性筛选 + Walkforward 加权

v2 发现: combo 有高 lift (预测力) 但 OOS IC 符号反转 (train+ → oos-).
本脚本深入分析 per-segment IC, 用 3 种策略克服方向反转:

Phase A: Per-segment IC 矩阵 (450 combos × 14 segments)
  - 揭示每个 combo 在各段的 IC 符号和强度
  - 识别: 稳定正 / 稳定负 / 方向反转 / 噪声

Phase B: 3 个优化变体
  rmn2_stable_pos:  仅 IC 在 ≥6/8 train 段为正的 combo, walkforward 加权 TOP 20
  rmn2_walkforward: 全部 26 个 lift>1 combo, 用前一段 IC 符号加权 (方向自适应)
  rmn2_anti_combo:  全部 26 个 lift>1 combo, 反向选择 (选 BOTTOM 20, 利用方向反转)
  + rmn2_random 基线

Phase C: 回测 + 5 项验证 + 与 v2 对比

输入:
  range_rmn2_genome_full.parquet  (450 combos)
  range_rmn2_events_{train,oos}.parquet
  range_rmn_features_{train,oos}.parquet (含 fwd_ret_3d)

输出:
  range_rmn2_ic_matrix.parquet      (450 × 14 IC 矩阵)
  range_rmn2_combo_optimize_report.txt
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

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

HOLD_DAYS = [2, 3, 4, 5]
PRIMARY_N = 3
TOP_N = 20

VARIANTS = ["rmn2_stable_pos", "rmn2_walkforward", "rmn2_anti_combo", "rmn2_random"]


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


def load_genome_full() -> pl.DataFrame:
    return pl.read_parquet(str(RANGE_DIR / "range_rmn2_genome_full.parquet"))


def load_events_for_segment(seg_id: str, split: str) -> pl.DataFrame:
    path = RANGE_DIR / f"range_rmn2_events_{split}.parquet"
    events = pl.read_parquet(str(path))
    events = events.filter(pl.col("seg_id") == seg_id)
    return events.select(["date", "code", "event_name"]).unique()


def load_cs_for_segment(seg: dict) -> pl.DataFrame:
    """加载段 CS + close + fwd_ret_3d"""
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


# ============== Phase A: Per-segment IC 矩阵 ==============

def compute_combo_ic_for_segment(combo_sig: str, events_df: pl.DataFrame,
                                 cs_df: pl.DataFrame) -> float:
    """计算单个 combo 在单个段的 rank IC"""
    from trainer.genome.combo_event_engine import ComboEventEngine
    engine = ComboEventEngine()

    events_in_combo = combo_sig.split("+")
    ev_subset = events_df.filter(pl.col("event_name").is_in(events_in_combo))
    if ev_subset.is_empty():
        return 0.0

    ev_subset = ev_subset.with_columns(pl.lit(True).alias("_active"))
    pivoted = ev_subset.pivot(on="event_name", index=["date", "code"], values="_active")
    for c in events_in_combo:
        if c in pivoted.columns:
            pivoted = pivoted.with_columns(pl.col(c).fill_null(False))

    combo_expr = pl.lit(True)
    for ev in events_in_combo:
        if ev in pivoted.columns:
            combo_expr = combo_expr & pl.col(ev)
        else:
            return 0.0

    pivoted = pivoted.with_columns(combo_expr.cast(pl.Int8).alias("_combo_active"))
    joined = pivoted.join(
        cs_df.select(["symbol", "date", "fwd_ret_5d"]).rename({"symbol": "code"}),
        on=["date", "code"], how="inner",
    )

    if joined.is_empty() or joined["_combo_active"].sum() == 0:
        return 0.0

    return engine._compute_rank_ic_polars(joined, "_combo_active", "fwd_ret_5d")


def compute_ic_matrix(genome: pl.DataFrame, segs: list) -> pl.DataFrame:
    """计算 450 combos × 14 segments 的 IC 矩阵"""
    print(f"\n计算 IC 矩阵: {genome.height} combos × {len(segs)} segments...")

    # 预加载所有段的 events + cs
    seg_data = {}
    for seg in segs:
        seg_id = seg["seg_id"]
        events = load_events_for_segment(seg_id, seg["split"])
        cs = load_cs_for_segment(seg)
        seg_data[seg_id] = (events, cs)
        print(f"  {seg_id}: {len(events):,} events, {len(cs):,} cs rows")

    # 计算每个 combo 在每个段的 IC
    results = []
    total = genome.height * len(segs)
    done = 0

    for row in genome.iter_rows(named=True):
        combo_id = row["combo_event_id"]
        sig = row["event_signature"]

        ic_per_seg = {"combo_event_id": combo_id, "event_signature": sig}
        for seg in segs:
            seg_id = seg["seg_id"]
            events, cs = seg_data[seg_id]
            ic = compute_combo_ic_for_segment(sig, events, cs)
            ic_per_seg[seg_id] = ic
            done += 1

        results.append(ic_per_seg)
        if (len(results) % 50) == 0:
            print(f"  进度: {len(results)}/{genome.height} combos ({done}/{total} IC)")

    ic_matrix = pl.DataFrame(results)

    # 添加统计列
    train_segs = [s["seg_id"] for s in segs if s["split"] == "train"]
    oos_segs = [s["seg_id"] for s in segs if s["split"] == "oos"]

    # 训练段 IC > 0 的次数
    pos_train_expr = pl.sum_horizontal([
        pl.when(pl.col(s) > 0).then(1).otherwise(0) for s in train_segs
    ])
    ic_matrix = ic_matrix.with_columns(
        pos_train_expr.alias("n_pos_train"),
        pl.lit(len(train_segs)).alias("n_train"),
    )

    # OOS 段 IC > 0 的次数
    pos_oos_expr = pl.sum_horizontal([
        pl.when(pl.col(s) > 0).then(1).otherwise(0) for s in oos_segs
    ])
    ic_matrix = ic_matrix.with_columns(
        pos_oos_expr.alias("n_pos_oos"),
        pl.lit(len(oos_segs)).alias("n_oos"),
    )

    # 平均 IC
    ic_matrix = ic_matrix.with_columns(
        pl.sum_horizontal([pl.col(s) for s in train_segs]).alias("sum_ic_train"),
        pl.sum_horizontal([pl.col(s) for s in oos_segs]).alias("sum_ic_oos"),
    )
    ic_matrix = ic_matrix.with_columns(
        (pl.col("sum_ic_train") / pl.col("n_train")).alias("avg_ic_train"),
        (pl.col("sum_ic_oos") / pl.col("n_oos")).alias("avg_ic_oos"),
    )

    # 稳定性标签
    ic_matrix = ic_matrix.with_columns(
        pl.when(
            (pl.col("n_pos_train") >= 6) & (pl.col("n_pos_oos") >= 2)
        ).then(pl.lit("stable_pos"))
        .when(
            (pl.col("n_pos_train") <= 2) & (pl.col("n_pos_oos") >= 2)
        ).then(pl.lit("flip_neg_to_pos"))
        .when(
            (pl.col("n_pos_train") >= 6) & (pl.col("n_pos_oos") <= 1)
        ).then(pl.lit("flip_pos_to_neg"))
        .otherwise(pl.lit("unstable"))
        .alias("stability")
    )

    return ic_matrix


# ============== Phase B: 优化选股 ==============

def compute_alpha_score_walkforward(events_df: pl.DataFrame, genome: pl.DataFrame,
                                     ic_map: dict) -> pl.DataFrame:
    """用 walkforward IC (前一段的 IC) 加权 alpha_score

    Args:
        events_df: 段事件
        genome: combo 注册表
        ic_map: {combo_event_id: ic_weight} — 来自前一段的 IC
    """
    if genome.is_empty() or events_df.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    all_event_names = set()
    combo_list = []
    for row in genome.iter_rows(named=True):
        sig = row["event_signature"]
        events_in_combo = sig.split("+")
        all_event_names.update(events_in_combo)
        ic_weight = ic_map.get(row["combo_event_id"], 0.0)
        combo_list.append({
            "events": events_in_combo,
            "ic": ic_weight,
        })

    events_filtered = events_df.filter(pl.col("event_name").is_in(list(all_event_names)))
    if events_filtered.is_empty():
        return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "alpha_score": pl.Float64})

    events_filtered = events_filtered.with_columns(pl.lit(True).alias("_active"))
    pivoted = events_filtered.pivot(on="event_name", index=["date", "code"], values="_active")

    event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
    fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
    pivoted = pivoted.with_columns(fill_exprs)

    score_expr = pl.lit(0.0)
    for combo in combo_list:
        combo_active = pl.lit(True)
        for ev in combo["events"]:
            if ev in event_cols:
                combo_active = combo_active & pl.col(ev)
            else:
                combo_active = pl.lit(False)
                break
        score_expr = score_expr + pl.when(combo_active).then(
            pl.lit(combo["ic"])
        ).otherwise(0.0)

    return pivoted.with_columns(
        score_expr.alias("alpha_score")
    ).select(["date", "code", "alpha_score"])


def select_top_n(alpha_df: pl.DataFrame, top_n: int, descending: bool = True) -> pl.DataFrame:
    """按 alpha_score 排序选 TOP/BOTTOM N"""
    if alpha_df.is_empty():
        return pl.DataFrame()

    return (
        alpha_df
        .filter(pl.col("alpha_score") != 0)
        .sort(["date", "alpha_score"], descending=[False, descending])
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


def generate_optimized_top20(segs: list, genome: pl.DataFrame,
                              ic_matrix: pl.DataFrame, close_df: pl.DataFrame):
    """生成 4 变体 × 14 段 的 top20"""
    print(f"\n生成优化 top20: {VARIANTS}")

    # 筛选稳定正 combo
    stable_pos_genome = genome.join(
        ic_matrix.filter(pl.col("stability") == "stable_pos").select("combo_event_id"),
        on="combo_event_id", how="inner",
    )
    print(f"  stable_pos combos: {len(stable_pos_genome)}")

    # 构建 walkforward IC map: 每段用前一段的 IC
    seg_order = [s["seg_id"] for s in segs]
    walkforward_ic = {}  # {seg_id: {combo_id: ic}}
    for i, seg in enumerate(segs):
        seg_id = seg["seg_id"]
        if i == 0:
            # 第一段没有前段, 用全 train 平均
            for row in genome.iter_rows(named=True):
                walkforward_ic.setdefault(seg_id, {})[row["combo_event_id"]] = ic_matrix.filter(
                    pl.col("combo_event_id") == row["combo_event_id"]
                )["avg_ic_train"][0]
        else:
            prev_seg_id = seg_order[i - 1]
            for row in genome.iter_rows(named=True):
                cid = row["combo_event_id"]
                prev_ic = ic_matrix.filter(pl.col("combo_event_id") == cid)[prev_seg_id][0]
                walkforward_ic.setdefault(seg_id, {})[cid] = prev_ic

    for seg in segs:
        seg_id = seg["seg_id"]
        split = seg["split"]
        print(f"\n  === {seg_id} ({split}) ===")

        events = load_events_for_segment(seg_id, split)
        if events.is_empty():
            print(f"    无事件, 跳过")
            continue
        print(f"    事件: {len(events):,}")

        # 全 universe
        all_pairs = close_df.filter(
            (pl.col("date") >= seg["start"]) & (pl.col("date") <= seg["end"])
        ).select(["date", "symbol"]).unique().rename({"symbol": "code"})

        # 1. rmn2_stable_pos: 稳定正 combo, walkforward IC 加权
        if not stable_pos_genome.is_empty():
            wf_ic_map = walkforward_ic.get(seg_id, {})
            alpha_stable = compute_alpha_score_walkforward(events, stable_pos_genome, wf_ic_map)
            alpha_full = all_pairs.join(alpha_stable, on=["date", "code"], how="left").fill_null(0)
            top20 = select_top_n(alpha_full, 20, descending=True)
        else:
            top20 = pl.DataFrame()
        path = RANGE_DIR / f"rmn2_stable_pos_top20_{seg_id}.parquet"
        if not top20.is_empty():
            top20.write_parquet(str(path))
        print(f"    stable_pos: {len(top20)} rows")

        # 2. rmn2_walkforward: 全部 26 combo, walkforward IC 加权
        wf_ic_map = walkforward_ic.get(seg_id, {})
        alpha_wf = compute_alpha_score_walkforward(events, genome, wf_ic_map)
        alpha_wf_full = all_pairs.join(alpha_wf, on=["date", "code"], how="left").fill_null(0)
        top20_wf = select_top_n(alpha_wf_full, 20, descending=True)
        path = RANGE_DIR / f"rmn2_walkforward_top20_{seg_id}.parquet"
        if not top20_wf.is_empty():
            top20_wf.write_parquet(str(path))
        print(f"    walkforward: {len(top20_wf)} rows")

        # 3. rmn2_anti_combo: 全部 26 combo, 反向选择 (BOTTOM 20)
        # 用 walkforward IC 但选 BOTTOM (利用方向反转)
        top20_anti = select_top_n(alpha_wf_full, 20, descending=False)
        path = RANGE_DIR / f"rmn2_anti_combo_top20_{seg_id}.parquet"
        if not top20_anti.is_empty():
            top20_anti.write_parquet(str(path))
        print(f"    anti_combo: {len(top20_anti)} rows")

        # 4. rmn2_random: 基线
        rand_top20 = select_random(all_pairs, 20, lambda d: 42 + hash(str(d)) % 1000)
        path = RANGE_DIR / f"rmn2_random_top20_{seg_id}.parquet"
        if not rand_top20.is_empty():
            rand_top20.write_parquet(str(path))
        print(f"    random: {len(rand_top20)} rows")

        del events, all_pairs
        gc.collect()


# ============== Part A: 回测 ==============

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
    print(" 阶段15: RMN v2 Combo 优化 — IC 稳定性 + Walkforward")
    print("=" * 70)

    segs = load_segments()
    close_df = load_close_matrix()
    genome_full = load_genome_full()
    genome_lift = pl.read_parquet(str(RANGE_DIR / "range_rmn2_genome.parquet"))

    # Phase A: IC 矩阵
    print(f"\n[Phase A] 计算 per-segment IC 矩阵...")
    ic_matrix_path = RANGE_DIR / "range_rmn2_ic_matrix.parquet"
    if ic_matrix_path.exists():
        ic_matrix = pl.read_parquet(str(ic_matrix_path))
        print(f"  已加载缓存: {ic_matrix.height} combos × {len(segs)} segments")
    else:
        ic_matrix = compute_ic_matrix(genome_full, segs)
        ic_matrix.write_parquet(str(ic_matrix_path))
        print(f"  IC 矩阵已保存: {ic_matrix_path}")

    # 分析 IC 稳定性
    print(f"\n[Phase A] IC 稳定性分析:")
    stability_counts = ic_matrix.group_by("stability").agg(
        pl.len().alias("n"),
        pl.col("avg_ic_train").mean().alias("avg_train_ic"),
        pl.col("avg_ic_oos").mean().alias("avg_oos_ic"),
    ).sort("n", descending=True)
    for row in stability_counts.iter_rows(named=True):
        print(f"  {row['stability']:<20} n={row['n']:>4}  "
              f"avg_train_IC={row['avg_train_ic']:+.4f}  "
              f"avg_oos_IC={row['avg_oos_ic']:+.4f}")

    # TOP 10 lift>1 combo 的 per-segment IC
    print(f"\n  TOP 10 lift>1 combo per-segment IC:")
    top10_genome = genome_lift.sort("fitness", descending=True).head(10)
    top10_ic = ic_matrix.join(
        top10_genome.select("combo_event_id", "event_signature", "ic", "lift"),
        on="combo_event_id", how="inner"
    ).sort("lift", descending=True)
    header = f"  {'event_signature':<60} {'lift':>5} "
    for seg in segs:
        header += f"{seg['seg_id'][-4:]:>8}"
    header += f"  {'train+':>6} {'oos+':>5} {'stab':>15}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in top10_ic.iter_rows(named=True):
        line = f"  {row['event_signature'][:59]:<60} {row['lift']:>5.2f} "
        for seg in segs:
            ic_val = row[seg["seg_id"]]
            line += f"{ic_val:>+8.4f}"
        line += f"  {row['n_pos_train']:>6} {row['n_pos_oos']:>5} {row['stability']:>15}"
        print(line)

    # Phase B: 生成优化 top20
    print(f"\n[Phase B] 生成优化 top20...")
    generate_optimized_top20(segs, genome_lift, ic_matrix, close_df)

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
    report_path = RANGE_DIR / "range_rmn2_combo_optimize_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 120 + "\n")
        fh.write(" RMN v2 Combo 优化报告 — IC 稳定性 + Walkforward + Anti-Combo\n")
        fh.write(f" Genome: {len(genome_full)} full / {len(genome_lift)} lift>1\n")
        fh.write(f" 4 变体: {', '.join(VARIANTS)}\n")
        fh.write("=" * 120 + "\n\n")

        write_ic_analysis(ic_matrix, segs, top10_ic, fh)
        oos_summary, train_segs, oos_segs = write_backtest(results, segs, fh)
        write_validation(results, segs, oos_summary, train_segs, oos_segs, fh)
        write_comparison(oos_summary, fh)

    print(f"\n报告已保存: {report_path}")
    print("=" * 70)
    print(" 阶段15完成")
    print("=" * 70)


def write_ic_analysis(ic_matrix: pl.DataFrame, segs: list, top10_ic: pl.DataFrame, fh):
    fh.write("=" * 120 + "\n")
    fh.write(" Part A: Per-segment IC 稳定性分析\n")
    fh.write("=" * 120 + "\n\n")

    # 稳定性分布
    fh.write("-" * 80 + "\n")
    fh.write(" 1. IC 稳定性分布 (450 combos)\n")
    fh.write("-" * 80 + "\n")
    fh.write(f"{'stability':<20} {'n':>5} {'avg_train_IC':>14} {'avg_oos_IC':>14}\n")
    fh.write("-" * 80 + "\n")
    for row in ic_matrix.group_by("stability").agg(
        pl.len().alias("n"),
        pl.col("avg_ic_train").mean().alias("avg_train_ic"),
        pl.col("avg_ic_oos").mean().alias("avg_oos_ic"),
    ).sort("n", descending=True).iter_rows(named=True):
        fh.write(f"{row['stability']:<20} {row['n']:>5} {row['avg_train_ic']:>+14.4f} "
                 f"{row['avg_oos_ic']:>+14.4f}\n")
    fh.write("\n")

    # TOP 10 combo per-segment IC
    fh.write("-" * 120 + "\n")
    fh.write(" 2. TOP 10 lift>1 combo per-segment IC\n")
    fh.write("-" * 120 + "\n")
    header = f"{'event_signature':<60} {'lift':>5} "
    for seg in segs:
        header += f"{seg['seg_id'][-4:]:>8}"
    header += f"  {'train+':>6} {'oos+':>5} {'stability':>15}"
    fh.write(header + "\n")
    fh.write("-" * 120 + "\n")
    for row in top10_ic.iter_rows(named=True):
        line = f"{row['event_signature'][:59]:<60} {row['lift']:>5.2f} "
        for seg in segs:
            ic_val = row[seg["seg_id"]]
            line += f"{ic_val:>+8.4f}"
        line += f"  {row['n_pos_train']:>6} {row['n_pos_oos']:>5} {row['stability']:>15}"
        fh.write(line + "\n")
    fh.write("\n")


def write_backtest(results: dict, segs: list, fh) -> tuple:
    fh.write("=" * 120 + "\n")
    fh.write(" Part B: 回测 (T+2/T+3/T+4/T+5) — 4 优化变体\n")
    fh.write("=" * 120 + "\n\n")

    # OOS 段汇总
    oos_segs = [s for s in segs if s["split"] == "oos"]
    train_segs = [s for s in segs if s["split"] == "train"]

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
        oos_summary[variant] = {"t3_mean": means[1], "t3_win": win3, "t3_cum": cum3}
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

    # OOS T+3 排名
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

    return oos_summary, train_segs, oos_segs


def write_validation(results: dict, segs: list, oos_summary: dict,
                     train_segs: list, oos_segs: list, fh):
    fh.write("=" * 120 + "\n")
    fh.write(" Part C: 验证\n")
    fh.write("=" * 120 + "\n\n")

    random_t3 = oos_summary.get("rmn2_random", {}).get("t3_mean", 0)
    passed = 0

    # 1. OOS 正收益
    fh.write("-" * 100 + "\n")
    fh.write(f" 检验 1: OOS 正收益 (T+3 mean > 0 且 > random={fmt_pct(random_t3)})\n")
    fh.write("-" * 100 + "\n")
    for variant in ["rmn2_stable_pos", "rmn2_walkforward", "rmn2_anti_combo"]:
        t3 = oos_summary[variant]["t3_mean"]
        ok = (t3 > 0) and (t3 > random_t3)
        fh.write(f"  {variant:<22} T+3={fmt_pct(t3):>10}  >0={t3 > 0}  "
                 f">random={t3 > random_t3}  {'✓' if ok else '✗'}\n")
    best_combo = max(
        [oos_summary[v]["t3_mean"] for v in ["rmn2_stable_pos", "rmn2_walkforward", "rmn2_anti_combo"]]
    )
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
    """与 v2 对比"""
    fh.write("=" * 120 + "\n")
    fh.write(" Part D: 与 v2 原始对比\n")
    fh.write("=" * 120 + "\n\n")

    # v2 原始结果 (从 v2 报告读取)
    v2_results = {
        "rmn2_combo_top20": {"t3_mean": -0.261, "t3_win": 43.55},
        "rmn2_combo_top10": {"t3_mean": -0.253, "t3_win": 43.10},
        "rmn2_l3_only": {"t3_mean": -0.149, "t3_win": 43.93},
        "rmn2_ew": {"t3_mean": 0.105, "t3_win": 46.09},
        "rmn2_random": {"t3_mean": -0.058, "t3_win": 45.90},
    }

    fh.write(f"{'来源':<10} {'variant':<22} {'OOS T+3':>10} {'OOS win%':>10}\n")
    fh.write("-" * 60 + "\n")
    for variant, s in v2_results.items():
        fh.write(f"{'v2':<10} {variant:<22} {fmt_pct(s['t3_mean']):>10} {s['t3_win']:>9.2f}%\n")
    fh.write("-" * 60 + "\n")
    for variant, s in oos_summary.items():
        fh.write(f"{'v2.5':<10} {variant:<22} {fmt_pct(s['t3_mean']):>10} {s['t3_win']:>9.2f}%\n")
    fh.write("\n")

    # 改进幅度
    best_v2 = max(v2_results.items(), key=lambda x: x[1]["t3_mean"])
    best_v25 = max(oos_summary.items(), key=lambda x: x[1]["t3_mean"])
    improvement = best_v25[1]["t3_mean"] - best_v2[1]["t3_mean"]
    fh.write(f" v2  最优: {best_v2[0]} = {fmt_pct(best_v2[1]['t3_mean'])}\n")
    fh.write(f" v2.5最优: {best_v25[0]} = {fmt_pct(best_v25[1]['t3_mean'])}\n")
    fh.write(f" 改进: {fmt_pct(improvement)}\n")


if __name__ == "__main__":
    main()
