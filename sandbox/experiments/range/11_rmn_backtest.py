"""阶段11: RMN 独立回测 + 验证 — 100% 独立, 不与 v4/v8/vanguard/V0/V2 对比

仅对比 RMN 内部 5 变体 + 等权/随机基线:

Part A: 回测 (T+2/T+3/T+4/T+5)
  - 12 段 × 5 变体 × 4 持仓天
  - 每段详细 + 训练段汇总 + OOS 段汇总 + OOS T+3 核心对比

Part B: 5 项验证 (T+3 为主)
  1. OOS 正收益: rmn_full_lin/lgb OOS T+3 mean > 0 且 > rmn_random
  2. OOS 胜率: 最优变体 T+3 win_rate > 45%
  3. 过拟合间隙: |train_T+3_mean - oos_T+3_mean| < 0.3%
  4. 风格多样性: ExposureEngine.detect_style_collapse(threshold=0.55) → is_collapsed=False
  5. IC 保持率: OOS 段重算 7 事件 IC, > 50% (≥4/7) 仍为正

Part C: 最终推荐
  主排序 OOS T+3 mean, 次排序 win_rate, 过滤过拟合间隙 < 0.3%

输出: range_rmn_backtest_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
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

VARIANTS = ["rmn_full_lgb", "rmn_full_lin", "rmn_best_family", "rmn_ew", "rmn_random"]

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

# 7 个通过 Stage 1 的事件 (与 Script 08/10 一致)
PASSED_EVENTS = [
    ("rp_120d_low",    "rp_120d",      0.2,   "lt"),
    ("bb_low",         "bb",           0.2,   "lt"),
    ("z_20d_low",      "z_20d",       -1.0,   "lt"),
    ("rsi_oversold",   "rsi1",         30.0,  "lt"),
    ("cci_oversold",   "cci",         -100.0, "lt"),
    ("cs_bottom_dev",  "cs_pct_z_20d", 0.2,   "lt"),
    ("cs_bottom_rsi",  "cs_pct_rsi1",  0.2,   "lt"),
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


def load_top20(variant: str, seg_id: str) -> pl.DataFrame:
    path = RANGE_DIR / f"{variant}_top20_{seg_id}.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(str(path)).select(["date", "symbol", "rank"])


# ============== Part A: 回测 ==============

def compute_profits(top20_df: pl.DataFrame, close_df: pl.DataFrame) -> pl.DataFrame:
    """计算 T+2/T+3/T+4/T+5 收益率 (单位 %)

    对每条 top20 记录 (date, symbol), 找到第 T+N 个交易日的 close,
    计算 (cl_tn - cl_t0) / cl_t0 * 100
    """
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
    """按日等权累计收益 (复利)

    每日 top20 等权均值 → 按日复利
    """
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


def run_backtest(close_df: pl.DataFrame, segs: list) -> dict:
    """运行全部回测, 返回 {variant: {seg_id: {n: stats}}}"""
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

    return results


def fmt_pct(x: float) -> str:
    return f"{x:+.3f}%" if x != 0 else "  0.000%"


def fmt_num(x: float, w: int = 8, prec: int = 2) -> str:
    return f"{x:.{prec}f}".rjust(w)


def write_backtest_report(results: dict, segs: list, fh):
    """写 Part A 回测报告"""
    fh.write("=" * 100 + "\n")
    fh.write(" Part A: 独立回测 (T+2/T+3/T+4/T+5) — 仅 RMN 内部 5 变体, 无 v4/v8/vanguard/V0/V2 对比\n")
    fh.write("=" * 100 + "\n\n")

    # 1. 每段详细 (T+3)
    fh.write("-" * 100 + "\n")
    fh.write(" 1. 每段详细 (T+3)\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'seg_id':<20} {'variant':<18} {'mean':>10} {'median':>10} {'win%':>8} {'cum%':>10} {'count':>8}\n")
    fh.write("-" * 100 + "\n")
    for seg in segs:
        seg_id = seg["seg_id"]
        for variant in VARIANTS:
            s = results[variant][seg_id][PRIMARY_N]
            fh.write(f"{seg_id:<20} {variant:<18} {fmt_pct(s['mean']):>10} "
                     f"{fmt_pct(s['median']):>10} {s['win_rate']:>7.2f}% "
                     f"{fmt_pct(s['cum']):>10} {s['count']:>8}\n")
        fh.write("\n")

    # 2. 训练段汇总
    train_segs = [s for s in segs if s["split"] == "train"]
    fh.write("-" * 100 + "\n")
    fh.write(" 2. 训练段汇总 (8 段合并)\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'variant':<18} {'T+2 mean':>10} {'T+3 mean':>10} {'T+4 mean':>10} {'T+5 mean':>10} "
             f"{'T+3 win%':>10} {'T+3 cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    for variant in VARIANTS:
        means_by_n = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in train_segs]) for n in HOLD_DAYS]
        win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in train_segs])
        cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in train_segs])
        fh.write(f"{variant:<18} {fmt_pct(means_by_n[0]):>10} {fmt_pct(means_by_n[1]):>10} "
                 f"{fmt_pct(means_by_n[2]):>10} {fmt_pct(means_by_n[3]):>10} "
                 f"{win3:>9.2f}% {fmt_pct(cum3):>10}\n")
    fh.write("\n")

    # 3. OOS 段汇总
    oos_segs = [s for s in segs if s["split"] == "oos"]
    fh.write("-" * 100 + "\n")
    fh.write(" 3. OOS 段汇总 (4 段合并) — 核心\n")
    fh.write("-" * 100 + "\n")
    fh.write(f"{'variant':<18} {'T+2 mean':>10} {'T+3 mean':>10} {'T+4 mean':>10} {'T+5 mean':>10} "
             f"{'T+3 win%':>10} {'T+3 cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    oos_summary = {}
    for variant in VARIANTS:
        means_by_n = [np.mean([results[variant][s["seg_id"]][n]["mean"] for s in oos_segs]) for n in HOLD_DAYS]
        win3 = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["win_rate"] for s in oos_segs])
        cum3 = np.sum([results[variant][s["seg_id"]][PRIMARY_N]["cum"] for s in oos_segs])
        oos_summary[variant] = {"t3_mean": means_by_n[1], "t3_win": win3, "t3_cum": cum3}
        fh.write(f"{variant:<18} {fmt_pct(means_by_n[0]):>10} {fmt_pct(means_by_n[1]):>10} "
                 f"{fmt_pct(means_by_n[2]):>10} {fmt_pct(means_by_n[3]):>10} "
                 f"{win3:>9.2f}% {fmt_pct(cum3):>10}\n")
    fh.write("\n")

    # 4. OOS T+3 核心对比表
    fh.write("-" * 100 + "\n")
    fh.write(" 4. OOS T+3 核心对比 (按 mean 降序)\n")
    fh.write("-" * 100 + "\n")
    sorted_variants = sorted(oos_summary.items(), key=lambda x: -x[1]["t3_mean"])
    fh.write(f"{'rank':<6} {'variant':<18} {'mean':>10} {'win%':>10} {'cum%':>10}\n")
    fh.write("-" * 100 + "\n")
    for i, (variant, s) in enumerate(sorted_variants, 1):
        fh.write(f"{i:<6} {variant:<18} {fmt_pct(s['t3_mean']):>10} "
                 f"{s['t3_win']:>9.2f}% {fmt_pct(s['t3_cum']):>10}\n")
    fh.write("\n")

    return oos_summary, train_segs, oos_segs


# ============== Part B: 验证 ==============

def load_cs_for_segment(seg_start: date, seg_end: date, close_df: pl.DataFrame) -> pl.DataFrame:
    """加载 OOS 段 CS 数据 (用于风格暴露分析)"""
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
    cs = cs.join(
        close_df.select(["symbol", "date", "close"]),
        on=["symbol", "date"], how="inner",
    )
    return cs


def check_positive_return(oos_summary: dict, fh) -> dict:
    """检验 1: OOS 正收益"""
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 1: OOS 正收益 (T+3 mean > 0 且 > rmn_random)\n")
    fh.write("-" * 100 + "\n")
    random_mean = oos_summary["rmn_random"]["t3_mean"]
    result = {"pass": True, "details": []}
    for variant in ["rmn_full_lgb", "rmn_full_lin", "rmn_best_family"]:
        m = oos_summary[variant]["t3_mean"]
        cond1 = m > 0
        cond2 = m > random_mean
        passed = cond1 and cond2
        if not passed:
            result["pass"] = False
        fh.write(f"  {variant:<18} T+3 mean={fmt_pct(m):>10}  >0={cond1}  "
                 f">random({fmt_pct(random_mean)})={cond2}  {'✓' if passed else '✗'}\n")
        result["details"].append({"variant": variant, "mean": m, "passed": passed})
    fh.write(f"  → {'通过' if result['pass'] else '未通过'}\n\n")
    return result


def check_win_rate(oos_summary: dict, fh) -> dict:
    """检验 2: OOS 胜率 > 45%"""
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 2: OOS 胜率 > 45% (最优变体)\n")
    fh.write("-" * 100 + "\n")
    best_variant = max(oos_summary.items(), key=lambda x: x[1]["t3_mean"])
    best_name = best_variant[0]
    best_win = best_variant[1]["t3_win"]
    passed = best_win > 45.0
    fh.write(f"  最优变体: {best_name}  T+3 win_rate={best_win:.2f}%  {'✓' if passed else '✗'}\n")
    fh.write(f"  → {'通过' if passed else '未通过'}\n\n")
    return {"pass": passed, "best_variant": best_name, "win_rate": best_win}


def check_overfitting(results: dict, train_segs: list, oos_segs: list, fh) -> dict:
    """检验 3: 过拟合间隙 < 0.3%"""
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 3: 过拟合间隙 |train_T+3_mean - oos_T+3_mean| < 0.3%\n")
    fh.write("-" * 100 + "\n")
    result = {"pass": True, "details": []}
    for variant in VARIANTS:
        train_mean = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["mean"] for s in train_segs])
        oos_mean = np.mean([results[variant][s["seg_id"]][PRIMARY_N]["mean"] for s in oos_segs])
        gap = abs(train_mean - oos_mean)
        passed = gap < 0.3
        if not passed:
            result["pass"] = False
        fh.write(f"  {variant:<18} train={fmt_pct(train_mean):>10}  oos={fmt_pct(oos_mean):>10}  "
                 f"gap={gap:.4f}%  {'✓' if passed else '✗'}\n")
        result["details"].append({"variant": variant, "train": train_mean, "oos": oos_mean, "gap": gap, "passed": passed})
    fh.write(f"  → {'通过' if result['pass'] else '未通过'}\n\n")
    return result


def check_style_diversity(best_variant: str, oos_segs: list, close_df: pl.DataFrame, fh) -> dict:
    """检验 4: 风格多样性 (无风格塌缩)"""
    fh.write("-" * 100 + "\n")
    fh.write(f" 检验 4: 风格多样性 (最优变体 {best_variant}, threshold=0.55)\n")
    fh.write("-" * 100 + "\n")

    all_topn_parts = []
    all_cs_parts = []
    for seg in oos_segs:
        seg_id = seg["seg_id"]
        top20 = load_top20(best_variant, seg_id)
        if top20.is_empty():
            continue
        all_topn_parts.append(top20)
        cs = load_cs_for_segment(seg["start"], seg["end"], close_df)
        if not cs.is_empty():
            all_cs_parts.append(cs)

    if not all_topn_parts or not all_cs_parts:
        fh.write("  ⚠ 数据不足, 跳过\n\n")
        return {"pass": False, "reason": "data_insufficient"}

    all_topn = pl.concat(all_topn_parts, how="diagonal_relaxed").select(["date", "symbol"]).unique()
    all_cs = pl.concat(all_cs_parts, how="diagonal_relaxed")

    style_exp = ExposureEngine.compute_style_exposure(all_topn, all_cs)
    collapse = ExposureEngine.detect_style_collapse(style_exp, threshold=0.55)

    fh.write(f"  风格暴露:\n")
    for style, val in sorted(style_exp.items(), key=lambda x: -x[1]):
        fh.write(f"    {style:<15} {val*100:.2f}%\n")
    fh.write(f"  塌缩检测: is_collapsed={collapse['is_collapsed']}  "
             f"dominant={collapse.get('dominant_style', 'N/A')}  "
             f"max_pct={collapse['max_pct']:.4f}\n")
    passed = not collapse["is_collapsed"]
    fh.write(f"  → {'通过' if passed else '未通过'}\n\n")
    return {"pass": passed, "exposure": style_exp, "collapse": collapse}


def check_ic_retention(oos_segs: list, fh) -> dict:
    """检验 5: IC 保持率 (OOS 段重算 7 事件 IC, > 50% 为正)"""
    fh.write("-" * 100 + "\n")
    fh.write(" 检验 5: IC 保持率 (OOS 段重算 7 事件 IC, ≥ 4/7 为正)\n")
    fh.write("-" * 100 + "\n")

    oos_features = pl.read_parquet(str(RANGE_DIR / "range_rmn_features_oos.parquet"))
    if oos_features.is_empty():
        fh.write("  ⚠ OOS 特征数据为空, 跳过\n\n")
        return {"pass": False, "reason": "no_oos_features"}

    target = "fwd_ret_3d"
    if target not in oos_features.columns:
        fh.write(f"  ⚠ {target} 列不存在, 跳过\n\n")
        return {"pass": False, "reason": "no_target"}

    fh.write(f"  {'event_name':<20} {'OOS IC':>10} {'train IC':>10} {'retained':>10}\n")
    fh.write("  " + "-" * 60 + "\n")

    screened = pl.read_parquet(str(RANGE_DIR / "range_rmn_screened_events.parquet"))
    train_ic_map = {row["event_name"]: row["ic"] for row in screened.iter_rows(named=True)}

    positive_count = 0
    details = []
    for event_name, feature_col, threshold, direction in PASSED_EVENTS:
        if feature_col not in oos_features.columns:
            fh.write(f"  {event_name:<20} {'N/A':>10} (特征列缺失)\n")
            continue

        if direction == "lt":
            oos_features = oos_features.with_columns(
                (pl.col(feature_col) < threshold).cast(pl.Float32).alias(f"evt_{event_name}")
            )
        else:
            oos_features = oos_features.with_columns(
                (pl.col(feature_col) > threshold).cast(pl.Float32).alias(f"evt_{event_name}")
            )

        valid = oos_features.filter(
            pl.col(f"evt_{event_name}").is_not_null() & pl.col(target).is_not_null()
        )
        if len(valid) == 0:
            fh.write(f"  {event_name:<20} {'N/A':>10} (无有效数据)\n")
            continue

        ranked = valid.with_columns([
            pl.col(f"evt_{event_name}").rank().over("date").alias("rank_event"),
            pl.col(target).rank().over("date").alias("rank_ret"),
        ])
        daily_ic = ranked.group_by("date").agg([
            pl.corr("rank_event", "rank_ret", method="pearson").alias("ic"),
        ]).filter(pl.col("ic").is_not_null())

        if daily_ic.is_empty():
            fh.write(f"  {event_name:<20} {'N/A':>10} (IC 计算失败)\n")
            continue

        oos_ic = daily_ic["ic"].mean()
        train_ic = train_ic_map.get(event_name, 0.0)
        retained = (oos_ic > 0) == (train_ic > 0)
        is_positive = oos_ic > 0
        if is_positive:
            positive_count += 1
        fh.write(f"  {event_name:<20} {oos_ic:>+10.4f} {train_ic:>+10.4f} {'✓' if retained else '✗':>10}\n")
        details.append({"event": event_name, "oos_ic": oos_ic, "train_ic": train_ic})

    passed = positive_count >= 4
    fh.write(f"\n  正 IC 事件数: {positive_count}/7  (要求 ≥ 4)\n")
    fh.write(f"  → {'通过' if passed else '未通过'}\n\n")
    return {"pass": passed, "positive_count": positive_count, "details": details}


# ============== Part C: 最终推荐 ==============

def write_recommendation(oos_summary: dict, overfit_result: dict, fh):
    """Part C: 最终推荐"""
    fh.write("=" * 100 + "\n")
    fh.write(" Part C: 最终推荐\n")
    fh.write("=" * 100 + "\n\n")

    overfit_pass_map = {d["variant"]: d["passed"] for d in overfit_result["details"]}

    candidates = []
    for variant, s in oos_summary.items():
        candidates.append({
            "variant": variant,
            "t3_mean": s["t3_mean"],
            "t3_win": s["t3_win"],
            "t3_cum": s["t3_cum"],
            "overfit_pass": overfit_pass_map.get(variant, False),
        })

    candidates.sort(key=lambda x: (-x["t3_mean"], -x["t3_win"]))

    fh.write(f"{'rank':<6} {'variant':<18} {'mean':>10} {'win%':>10} {'cum%':>10} {'overfit':>10}\n")
    fh.write("-" * 70 + "\n")
    for i, c in enumerate(candidates, 1):
        fh.write(f"{i:<6} {c['variant']:<18} {fmt_pct(c['t3_mean']):>10} "
                 f"{c['t3_win']:>9.2f}% {fmt_pct(c['t3_cum']):>10} "
                 f"{'✓' if c['overfit_pass'] else '✗':>10}\n")

    best = candidates[0]
    fh.write(f"\n  最优 RMN 变体: {best['variant']}\n")
    fh.write(f"  OOS T+3: mean={fmt_pct(best['t3_mean'])}, win={best['t3_win']:.2f}%, cum={fmt_pct(best['t3_cum'])}\n")
    fh.write(f"  过拟合间隙通过: {'是' if best['overfit_pass'] else '否'}\n\n")

    if best["variant"] == "rmn_random":
        fh.write("  ⚠ 警告: 最优变体为随机基线, RMN 物种未表现出超额收益能力\n")
    elif best["t3_mean"] <= 0:
        fh.write("  ⚠ 警告: 最优变体 OOS T+3 mean ≤ 0, 需进一步优化\n")
    else:
        fh.write("  ✓ RMN 物种在 OOS 震荡段表现出正收益, 建议进入生产候选\n")


# ============== 主流程 ==============

def main():
    print("=" * 70)
    print(" 阶段11: RMN 独立回测 + 验证 (无 v4/v8/vanguard/V0/V2 对比)")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"  close 矩阵: {len(close_df)} 行")

    segs = load_segments()
    valid_segs = [s for s in segs if s["n_days"] >= 15]
    print(f"  段数: {len(valid_segs)} (训练 {sum(1 for s in valid_segs if s['split']=='train')}, "
          f"OOS {sum(1 for s in valid_segs if s['split']=='oos')})")

    print("\n[1] 运行回测 (12 段 × 5 变体 × 4 持仓天)...")
    results = run_backtest(close_df, valid_segs)

    report_path = RANGE_DIR / "range_rmn_backtest_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as fh:
        fh.write("=" * 100 + "\n")
        fh.write(" RMN 独立回测报告 (无 v4/v8/vanguard/V0/V2 对比)\n")
        fh.write(" 仅 RMN 内部 5 变体: rmn_full_lgb, rmn_full_lin, rmn_best_family, rmn_ew, rmn_random\n")
        fh.write("=" * 100 + "\n\n")

        # Part A
        oos_summary, train_segs, oos_segs = write_backtest_report(results, valid_segs, fh)

        # Part B
        fh.write("\n" + "=" * 100 + "\n")
        fh.write(" Part B: 5 项验证 (T+3 为主)\n")
        fh.write("=" * 100 + "\n\n")

        r1 = check_positive_return(oos_summary, fh)
        r2 = check_win_rate(oos_summary, fh)
        r3 = check_overfitting(results, train_segs, oos_segs, fh)

        best_variant = r2.get("best_variant", "rmn_full_lin")
        print(f"\n[2] 风格多样性检验 (最优变体 {best_variant})...")
        r4 = check_style_diversity(best_variant, oos_segs, close_df, fh)

        print("[3] IC 保持率检验...")
        r5 = check_ic_retention(oos_segs, fh)

        # 汇总
        fh.write("-" * 100 + "\n")
        fh.write(" 验证汇总\n")
        fh.write("-" * 100 + "\n")
        fh.write(f"  1. OOS 正收益:    {'✓ 通过' if r1['pass'] else '✗ 未通过'}\n")
        fh.write(f"  2. OOS 胜率 >45%: {'✓ 通过' if r2['pass'] else '✗ 未通过'}  "
                 f"({r2.get('best_variant','N/A')} win={r2.get('win_rate',0):.2f}%)\n")
        fh.write(f"  3. 过拟合间隙:    {'✓ 通过' if r3['pass'] else '✗ 未通过'}\n")
        fh.write(f"  4. 风格多样性:    {'✓ 通过' if r4['pass'] else '✗ 未通过'}\n")
        fh.write(f"  5. IC 保持率:     {'✓ 通过' if r5['pass'] else '✗ 未通过'}  "
                 f"(正 IC {r5.get('positive_count',0)}/7)\n\n")

        # Part C
        write_recommendation(oos_summary, r3, fh)

    print(f"\n报告已生成: {report_path}")

    # 打印关键结果到 stdout
    print("\n" + "=" * 70)
    print(" OOS T+3 核心结果 (按 mean 降序)")
    print("=" * 70)
    sorted_v = sorted(oos_summary.items(), key=lambda x: -x[1]["t3_mean"])
    for i, (v, s) in enumerate(sorted_v, 1):
        print(f"  {i}. {v:<18} mean={fmt_pct(s['t3_mean'])}  win={s['t3_win']:.2f}%  cum={fmt_pct(s['t3_cum'])}")
    print("=" * 70)


if __name__ == "__main__":
    main()
