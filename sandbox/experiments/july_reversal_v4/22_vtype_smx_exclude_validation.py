"""22 vtype close_vs_smx>3% 排除规则严格验证
==================================================

目的: 验证 21 号分析的"vtype 应排除 close_vs_smx>3%"结论是否稳定可信

验证维度:
  1. 按年分桶验证: 看 5 个年份 E_>>3% 桶是否都是负向 (避免单一年极端值)
  2. 不同 forward horizon (T+3d/T+5d/T+10d): 看结论是否一致
  3. 不同阈值 (2%/3%/4%/5%): 找最优阈值
  4. vtype 实际 top20 picks 中 E_>>3% 的表现 (验证生产场景)
  5. vtype n_hits 分层验证 (排除是否只对 n_hits=1 有效)

输出:
  /home/falltree/zt-lab/sandbox/experiments/july_reversal_v4/
    22_vtype_smx_exclude_validation_report.txt
    22_vtype_smx_exclude_validation_detail.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")
SANDBOX_DIR = PROJECT_ROOT / "sandbox" / "experiments"
OUT_DIR = SANDBOX_DIR / "july_reversal_v4"
REPORT_PATH = OUT_DIR / "22_vtype_smx_exclude_validation_report.txt"
DETAIL_PATH = OUT_DIR / "22_vtype_smx_exclude_validation_detail.parquet"

RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
VTYPE_TOP20_PATH = SANDBOX_DIR / "vtype_top20.parquet"
SMX_STATE_PATH = SANDBOX_DIR / "smx_state.parquet"

START_DATE = date(2022, 1, 4)
END_DATE = date(2026, 7, 17)
WARMUP_DAYS = 200

YEAR_CHUNKS = [
    (date(2022, 1, 4), date(2022, 12, 31)),
    (date(2023, 1, 1), date(2023, 12, 31)),
    (date(2024, 1, 1), date(2024, 12, 31)),
    (date(2025, 1, 1), date(2025, 12, 31)),
    (date(2026, 1, 1), date(2026, 7, 17)),
]

VTYPE_FACTORS = ["rsi1", "macd", "k", "cci"]
ROLL_WINDOW = 120
Z_P10 = -1.282


def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
    files = []
    cur_y, cur_m = start.year, start.month
    end_y, end_m = end.year, end.month
    while (cur_y, cur_m) <= (end_y, end_m):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_vtype_pool_year(year_start: date, year_end: date) -> pl.DataFrame:
    """加载单年 vtype 候选池 (n_hits >= 1) + close + SMX state

    Returns:
        DataFrame [symbol, date, close, vtype_n_hits, close_vs_smx, smx_slope_5, ...]
    """
    warmup_start = year_start - timedelta(days=WARMUP_DAYS)

    # CS 因子 (只加载 vtype 需要的4个因子 + symbol/date/year/month)
    cs_files = _list_parquet_files(warmup_start, year_end, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()
    cs = pl.read_parquet(cs_files)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= year_end))

    # raw close
    raw_files = _list_parquet_files(warmup_start, year_end, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "close"])
    ohlcv = ohlcv.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= year_end))

    df = ohlcv.join(cs, on=["symbol", "date"], how="inner")
    del ohlcv, cs
    gc.collect()

    # 计算 vtype extreme_low hits
    for f in VTYPE_FACTORS:
        if f not in df.columns:
            continue
        c = pl.col(f)
        rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
        rs = c.rolling_std(ROLL_WINDOW).over("symbol")
        df = df.with_columns((rm + Z_P10 * rs).cast(pl.Float32).alias(f"_p10_{f}"))
        df = df.with_columns(
            ((c <= pl.col(f"_p10_{f}")) & c.is_not_null()).alias(f"_hit_{f}")
        )
    hit_cols = [f"_hit_{f}" for f in VTYPE_FACTORS if f"_hit_{f}" in df.columns]
    if not hit_cols:
        return pl.DataFrame()
    df = df.with_columns(
        pl.sum_horizontal([pl.col(c).cast(pl.Int32) for c in hit_cols]).alias("vtype_n_hits")
    )

    # 过滤 vtype 候选池 (n_hits >= 1)
    df = df.filter(pl.col("vtype_n_hits") >= 1)

    # 只保留目标年份 (丢弃 warmup)
    df = df.filter((pl.col("date") >= year_start) & (pl.col("date") <= year_end))

    # 计算 forward returns (T+3, T+5, T+10)
    df = df.sort(["symbol", "date"])
    for h in [3, 5, 10]:
        df = df.with_columns(
            pl.col("close").shift(-h).over("symbol").alias(f"_close_fwd_{h}d")
        )
        df = df.with_columns(
            ((pl.col(f"_close_fwd_{h}d") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias(f"ret_{h}d_fwd")
        )
        df = df.drop(f"_close_fwd_{h}d")

    return df


def load_smx_state() -> pl.DataFrame:
    return pl.read_parquet(str(SMX_STATE_PATH))


def _fmt_pct(x, prec=2):
    if x is None:
        return "N/A"
    return f"{x*100:.{prec}f}%"


def _fmt_delta(x, prec=2):
    if x is None:
        return "N/A"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x*100:.{prec}f}%"


def classify(delta, n, threshold=0.005, min_n=200):
    if delta is None or n is None or n < min_n:
        return "样本不足"
    if delta > threshold:
        return "正向增强"
    if delta < -threshold:
        return "负向减损"
    return "中性"


# ============================================================
# 验证 1: 按年 × close_vs_smx 分桶
# ============================================================

def validate_by_year(pool: pl.DataFrame) -> pl.DataFrame:
    """按年 × close_vs_smx 桶 分析 ret_5d_fwd"""
    pool = pool.with_columns(pl.col("date").dt.year().alias("year"))
    pool = pool.with_columns(
        pl.when(pl.col("close_vs_smx") < -3.0).then(pl.lit("A_<<-3%"))
        .when(pl.col("close_vs_smx") < -1.0).then(pl.lit("B_-3~-1%"))
        .when(pl.col("close_vs_smx") <= 1.0).then(pl.lit("C_-1~1%"))
        .when(pl.col("close_vs_smx") <= 3.0).then(pl.lit("D_1~3%"))
        .otherwise(pl.lit("E_>>3%"))
        .alias("cvs_bucket")
    )
    stats = (
        pool.group_by(["year", "cvs_bucket"])
        .agg([
            pl.len().alias("n"),
            pl.col("ret_5d_fwd").mean().alias("mean_ret"),
            (pl.col("ret_5d_fwd") > 0).mean().alias("win_rate"),
            (pl.col("ret_5d_fwd") < -0.05).mean().alias("big_dn_rate"),
        ])
        .sort(["year", "cvs_bucket"])
    )
    # 计算每年整体池均值
    year_total = (
        pool.group_by("year")
        .agg(pl.col("ret_5d_fwd").mean().alias("year_mean_ret"))
        .sort("year")
    )
    stats = stats.join(year_total, on="year", how="left")
    stats = stats.with_columns(
        (pl.col("mean_ret") - pl.col("year_mean_ret")).alias("delta_vs_year_pool")
    )
    return stats


# ============================================================
# 验证 2: 不同 forward horizon
# ============================================================

def validate_by_horizon(pool: pl.DataFrame) -> pl.DataFrame:
    """不同 horizon (T+3d/T+5d/T+10d) × close_vs_smx>3% vs 其他"""
    pool = pool.with_columns(
        (pl.col("close_vs_smx") > 3.0).alias("is_E_gt_3pct")
    )
    rows = []
    for h in [3, 5, 10]:
        col = f"ret_{h}d_fwd"
        if col not in pool.columns:
            continue
        sub = pool.filter(pl.col(col).is_not_null())
        if sub.is_empty():
            continue
        total_mean = sub[col].mean()
        for is_e in [True, False]:
            sub_e = sub.filter(pl.col("is_E_gt_3pct") == is_e)
            if sub_e.is_empty():
                continue
            n = len(sub_e)
            mean_ret = sub_e[col].mean()
            win = (sub_e[col] > 0).mean()
            big_dn = (sub_e[col] < -0.05).mean()
            delta = mean_ret - total_mean if mean_ret is not None else None
            rows.append({
                "horizon": h, "group": "E_>>3%" if is_e else "others",
                "n": n, "mean_ret": mean_ret, "delta_vs_pool": delta,
                "win_rate": win, "big_dn_rate": big_dn,
                "pool_n": len(sub), "pool_mean_ret": total_mean,
            })
    return pl.DataFrame(rows)


# ============================================================
# 验证 3: 不同阈值
# ============================================================

def validate_thresholds(pool: pl.DataFrame) -> pl.DataFrame:
    """不同 close_vs_smx 阈值 (2/3/4/5%) 的排除效果"""
    rows = []
    for thr in [2.0, 3.0, 4.0, 5.0]:
        sub = pool.filter(pl.col("ret_5d_fwd").is_not_null())
        if sub.is_empty():
            continue
        total_mean = sub["ret_5d_fwd"].mean()
        # 排除 >= thr 的股票
        kept = sub.filter(pl.col("close_vs_smx") < thr)
        excluded = sub.filter(pl.col("close_vs_smx") >= thr)
        if kept.is_empty() or excluded.is_empty():
            continue
        kept_mean = kept["ret_5d_fwd"].mean()
        excl_mean = excluded["ret_5d_fwd"].mean()
        kept_win = (kept["ret_5d_fwd"] > 0).mean()
        excl_win = (excluded["ret_5d_fwd"] > 0).mean()
        kept_bdn = (kept["ret_5d_fwd"] < -0.05).mean()
        excl_bdn = (excluded["ret_5d_fwd"] < -0.05).mean()
        rows.append({
            "threshold_pct": thr,
            "kept_n": len(kept), "excluded_n": len(excluded),
            "kept_mean_ret": kept_mean, "excluded_mean_ret": excl_mean,
            "kept_win_rate": kept_win, "excluded_win_rate": excl_win,
            "kept_big_dn_rate": kept_bdn, "excluded_big_dn_rate": excl_bdn,
            "delta_kept_vs_pool": kept_mean - total_mean,
            "delta_excluded_vs_pool": excl_mean - total_mean,
            "delta_excluded_minus_kept": excl_mean - kept_mean,
        })
    return pl.DataFrame(rows)


# ============================================================
# 验证 4: vtype 实际 top20 picks 中 E_>>3% 的表现
# ============================================================

def validate_top20_picks() -> pl.DataFrame:
    """加载 vtype 实际 top20 picks, join SMX, 分析 E_>>3% 表现"""
    if not VTYPE_TOP20_PATH.exists():
        return pl.DataFrame()
    picks = pl.read_parquet(str(VTYPE_TOP20_PATH))
    if picks.is_empty():
        return pl.DataFrame()

    # 加载 SMX state
    smx = pl.read_parquet(str(SMX_STATE_PATH))
    smx = smx.select(["symbol", "date", "close_vs_smx", "smx_slope_5"])

    # join
    picks = picks.join(smx, on=["symbol", "date"], how="left")
    del smx
    gc.collect()

    # 加载 raw close 用于 forward return
    raw_files = _list_parquet_files(START_DATE - timedelta(days=10),
                                    END_DATE + timedelta(days=15), RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()
    ohlcv = pl.read_parquet(raw_files, columns=["symbol", "date", "close"])
    ohlcv = ohlcv.filter(
        (pl.col("date") >= START_DATE - timedelta(days=10)) &
        (pl.col("date") <= END_DATE + timedelta(days=15))
    )

    # 计算 T+5d forward return (基于 trade date close → 5天后 close)
    picks = picks.sort(["symbol", "date"])
    # 用 join 方式获取未来5日close
    picks = picks.join(
        ohlcv.rename({"close": "close_t"}), on=["symbol", "date"], how="left"
    )
    # 计算未来5日 (使用 raw close 的 shift)
    ohlcv_sorted = ohlcv.sort(["symbol", "date"])
    ohlcv_fwd = ohlcv_sorted.with_columns(
        pl.col("close").shift(-5).over("symbol").alias("close_t5_fwd")
    ).with_columns(
        pl.col("date").alias("date_t")
    ).select(["symbol", "date_t", "close_t5_fwd"])
    picks = picks.join(ohlcv_fwd.rename({"date_t": "date"}), on=["symbol", "date"], how="left")
    picks = picks.with_columns(
        ((pl.col("close_t5_fwd") / pl.col("close_t")) - 1.0)
        .cast(pl.Float32).alias("ret_5d_fwd")
    )

    # 分组: E_>>3% vs others
    picks = picks.with_columns(
        (pl.col("close_vs_smx") > 3.0).alias("is_E_gt_3pct")
    )
    picks = picks.filter(pl.col("ret_5d_fwd").is_not_null())

    rows = []
    total_mean = picks["ret_5d_fwd"].mean()
    for is_e in [True, False]:
        sub = picks.filter(pl.col("is_E_gt_3pct") == is_e)
        if sub.is_empty():
            continue
        n = len(sub)
        mean_ret = sub["ret_5d_fwd"].mean()
        win = (sub["ret_5d_fwd"] > 0).mean()
        big_dn = (sub["ret_5d_fwd"] < -0.05).mean()
        delta = mean_ret - total_mean if mean_ret is not None else None
        rows.append({
            "group": "E_>>3%" if is_e else "others",
            "n": n, "mean_ret_5d_fwd": mean_ret,
            "delta_vs_pool": delta, "win_rate": win, "big_dn_rate": big_dn,
            "pool_n": len(picks), "pool_mean_ret": total_mean,
        })
    return pl.DataFrame(rows)


# ============================================================
# 验证 5: n_hits 分层
# ============================================================

def validate_by_nhits(pool: pl.DataFrame) -> pl.DataFrame:
    """n_hits 分层 × E_>>3% 验证"""
    pool = pool.filter(pl.col("ret_5d_fwd").is_not_null())
    pool = pool.with_columns(
        (pl.col("close_vs_smx") > 3.0).alias("is_E_gt_3pct")
    )
    rows = []
    for n_hits in [1, 2, 3, 4]:
        sub = pool.filter(pl.col("vtype_n_hits") == n_hits)
        if sub.is_empty():
            continue
        sub_total_mean = sub["ret_5d_fwd"].mean()
        for is_e in [True, False]:
            sub_e = sub.filter(pl.col("is_E_gt_3pct") == is_e)
            if sub_e.is_empty():
                continue
            n = len(sub_e)
            mean_ret = sub_e["ret_5d_fwd"].mean()
            win = (sub_e["ret_5d_fwd"] > 0).mean()
            big_dn = (sub_e["ret_5d_fwd"] < -0.05).mean()
            delta = mean_ret - sub_total_mean if mean_ret is not None else None
            rows.append({
                "n_hits": n_hits, "group": "E_>>3%" if is_e else "others",
                "n": n, "mean_ret_5d_fwd": mean_ret,
                "delta_vs_nhits_pool": delta,
                "win_rate": win, "big_dn_rate": big_dn,
                "nhits_pool_n": len(sub), "nhits_pool_mean": sub_total_mean,
            })
    return pl.DataFrame(rows)


# ============================================================
# 主流程
# ============================================================

def main():
    t0 = time.time()
    print("=" * 100)
    print(" 22 vtype close_vs_smx>3% 排除规则严格验证")
    print("=" * 100)

    # 加载 SMX state
    print(f"\n[1/6] 加载 SMX 状态")
    smx = load_smx_state()
    print(f"  SMX: {len(smx):,} 行")

    # 加载 vtype 候选池 (按年分块)
    print(f"\n[2/6] 加载 vtype 候选池 (按年分块)")
    pool_list = []
    for y_start, y_end in YEAR_CHUNKS:
        print(f"  {y_start.year}...")
        df = load_vtype_pool_year(y_start, y_end)
        if df.is_empty():
            continue
        # join SMX
        df = df.join(smx, on=["symbol", "date"], how="left")
        df = df.filter(pl.col("close_vs_smx").is_not_null())
        pool_list.append(df)
        print(f"    vtype 候选池: {len(df):,} 行")
    pool = pl.concat(pool_list, how="diagonal_relaxed")
    del pool_list, smx
    gc.collect()
    print(f"  合并 vtype 候选池: {len(pool):,} 行")

    # 验证 1: 按年 × close_vs_smx 分桶
    print(f"\n[3/6] 验证 1: 按年 × close_vs_smx 分桶")
    by_year_stats = validate_by_year(pool)
    print(f"  按年统计: {len(by_year_stats)} 行")

    # 验证 2: 不同 horizon
    print(f"\n[4/6] 验证 2: 不同 forward horizon (T+3d/T+5d/T+10d)")
    horizon_stats = validate_by_horizon(pool)
    print(f"  horizon 统计: {len(horizon_stats)} 行")

    # 验证 3: 不同阈值
    print(f"\n[5/6] 验证 3: 不同阈值 (2%/3%/4%/5%)")
    threshold_stats = validate_thresholds(pool)
    print(f"  阈值统计: {len(threshold_stats)} 行")

    # 验证 4: 实际 top20 picks
    print(f"\n[6/6] 验证 4: vtype 实际 top20 picks × E_>>3% 表现")
    top20_stats = validate_top20_picks()
    print(f"  top20 统计: {len(top20_stats)} 行")

    # 验证 5: n_hits 分层
    print(f"\n[7/7] 验证 5: n_hits 分层 × E_>>3%")
    nhits_stats = validate_by_nhits(pool)
    print(f"  n_hits 分层统计: {len(nhits_stats)} 行")

    # 写报告
    print(f"\n[Report] 写报告...")
    write_report(by_year_stats, horizon_stats, threshold_stats,
                 top20_stats, nhits_stats, pool)
    save_detail(by_year_stats, horizon_stats, threshold_stats,
                top20_stats, nhits_stats)

    print(f"\n  总耗时: {time.time()-t0:.0f}s")


def write_report(by_year_stats, horizon_stats, threshold_stats,
                 top20_stats, nhits_stats, pool):
    lines = []
    lines.append("=" * 100)
    lines.append(" 22 vtype close_vs_smx>3% 排除规则严格验证报告")
    lines.append("=" * 100)
    lines.append("")
    lines.append("目的: 验证 21 号分析发现的 'vtype 应排除 close_vs_smx>3%' 是否稳定可信")
    lines.append("")
    lines.append("验证维度:")
    lines.append("  1. 按年分桶: 5个年份 E_>>3% 桶是否都负向 (避免单一年极端值)")
    lines.append("  2. 不同 horizon (T+3d/T+5d/T+10d): 结论一致性")
    lines.append("  3. 不同阈值 (2%/3%/4%/5%): 找最优阈值")
    lines.append("  4. vtype 实际 top20 picks 中 E_>>3% 的表现 (生产场景)")
    lines.append("  5. n_hits 分层验证 (排除是否对所有 n_hits 都有效)")
    lines.append("")

    # 候选池概览
    pool_n = len(pool)
    pool_mean = pool["ret_5d_fwd"].mean()
    pool_e_n = len(pool.filter(pl.col("close_vs_smx") > 3.0))
    pool_e_pct = pool_e_n / pool_n * 100 if pool_n else 0
    lines.append(f"vtype 候选池总样本: {pool_n:,}")
    lines.append(f"  整体平均 T+5d: {_fmt_pct(pool_mean)}")
    lines.append(f"  E_>>3% 样本: {pool_e_n:,} ({pool_e_pct:.2f}%)")
    lines.append("")

    # 验证 1
    lines.append("=" * 100)
    lines.append(" 验证 1: 按年 × close_vs_smx 分桶 (T+5d)")
    lines.append("=" * 100)
    lines.append(f"{'年份':<8}{'桶':<12}{'n':>8}{'平均T+5d':>12}{'Δvs年池':>10}"
                 f"{'胜率':>8}{'大跌<-5%':>10}  评估")
    lines.append("-" * 100)
    for row in by_year_stats.iter_rows(named=True):
        cls = classify(row["delta_vs_year_pool"], row["n"])
        lines.append(
            f"{row['year']:<8}{row['cvs_bucket']:<12}{row['n']:>8,}"
            f"{_fmt_pct(row['mean_ret']):>12}{_fmt_delta(row['delta_vs_year_pool']):>10}"
            f"{_fmt_pct(row['win_rate']):>8}{_fmt_pct(row['big_dn_rate']):>10}  {cls}"
        )
    lines.append("")

    # 验证 2
    lines.append("=" * 100)
    lines.append(" 验证 2: 不同 forward horizon × E_>>3% vs others")
    lines.append("=" * 100)
    lines.append(f"{'horizon':<10}{'组':<10}{'n':>8}{'平均收益':>12}{'Δvs池':>10}"
                 f"{'胜率':>8}{'大跌':>8}  评估")
    lines.append("-" * 100)
    for row in horizon_stats.iter_rows(named=True):
        cls = classify(row["delta_vs_pool"], row["n"])
        lines.append(
            f"T+{row['horizon']}d{'':<5}{row['group']:<10}{row['n']:>8,}"
            f"{_fmt_pct(row['mean_ret']):>12}{_fmt_delta(row['delta_vs_pool']):>10}"
            f"{_fmt_pct(row['win_rate']):>8}{_fmt_pct(row['big_dn_rate']):>8}  {cls}"
        )
    lines.append("")

    # 验证 3
    lines.append("=" * 100)
    lines.append(" 验证 3: 不同阈值排除效果 (T+5d)")
    lines.append("=" * 100)
    lines.append(f"{'阈值':<8}{'保留n':>10}{'排除n':>10}"
                 f"{'保留均值':>12}{'排除均值':>12}{'排除-保留':>12}"
                 f"{'保留大跌':>10}{'排除大跌':>10}")
    lines.append("-" * 100)
    for row in threshold_stats.iter_rows(named=True):
        lines.append(
            f">{row['threshold_pct']}%{'':<5}"
            f"{row['kept_n']:>10,}{row['excluded_n']:>10,}"
            f"{_fmt_pct(row['kept_mean_ret']):>12}{_fmt_pct(row['excluded_mean_ret']):>12}"
            f"{_fmt_delta(row['delta_excluded_minus_kept']):>12}"
            f"{_fmt_pct(row['kept_big_dn_rate']):>10}{_fmt_pct(row['excluded_big_dn_rate']):>10}"
        )
    lines.append("")

    # 验证 4
    lines.append("=" * 100)
    lines.append(" 验证 4: vtype 实际 top20 picks × E_>>3% 表现 (生产场景)")
    lines.append("=" * 100)
    if top20_stats.is_empty():
        lines.append("  (无 top20 数据)")
    else:
        lines.append(f"{'组':<10}{'n':>8}{'平均T+5d':>12}{'Δvs池':>10}"
                     f"{'胜率':>8}{'大跌':>8}  评估")
        lines.append("-" * 100)
        for row in top20_stats.iter_rows(named=True):
            cls = classify(row["delta_vs_pool"], row["n"])
            lines.append(
                f"{row['group']:<10}{row['n']:>8,}"
                f"{_fmt_pct(row['mean_ret_5d_fwd']):>12}{_fmt_delta(row['delta_vs_pool']):>10}"
                f"{_fmt_pct(row['win_rate']):>8}{_fmt_pct(row['big_dn_rate']):>8}  {cls}"
            )
    lines.append("")

    # 验证 5
    lines.append("=" * 100)
    lines.append(" 验证 5: n_hits 分层 × E_>>3% (T+5d)")
    lines.append("=" * 100)
    lines.append(f"{'n_hits':<8}{'组':<10}{'n':>8}{'平均T+5d':>12}{'Δvs分层池':>12}"
                 f"{'胜率':>8}{'大跌':>8}  评估")
    lines.append("-" * 100)
    for row in nhits_stats.iter_rows(named=True):
        cls = classify(row["delta_vs_nhits_pool"], row["n"])
        lines.append(
            f"{row['n_hits']:<8}{row['group']:<10}{row['n']:>8,}"
            f"{_fmt_pct(row['mean_ret_5d_fwd']):>12}{_fmt_delta(row['delta_vs_nhits_pool']):>12}"
            f"{_fmt_pct(row['win_rate']):>8}{_fmt_pct(row['big_dn_rate']):>8}  {cls}"
        )
    lines.append("")

    # 综合结论
    lines.append("=" * 100)
    lines.append(" 综合结论")
    lines.append("=" * 100)

    # 验证1总结: E_>>3% 在多少年份是负向
    e_by_year = by_year_stats.filter(pl.col("cvs_bucket") == "E_>>3%")
    e_neg_years = e_by_year.filter(pl.col("delta_vs_year_pool") < 0)
    e_total_years = len(e_by_year)
    e_neg_n = len(e_neg_years)
    lines.append(f"  验证1 [按年]: E_>>3% 在 {e_neg_n}/{e_total_years} 个年份是负向Δ")

    # 验证2总结: E_>>3% 在不同 horizon
    if not horizon_stats.is_empty():
        e_horizon = horizon_stats.filter(pl.col("group") == "E_>>3%")
        e_neg_h = e_horizon.filter(pl.col("delta_vs_pool") < 0)
        lines.append(f"  验证2 [horizon]: E_>>3% 在 {len(e_neg_h)}/{len(e_horizon)} 个 horizon 是负向Δ")

    # 验证3总结: 哪个阈值最优
    if not threshold_stats.is_empty():
        best = threshold_stats.sort("delta_excluded_minus_kept").row(0, named=True)
        lines.append(f"  验证3 [阈值]: 最优排除阈值 = >{best['threshold_pct']}% "
                     f"(排除-保留 = {_fmt_delta(best['delta_excluded_minus_kept'])})")

    # 验证4总结
    if not top20_stats.is_empty():
        e_top20 = top20_stats.filter(pl.col("group") == "E_>>3%")
        if not e_top20.is_empty():
            row = e_top20.row(0, named=True)
            cls = classify(row["delta_vs_pool"], row["n"])
            lines.append(f"  验证4 [top20]: 实际 top20 picks 中 E_>>3% 共 {row['n']} 只, "
                         f"Δ={_fmt_delta(row['delta_vs_pool'])} → {cls}")

    # 验证5总结
    if not nhits_stats.is_empty():
        e_nhits = nhits_stats.filter(pl.col("group") == "E_>>3%")
        e_nhits_neg = e_nhits.filter(pl.col("delta_vs_nhits_pool") < 0)
        lines.append(f"  验证5 [n_hits]: E_>>3% 在 {len(e_nhits_neg)}/{len(e_nhits)} 个 n_hits 层是负向Δ")

    # 最终建议
    lines.append("")
    lines.append("=" * 100)
    lines.append(" 最终建议")
    lines.append("=" * 100)
    if (e_neg_n >= 3 and  # 多数年份负向
        (not horizon_stats.is_empty() and len(e_neg_h) >= 2) and  # 多数 horizon 负向
        (not top20_stats.is_empty() and not e_top20.is_empty() and
         e_top20.row(0, named=True)["delta_vs_pool"] < 0)):  # top20 也负向
        lines.append("  ✅ 结论稳定可信, 建议在 vtype_species.py 中实施 close_vs_smx>3% 排除规则")
    else:
        lines.append("  ⚠ 结论不稳定, 不建议实施排除规则")
    lines.append("")
    lines.append("=" * 100)

    PathGuard.ensure_dir(REPORT_PATH.parent)
    PathGuard.write_bytes(str(REPORT_PATH), "\n".join(lines).encode("utf-8"))
    print(f"\n  报告已写入: {REPORT_PATH}")


def save_detail(by_year_stats, horizon_stats, threshold_stats,
                top20_stats, nhits_stats):
    dfs = []
    if not by_year_stats.is_empty():
        dfs.append(by_year_stats.with_columns(pl.lit("by_year").alias("validation")))
    if not horizon_stats.is_empty():
        dfs.append(horizon_stats.with_columns(pl.lit("by_horizon").alias("validation")))
    if not threshold_stats.is_empty():
        dfs.append(threshold_stats.with_columns(pl.lit("by_threshold").alias("validation")))
    if not top20_stats.is_empty():
        dfs.append(top20_stats.with_columns(pl.lit("top20_picks").alias("validation")))
    if not nhits_stats.is_empty():
        dfs.append(nhits_stats.with_columns(pl.lit("by_nhits").alias("validation")))
    if not dfs:
        return
    detail = pl.concat(dfs, how="diagonal_relaxed")
    PathGuard.write_parquet(detail, str(DETAIL_PATH))
    print(f"  详细数据: {DETAIL_PATH}  ({len(detail)} 行)")


if __name__ == "__main__":
    main()
