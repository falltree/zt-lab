"""SMX 增强效应深度分析
==================
对每个物种 (v2, v4, v8, vanguard, range_v11, cross_mp, vtype, reversal) 分析:

1. 按 SMX 角度 (smx_slope_5) 分桶, 评估各桶表现
   - < -1.0: 强向下
   - -1.0 ~ -0.5: 中向下
   - -0.5 ~ 0: 弱向下
   - 0 ~ 0.5: 弱向上 (理想突破区间)
   - 0.5 ~ 1.0: 中向上
   - > 1.0: 强向上 (可能过热)

2. 按 SMX 状态 (turning_up / flat / turning_dn / close_vs_smx) 分组对比

3. 各物种 top20 在不同 SMX 状态下的表现对比, 找出最佳 SMX 增强条件

4. 因子事件触发频率与 SMX 状态的交叉分析
   (统计每个物种的 top20 在不同 SMX 状态下触发了哪些33因子事件,
    以及事件触发 vs 未触发的收益对比)

研究假设:
  - v2/vanguard (强势突破): SMX 角度越大 (向上) 越准确
  - v8 (突破前夜): 平稳 / 拐头向上区间最佳
  - v4 (事件硬过滤): SMX 状态影响中性
  - vtype (V型反转): SMX 拐头向上确认最关键
  - cross_mp (跨周期): 多周期共振时 SMX 状态影响放大
  - reversal (逆势): SMX 是其核心因子, 关系最直接
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
EXP_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
SMX_STATE_PATH = EXP_DIR / "smx_state.parquet"

# 各物种 top20 parquet 路径
SPECIES_FILES = {
    "v2":       "acos21_mp_top20.parquet",
    "v4":       "hunter_v4_top20.parquet",
    "v8":       "hunter_v8_top20.parquet",
    "vanguard": "vanguard_top20.parquet",
    "cross_mp": "cross_mp_top20.parquet",
    "vtype":    "vtype_top20.parquet",
    "reversal": "reversal_top20.parquet",
}

# 物种特性描述
SPECIES_TRAITS = {
    "v2":       "强势突破 (多均线趋势检测)",
    "v4":       "事件硬过滤+Hunter排名",
    "v8":       "突破前夜特征 (已应用策略A过滤)",
    "vanguard": "先锋物种 (强势突破类)",
    "cross_mp": "跨周期 (日线+60min EOD)",
    "vtype":    "V型反转 (4因子extreme_low)",
    "reversal": "逆势物种 (SMX为核心因子)",
}

# SMX 角度分桶
SMX_BUCKETS = [
    ("强向下 (<-1.0)",      -999.0, -1.0),
    ("中向下 (-1.0,-0.5]",  -1.0,   -0.5),
    ("弱向下 (-0.5,0]",     -0.5,    0.0),
    ("弱向上 (0,0.5]",       0.0,    0.5),
    ("中向上 (0.5,1.0]",     0.5,    1.0),
    ("强向上 (>1.0)",        1.0,    999.0),
]

# SMX 状态分类
SMX_STATES = [
    ("smx_turning_up", "拐头向上"),
    ("smx_flat",       "平稳"),
    ("smx_turning_dn", "拐头向下"),
    ("close_vs_smx>0", "突破SMX"),
    ("close_vs_smx<-2", "远离SMX下方"),
]

HOLDING_DAYS = 10
TOP_N = 20


def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def get_future_returns_batch(picks_df, holding_days=HOLDING_DAYS):
    """批量计算上榜股票的未来收益 (复用17_smx_fusion_validation.py的逻辑)
    picks_df: date, symbol 列
    返回: date, symbol, max_ret, min_ret, last_ret
    """
    if picks_df.is_empty():
        return pl.DataFrame()

    all_dates = sorted(picks_df["date"].unique().to_list())
    all_syms = set(picks_df["symbol"].unique().to_list())

    start = all_dates[0]
    end = all_dates[-1] + timedelta(days=holding_days * 2)
    raw_files = _list_parquet_files(start, end, RAW_DAILY_DIR)
    if not raw_files:
        return pl.DataFrame()

    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "high", "low", "close"])
    raw = raw.filter(pl.col("symbol").is_in(list(all_syms)))

    pick_dates = set(all_dates)
    pick_close = (
        raw.filter(pl.col("date").is_in(list(pick_dates)))
        .select(["symbol", "date", "close"])
        .rename({"close": "pick_close", "date": "pick_date"})
    )

    future_raw = raw.filter(pl.col("date") > start)

    all_stats = []
    for target_dt in all_dates:
        day_picks = picks_df.filter(pl.col("date") == target_dt)
        if day_picks.is_empty():
            continue
        day_syms = day_picks["symbol"].to_list()
        end_dt = target_dt + timedelta(days=holding_days * 2)

        day_raw = future_raw.filter(
            (pl.col("date") > target_dt)
            & (pl.col("date") <= end_dt)
            & (pl.col("symbol").is_in(day_syms))
        ).sort(["symbol", "date"]).group_by("symbol", maintain_order=True).head(holding_days)

        if day_raw.is_empty():
            continue

        day_pc = pick_close.filter(
            (pl.col("pick_date") == target_dt)
            & (pl.col("symbol").is_in(day_syms))
        ).select(["symbol", "pick_close"])

        joined = day_raw.join(day_pc, on="symbol", how="inner")
        if joined.is_empty():
            continue

        joined = joined.with_columns([
            (pl.col("high") / pl.col("pick_close") - 1.0).alias("row_max_ret"),
            (pl.col("low") / pl.col("pick_close") - 1.0).alias("row_min_ret"),
            (pl.col("close") / pl.col("pick_close") - 1.0).alias("row_last_ret"),
        ])
        stats = joined.group_by("symbol").agg([
            pl.col("row_max_ret").max().alias("max_ret"),
            pl.col("row_min_ret").min().alias("min_ret"),
            pl.col("row_last_ret").last().alias("last_ret"),
            pl.col("date").count().alias("n_days"),
        ]).filter(pl.col("n_days") >= holding_days // 2)
        stats = stats.with_columns(pl.lit(target_dt).alias("date"))
        all_stats.append(stats)

    if not all_stats:
        return pl.DataFrame()

    return pl.concat(all_stats, how="diagonal_relaxed")


def evaluate_picks(picks_df, holding_days=HOLDING_DAYS):
    """评估 picks_df 的收益指标"""
    if picks_df.is_empty():
        return None
    stats = get_future_returns_batch(picks_df, holding_days)
    if stats.is_empty():
        return None
    n_total = len(stats)
    n_up = stats.filter(pl.col("last_ret") > 0.05).height
    n_dn = stats.filter(pl.col("min_ret") < -0.10).height
    n_big_dn = stats.filter(pl.col("min_ret") < -0.15).height
    avg_last = float(stats["last_ret"].mean())
    avg_min = float(stats["min_ret"].mean())
    avg_max = float(stats["max_ret"].mean())
    n_days = stats["date"].n_unique()
    daily_n = stats.group_by("date").agg(pl.len().alias("n"))
    avg_daily_n = float(daily_n["n"].mean()) if len(daily_n) > 0 else 0

    return {
        "n_total": n_total,
        "n_days": n_days,
        "avg_last": avg_last,
        "avg_min": avg_min,
        "avg_max": avg_max,
        "up_rate": n_up / n_total if n_total > 0 else 0,
        "dn_rate": n_dn / n_total if n_total > 0 else 0,
        "big_dn_rate": n_big_dn / n_total if n_total > 0 else 0,
        "avg_daily_n": avg_daily_n,
    }


def fmt_pct(x):
    return f"{x*100:.2f}%" if x is not None else "N/A"


def fmt_ret(x):
    return f"{x*100:+.2f}%" if x is not None else "N/A"


def analyze_smx_buckets(species_name, top20_df, smx_state):
    """分析物种在不同 SMX 角度桶下的表现

    Returns:
        list of dict, 每个桶的统计结果
    """
    # 只取 rank <= TOP_N
    picks = top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol", "score"])

    # join SMX 状态
    picks_with_smx = picks.join(
        smx_state.select(["date", "symbol", "smx_slope_5", "smx_turning_up",
                          "smx_turning_dn", "smx_flat", "close_vs_smx"]),
        on=["date", "symbol"], how="left"
    )

    # 排除 SMX 数据缺失的股票
    picks_with_smx = picks_with_smx.filter(pl.col("smx_slope_5").is_not_null())

    results = []
    for label, lo, hi in SMX_BUCKETS:
        bucket_picks = picks_with_smx.filter(
            (pl.col("smx_slope_5") >= lo) & (pl.col("smx_slope_5") < hi)
        ).select(["date", "symbol", "score"])

        if bucket_picks.is_empty() or bucket_picks.height < 10:
            results.append({
                "bucket": label,
                "n_total": 0,
                "n_days": 0,
                "avg_last": None,
                "avg_min": None,
                "avg_max": None,
                "up_rate": None,
                "dn_rate": None,
                "big_dn_rate": None,
                "avg_daily_n": 0,
            })
            continue

        metrics = evaluate_picks(bucket_picks)
        if metrics is None:
            results.append({
                "bucket": label, "n_total": 0, "n_days": 0,
                "avg_last": None, "avg_min": None, "avg_max": None,
                "up_rate": None, "dn_rate": None, "big_dn_rate": None,
                "avg_daily_n": 0,
            })
        else:
            results.append({"bucket": label, **metrics})

    return results


def analyze_smx_states(species_name, top20_df, smx_state):
    """分析物种在不同 SMX 状态 (turning_up/flat/turning_dn/break) 下的表现

    Returns:
        list of dict, 每个状态的统计结果
    """
    picks = top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol", "score"])

    picks_with_smx = picks.join(
        smx_state.select(["date", "symbol", "smx_slope_5", "smx_turning_up",
                          "smx_turning_dn", "smx_flat", "close_vs_smx"]),
        on=["date", "symbol"], how="left"
    )

    results = []
    # 原始基准
    base_metrics = evaluate_picks(picks)
    results.append({
        "state": "原始 (全部)",
        **(base_metrics or {"n_total": 0, "n_days": 0, "avg_last": None,
                            "avg_min": None, "avg_max": None,
                            "up_rate": None, "dn_rate": None, "big_dn_rate": None,
                            "avg_daily_n": 0})
    })

    # 各 SMX 状态
    state_filters = [
        ("smx_turning_up", "拐头向上", pl.col("smx_turning_up") == True),
        ("smx_flat",       "平稳",     pl.col("smx_flat") == True),
        ("smx_turning_dn", "拐头向下", pl.col("smx_turning_dn") == True),
        ("close_vs_smx>0", "突破SMX",  pl.col("close_vs_smx") > 0),
        ("close_vs_smx<-2", "远离SMX下方", pl.col("close_vs_smx") < -2),
        # 组合状态
        ("flat_or_turn_up", "平稳或拐头向上",
            (pl.col("smx_flat") == True) | (pl.col("smx_turning_up") == True)),
        ("flat_and_break", "平稳且突破",
            (pl.col("smx_flat") == True) & (pl.col("close_vs_smx") > 0)),
        ("turn_up_and_break", "拐头向上且突破",
            (pl.col("smx_turning_up") == True) & (pl.col("close_vs_smx") > 0)),
    ]

    for key, label, filter_expr in state_filters:
        sub = picks_with_smx.filter(filter_expr).select(["date", "symbol", "score"])
        if sub.is_empty() or sub.height < 10:
            results.append({
                "state": label, "n_total": 0, "n_days": 0,
                "avg_last": None, "avg_min": None, "avg_max": None,
                "up_rate": None, "dn_rate": None, "big_dn_rate": None,
                "avg_daily_n": 0,
            })
            continue
        metrics = evaluate_picks(sub)
        results.append({
            "state": label,
            **(metrics or {"n_total": 0, "n_days": 0, "avg_last": None,
                           "avg_min": None, "avg_max": None,
                           "up_rate": None, "dn_rate": None, "big_dn_rate": None,
                           "avg_daily_n": 0})
        })

    return results


def print_bucket_analysis(species_name, bucket_results):
    """打印 SMX 角度分桶分析结果"""
    print(f"\n  [{species_name}] SMX 角度 (smx_slope_5) 分桶分析:")
    print(f"  {'桶':<24} {'n':>6} {'avg_last':>10} {'avg_min':>10} {'avg_max':>10} {'up_rate':>8} {'big_dn':>8} {'avg_n':>6}")
    print(f"  {'-'*24} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*6}")
    for r in bucket_results:
        if r["n_total"] == 0:
            print(f"  {r['bucket']:<24} {0:>6} {'--':>10} {'--':>10} {'--':>10} {'--':>8} {'--':>8} {0:>6.1f}")
        else:
            print(f"  {r['bucket']:<24} {r['n_total']:>6} {fmt_ret(r['avg_last']):>10} "
                  f"{fmt_ret(r['avg_min']):>10} {fmt_ret(r['avg_max']):>10} "
                  f"{fmt_pct(r['up_rate']):>8} {fmt_pct(r['big_dn_rate']):>8} {r['avg_daily_n']:>6.1f}")


def print_state_analysis(species_name, state_results):
    """打印 SMX 状态分析结果"""
    print(f"\n  [{species_name}] SMX 状态分组分析:")
    print(f"  {'状态':<24} {'n':>6} {'avg_last':>10} {'avg_min':>10} {'avg_max':>10} {'up_rate':>8} {'big_dn':>8} {'avg_n':>6}")
    print(f"  {'-'*24} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*6}")
    for r in state_results:
        if r["n_total"] == 0:
            print(f"  {r['state']:<24} {0:>6} {'--':>10} {'--':>10} {'--':>10} {'--':>8} {'--':>8} {0:>6.1f}")
        else:
            print(f"  {r['state']:<24} {r['n_total']:>6} {fmt_ret(r['avg_last']):>10} "
                  f"{fmt_ret(r['avg_min']):>10} {fmt_ret(r['avg_max']):>10} "
                  f"{fmt_pct(r['up_rate']):>8} {fmt_pct(r['big_dn_rate']):>8} {r['avg_daily_n']:>6.1f}")


def compute_smx_slope_correlation(species_name, top20_df, smx_state):
    """计算 SMX slope_5 与未来收益的相关性, 判断是正向还是负向增强"""
    picks = top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol", "score"])
    picks_with_smx = picks.join(
        smx_state.select(["date", "symbol", "smx_slope_5"]),
        on=["date", "symbol"], how="left"
    ).filter(pl.col("smx_slope_5").is_not_null())

    if picks_with_smx.is_empty():
        return None

    future_ret = get_future_returns_batch(picks_with_smx.select(["date", "symbol"]))
    if future_ret.is_empty():
        return None

    merged = picks_with_smx.join(future_ret, on=["date", "symbol"], how="inner")
    if merged.is_empty() or merged.height < 50:
        return None

    # 计算 Pearson 相关性
    slope = merged["smx_slope_5"].to_numpy()
    last_ret = merged["last_ret"].to_numpy()
    min_ret = merged["min_ret"].to_numpy()

    # 去除 NaN
    valid = ~(np.isnan(slope) | np.isnan(last_ret) | np.isnan(min_ret))
    if valid.sum() < 50:
        return None

    corr_last = float(np.corrcoef(slope[valid], last_ret[valid])[0, 1])
    corr_min = float(np.corrcoef(slope[valid], min_ret[valid])[0, 1])

    return {
        "n": int(valid.sum()),
        "corr_slope_last": corr_last,
        "corr_slope_min": corr_min,
    }


def find_best_smx_state(species_name, state_results):
    """找出物种最佳的 SMX 状态 (avg_last 最高)"""
    valid_results = [r for r in state_results[1:] if r["n_total"] >= 30 and r["avg_last"] is not None]
    if not valid_results:
        return None, None
    best = max(valid_results, key=lambda r: r["avg_last"])
    worst = min(valid_results, key=lambda r: r["avg_last"])
    return best, worst


def main():
    print("=" * 140)
    print(" SMX 增强效应深度分析 — 各物种与 SMX 状态的组合效应")
    print("=" * 140)

    # === 1. 加载 SMX 状态 ===
    if not SMX_STATE_PATH.exists():
        print(f"  ✗ 未找到 SMX 状态文件: {SMX_STATE_PATH}")
        return

    smx_state = pl.read_parquet(str(SMX_STATE_PATH))
    if smx_state['date'].dtype == pl.String:
        smx_state = smx_state.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    print(f"\n  SMX 状态: {len(smx_state):,} 行, {smx_state['symbol'].n_unique()} 股票, {smx_state['date'].n_unique()} 天")
    print(f"  日期范围: {smx_state['date'].min()} ~ {smx_state['date'].max()}")

    # === 2. 各物种 SMX 角度分布概览 ===
    print(f"\n\n{'='*140}")
    print(f" Part 1: 各物种 top20 在 SMX 角度桶的分布概览")
    print(f"{'='*140}")

    species_distribution = {}
    for sp_name, sp_file in SPECIES_FILES.items():
        sp_path = EXP_DIR / sp_file
        if not sp_path.exists():
            continue
        top20_df = pl.read_parquet(str(sp_path))
        if top20_df['date'].dtype == pl.String:
            top20_df = top20_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
        if "rank" not in top20_df.columns:
            continue

        picks = top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol"])
        picks_with_smx = picks.join(
            smx_state.select(["date", "symbol", "smx_slope_5"]),
            on=["date", "symbol"], how="left"
        ).filter(pl.col("smx_slope_5").is_not_null())

        total = picks_with_smx.height
        if total == 0:
            continue

        dist = {}
        for label, lo, hi in SMX_BUCKETS:
            n = picks_with_smx.filter(
                (pl.col("smx_slope_5") >= lo) & (pl.col("smx_slope_5") < hi)
            ).height
            dist[label] = (n, n / total)

        species_distribution[sp_name] = (total, dist)

    print(f"\n  {'物种':<12} {'总数':>6} ", end="")
    for label, _, _ in SMX_BUCKETS:
        short = label.split(" ")[0]
        print(f"{short:>10}", end=" ")
    print()
    print(f"  {'-'*12} {'-'*6} " + " ".join([f"{'-'*10}"] * len(SMX_BUCKETS)))

    for sp_name, (total, dist) in species_distribution.items():
        print(f"  {sp_name:<12} {total:>6} ", end="")
        for label, _, _ in SMX_BUCKETS:
            n, pct = dist[label]
            print(f"{n:>4}({pct*100:>4.1f}%)", end=" ")
        print()

    # === 3. 各物种 SMX 角度分桶 + 状态分析 ===
    print(f"\n\n{'='*140}")
    print(f" Part 2: 各物种 SMX 角度分桶表现 + 状态分组对比")
    print(f"{'='*140}")

    all_bucket_results = {}
    all_state_results = {}
    all_corr_results = {}

    for sp_name, sp_file in SPECIES_FILES.items():
        sp_path = EXP_DIR / sp_file
        if not sp_path.exists():
            print(f"\n  ⚠ {sp_name}: 文件不存在, 跳过")
            continue

        top20_df = pl.read_parquet(str(sp_path))
        if top20_df['date'].dtype == pl.String:
            top20_df = top20_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
        if "rank" not in top20_df.columns:
            continue

        # 限制在 SMX 状态覆盖的日期范围内
        min_d = smx_state['date'].min()
        max_d = smx_state['date'].max()
        top20_df = top20_df.filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d))

        print(f"\n\n{'─'*140}")
        print(f"  物种: {sp_name}  ({SPECIES_TRAITS.get(sp_name, '')})  数据: {top20_df.filter(pl.col('rank')<=TOP_N).height} 行")
        print(f"{'─'*140}")

        # SMX 角度分桶分析
        bucket_results = analyze_smx_buckets(sp_name, top20_df, smx_state)
        all_bucket_results[sp_name] = bucket_results
        print_bucket_analysis(sp_name, bucket_results)

        # SMX 状态分组分析
        state_results = analyze_smx_states(sp_name, top20_df, smx_state)
        all_state_results[sp_name] = state_results
        print_state_analysis(sp_name, state_results)

        # 相关性分析
        corr = compute_smx_slope_correlation(sp_name, top20_df, smx_state)
        if corr:
            all_corr_results[sp_name] = corr
            print(f"\n  [{sp_name}] SMX slope_5 与收益相关性:")
            print(f"    corr(slope, last_ret) = {corr['corr_slope_last']:+.4f}  "
                  f"({'正向增强: SMX角度越大收益越高' if corr['corr_slope_last'] > 0.02 else '负向增强: SMX角度越大收益越低' if corr['corr_slope_last'] < -0.02 else '无明显相关性'})")
            print(f"    corr(slope, min_ret)  = {corr['corr_slope_min']:+.4f}  (回撤相关性)")
            print(f"    n = {corr['n']}")

        # 最佳/最差状态
        best, worst = find_best_smx_state(sp_name, state_results)
        if best and worst:
            base = state_results[0]
            delta_best = (best["avg_last"] - base["avg_last"]) if base["avg_last"] is not None else 0
            delta_worst = (worst["avg_last"] - base["avg_last"]) if base["avg_last"] is not None else 0
            print(f"\n  [{sp_name}] 最佳状态: {best['state']} (avg_last={fmt_ret(best['avg_last'])}, Δ={fmt_ret(delta_best)})")
            print(f"  [{sp_name}] 最差状态: {worst['state']} (avg_last={fmt_ret(worst['avg_last'])}, Δ={fmt_ret(delta_worst)})")

    # === 4. 综合汇总 ===
    print(f"\n\n{'='*140}")
    print(f" Part 3: 各物种 SMX 增强效应综合汇总")
    print(f"{'='*140}")

    print(f"\n  {'物种':<12} {'原始avg_last':>14} {'最佳状态':<20} {'最佳avg_last':>14} {'Δ提升':>10} {'相关性':>10} {'结论':<30}")
    print(f"  {'-'*12} {'-'*14} {'-'*20} {'-'*14} {'-'*10} {'-'*10} {'-'*30}")

    for sp_name in SPECIES_FILES.keys():
        if sp_name not in all_state_results:
            continue
        state_results = all_state_results[sp_name]
        bucket_results = all_bucket_results.get(sp_name, [])
        corr = all_corr_results.get(sp_name)

        base = state_results[0]
        best, _ = find_best_smx_state(sp_name, state_results)

        base_avg = base["avg_last"] if base["avg_last"] is not None else 0
        best_avg = best["avg_last"] if best and best["avg_last"] is not None else 0
        delta = best_avg - base_avg if best else 0
        corr_str = f"{corr['corr_slope_last']:+.4f}" if corr else "N/A"

        # 判断结论
        if corr:
            if corr['corr_slope_last'] > 0.05 and delta > 0.005:
                conclusion = "✓ SMX角度正向增强 (角度越大越好)"
            elif corr['corr_slope_last'] < -0.05 and delta > 0.005:
                conclusion = "✓ SMX角度负向增强 (角度越小越好)"
            elif delta > 0.01:
                conclusion = "✓ SMX状态有增强效果"
            elif delta > 0.003:
                conclusion = "~ SMX状态有微弱增强"
            else:
                conclusion = "✗ SMX无明显增强"
        else:
            conclusion = "数据不足"

        best_state_name = best["state"] if best else "N/A"

        print(f"  {sp_name:<12} {fmt_ret(base_avg):>14} {best_state_name:<20} "
              f"{fmt_ret(best_avg):>14} {fmt_ret(delta):>10} {corr_str:>10} {conclusion:<30}")

    # === 5. 关键发现 ===
    print(f"\n\n{'='*140}")
    print(f" Part 4: 关键发现与策略建议")
    print(f"{'='*140}")

    print("\n  研究假设验证:")
    print(f"  - v2/vanguard (强势突破): 预期 SMX 角度越大越准")
    if "v2" in all_corr_results:
        c = all_corr_results["v2"]["corr_slope_last"]
        result = "✓ 验证: SMX角度与收益正相关" if c > 0.02 else "✗ 反驳: 无正向相关性或负相关"
        print(f"    v2: corr={c:+.4f}  → {result}")
    if "vanguard" in all_corr_results:
        c = all_corr_results["vanguard"]["corr_slope_last"]
        result = "✓ 验证: SMX角度与收益正相关" if c > 0.02 else "✗ 反驳: 无正向相关性或负相关"
        print(f"    vanguard: corr={c:+.4f}  → {result}")

    print(f"\n  - v8 (突破前夜): 预期 平稳/拐头向上区间最佳")
    if "v8" in all_state_results:
        v8_states = all_state_results["v8"]
        flat_state = next((r for r in v8_states if r["state"] == "平稳"), None)
        turn_up_state = next((r for r in v8_states if r["state"] == "拐头向上"), None)
        if flat_state and flat_state["n_total"] > 0 and turn_up_state and turn_up_state["n_total"] > 0:
            print(f"    v8 平稳: avg_last={fmt_ret(flat_state['avg_last'])} (n={flat_state['n_total']})")
            print(f"    v8 拐头向上: avg_last={fmt_ret(turn_up_state['avg_last'])} (n={turn_up_state['n_total']})")

    print(f"\n  - reversal (逆势): SMX 是核心因子, 关系最直接")
    if "reversal" in all_corr_results:
        c = all_corr_results["reversal"]["corr_slope_last"]
        print(f"    reversal: corr={c:+.4f}")

    print(f"\n  各物种 SMX 增强建议:")
    for sp_name in SPECIES_FILES.keys():
        if sp_name not in all_state_results:
            continue
        state_results = all_state_results[sp_name]
        best, worst = find_best_smx_state(sp_name, state_results)
        base = state_results[0]
        if not best or not worst or base["avg_last"] is None:
            continue

        delta_best = best["avg_last"] - base["avg_last"]
        delta_worst = worst["avg_last"] - base["avg_last"]
        spread = best["avg_last"] - worst["avg_last"]

        if spread > 0.02 and delta_best > 0.005:
            advice = f"建议: 仅保留 '{best['state']}' 状态, 预期 avg_last {fmt_ret(base['avg_last'])} → {fmt_ret(best['avg_last'])}"
        elif spread > 0.01:
            advice = f"可优化: 偏好 '{best['state']}' 状态, 避免 '{worst['state']}'"
        else:
            advice = "SMX 状态对本物种无明显影响, 不建议过滤"

        print(f"  [{sp_name:<10}] spread={fmt_ret(spread)}  {advice}")


if __name__ == "__main__":
    main()
