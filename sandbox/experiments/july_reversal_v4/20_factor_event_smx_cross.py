"""因子事件 × SMX 状态 交叉增强分析
=====================================
对各物种 top20 picks, 分析:
  1. SMX 角度 (slope_5) 与因子状态的交叉效应
  2. 各因子在不同 SMX 状态下的表现差异
  3. 寻找最优 因子状态 + SMX状态 组合

研究问题:
  - SMX角度越大, v2/vanguard(强势突破)是否更准确?
  - 各物种的因子事件组成在不同 SMX 状态下是否有增强效应?
  - 哪些 因子+SMX 组合能产生最优收益?

输出:
  Part 1: 各物种关键因子在 SMX 角度桶下的表现
  Part 2: 因子状态(高/中/低) × SMX状态 交叉收益矩阵
  Part 3: 最优因子+SMX组合排行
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

SPECIES_TRAITS = {
    "v2":       "强势突破 (多均线趋势检测)",
    "v4":       "事件硬过滤+Hunter排名",
    "v8":       "突破前夜特征",
    "vanguard": "先锋物种 (强势突破类)",
    "cross_mp": "跨周期 (日线+60min EOD)",
    "vtype":    "V型反转 (4因子extreme_low)",
    "reversal": "逆势物种 (SMX为核心因子)",
}

# 各物种的关键因子 (用于交叉分析)
SPECIES_KEY_FACTORS = {
    "v2":       ["dif", "dea", "macd", "adx", "pdi", "rsi3", "k"],
    "v4":       ["ub", "bb", "dif", "macd", "rsi1", "k", "j", "cci", "adx"],
    "v8":       ["dea", "dif", "k", "d", "sd", "zd", "qd", "j", "adtm", "vol"],
    "vanguard": ["dif", "dea", "macd", "adx", "pdi", "rsi3", "k"],
    "cross_mp": ["dif", "dea", "macd", "adx", "rsi3", "k", "cci"],
    "vtype":    ["rsi1", "rsi3", "cci", "j", "k", "d"],
    "reversal": ["rsi1", "rsi3", "mdi", "jzd", "cci", "adtm"],
}

# SMX 角度分桶 (简化为4类)
SMX_CATEGORIES = [
    ("向下 (<-0.3)",    -999.0, -0.3),
    ("平稳 (-0.3,0.3)",  -0.3,   0.3),
    ("中向上 (0.3,1.0)",  0.3,   1.0),
    ("强向上 (>=1.0)",    1.0, 999.0),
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
    """批量计算上榜股票的未来收益"""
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


def load_cs_data_for_picks(picks_df, key_factors):
    """加载 picks 对应日期的 CS 数据 (含关键因子)

    Returns: DataFrame with date, symbol, + key_factors
    """
    if picks_df.is_empty():
        return pl.DataFrame()

    all_dates = sorted(picks_df["date"].unique().to_list())
    start = all_dates[0]
    end = all_dates[-1]

    cs_files = _list_parquet_files(start, end, CS_DAILY_DIR)
    if not cs_files:
        return pl.DataFrame()

    cols = ["symbol", "date"] + [f for f in key_factors if f not in ("symbol", "date")]
    cs = pl.read_parquet(cs_files, columns=cols)
    if cs['date'].dtype == pl.String:
        cs = cs.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))

    # 过滤到 picks 对应的日期
    pick_dates = set(all_dates)
    cs = cs.filter(pl.col("date").is_in(list(pick_dates)))

    return cs


def categorize_smx(slope):
    """将 SMX slope 分类为 4 档"""
    for label, lo, hi in SMX_CATEGORIES:
        if lo <= slope < hi:
            return label
    return "未知"


def analyze_factor_smx_cross(species_name, top20_df, smx_state, cs_data, key_factors):
    """分析物种的 因子状态 × SMX状态 交叉效应

    Returns:
        cross_results: dict[factor][smx_cat] = {n, avg_last, avg_min, up_rate, big_dn}
    """
    picks = top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol"])

    # join SMX 状态
    picks_with_smx = picks.join(
        smx_state.select(["date", "symbol", "smx_slope_5"]),
        on=["date", "symbol"], how="left"
    ).filter(pl.col("smx_slope_5").is_not_null())

    # 添加 SMX 分类
    picks_with_smx = picks_with_smx.with_columns(
        pl.when(pl.col("smx_slope_5") < -0.3).then(pl.lit("向下 (<-0.3)"))
        .when(pl.col("smx_slope_5") < 0.3).then(pl.lit("平稳 (-0.3,0.3)"))
        .when(pl.col("smx_slope_5") < 1.0).then(pl.lit("中向上 (0.3,1.0)"))
        .otherwise(pl.lit("强向上 (>=1.0)")).alias("smx_cat")
    )

    # join CS 因子数据
    picks_with_factors = picks_with_smx.join(
        cs_data, on=["date", "symbol"], how="left"
    )

    # 计算未来收益
    future_ret = get_future_returns_batch(picks_with_factors.select(["date", "symbol"]))
    if future_ret.is_empty():
        return {}, pl.DataFrame()

    # 合并收益
    merged = picks_with_factors.join(future_ret, on=["date", "symbol"], how="inner")

    if merged.is_empty():
        return {}, pl.DataFrame()

    # 对每个因子, 计算每日截面排名, 分为 高/中/低 三档
    cross_results = {}

    for factor in key_factors:
        if factor not in merged.columns:
            continue

        # 计算每日截面排名 (0-1)
        factorRanked = merged.with_columns(
            (pl.col(factor).rank(method="average").over("date") / pl.len().over("date")).alias(f"{factor}_rank")
        )

        # 分为 高(top 33%) / 中(33-67%) / 低(bottom 33%)
        factorRanked = factorRanked.with_columns(
            pl.when(pl.col(f"{factor}_rank") >= 0.67).then(pl.lit("高"))
            .when(pl.col(f"{factor}_rank") >= 0.33).then(pl.lit("中"))
            .otherwise(pl.lit("低")).alias(f"{factor}_grp")
        )

        # 交叉: 因子档位 × SMX分类
        for smx_label, _, _ in SMX_CATEGORIES:
            for grp in ["高", "中", "低"]:
                sub = factorRanked.filter(
                    (pl.col("smx_cat") == smx_label)
                    & (pl.col(f"{factor}_grp") == grp)
                )
                n = sub.height
                if n < 20:
                    continue

                avg_last = float(sub["last_ret"].mean())
                avg_min = float(sub["min_ret"].mean())
                up_rate = float(sub.filter(pl.col("last_ret") > 0.05).height) / n
                big_dn = float(sub.filter(pl.col("min_ret") < -0.15).height) / n

                key = (factor, smx_label, grp)
                cross_results[key] = {
                    "n": n,
                    "avg_last": avg_last,
                    "avg_min": avg_min,
                    "up_rate": up_rate,
                    "big_dn": big_dn,
                }

    return cross_results, merged


def analyze_smx_angle_accuracy(species_name, top20_df, smx_state):
    """分析 SMX 角度对物种准确性的影响 (回答用户假设)

    按 SMX 角度分桶, 计算各桶的胜率 (up_rate) 和平均收益
    """
    picks = top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol"])
    picks_with_smx = picks.join(
        smx_state.select(["date", "symbol", "smx_slope_5"]),
        on=["date", "symbol"], how="left"
    ).filter(pl.col("smx_slope_5").is_not_null())

    future_ret = get_future_returns_batch(picks_with_smx.select(["date", "symbol"]))
    if future_ret.is_empty():
        return []

    merged = picks_with_smx.join(future_ret, on=["date", "symbol"], how="inner")
    if merged.is_empty():
        return []

    results = []
    for label, lo, hi in SMX_CATEGORIES:
        sub = merged.filter((pl.col("smx_slope_5") >= lo) & (pl.col("smx_slope_5") < hi))
        n = sub.height
        if n < 10:
            results.append({"smx_cat": label, "n": 0, "avg_last": None, "up_rate": None, "big_dn": None})
            continue

        avg_last = float(sub["last_ret"].mean())
        up_rate = float(sub.filter(pl.col("last_ret") > 0.05).height) / n
        big_dn = float(sub.filter(pl.col("min_ret") < -0.15).height) / n

        results.append({
            "smx_cat": label, "n": n,
            "avg_last": avg_last, "up_rate": up_rate, "big_dn": big_dn,
        })

    return results


def fmt_ret(x):
    return f"{x*100:+.2f}%" if x is not None else "  --  "

def fmt_pct(x):
    return f"{x*100:.1f}%" if x is not None else " -- "


def main():
    print("=" * 140)
    print(" 因子事件 × SMX 状态 交叉增强分析")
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

    # === Part 1: SMX 角度对各物种准确性的影响 (回答用户假设) ===
    print(f"\n\n{'='*140}")
    print(f" Part 1: SMX 角度对各物种准确性的影响 (回答: SMX角度越大, 强势突破物种是否更准确?)")
    print(f"{'='*140}")

    print(f"\n  {'物种':<12} {'SMX角度桶':<20} {'n':>6} {'avg_last':>10} {'up_rate':>10} {'big_dn':>10} {'结论':<30}")
    print(f"  {'-'*12} {'-'*20} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*30}")

    smx_accuracy_results = {}
    for sp_name, sp_file in SPECIES_FILES.items():
        sp_path = EXP_DIR / sp_file
        if not sp_path.exists():
            continue
        top20_df = pl.read_parquet(str(sp_path))
        if top20_df['date'].dtype == pl.String:
            top20_df = top20_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
        if "rank" not in top20_df.columns:
            continue

        # 限制在 SMX 覆盖的日期范围
        min_d = smx_state['date'].min()
        max_d = smx_state['date'].max()
        top20_df = top20_df.filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d))

        results = analyze_smx_angle_accuracy(sp_name, top20_df, smx_state)
        smx_accuracy_results[sp_name] = results

        # 找最佳和最差桶
        valid = [r for r in results if r["n"] >= 20 and r["avg_last"] is not None]
        if valid:
            best = max(valid, key=lambda r: r["avg_last"])
            worst = min(valid, key=lambda r: r["avg_last"])
            conclusion = f"最佳:{best['smx_cat'][:6]}({fmt_ret(best['avg_last'])}) 最差:{worst['smx_cat'][:6]}({fmt_ret(worst['avg_last'])})"
        else:
            conclusion = "数据不足"

        for r in results:
            if r["n"] >= 10:
                print(f"  {sp_name:<12} {r['smx_cat']:<20} {r['n']:>6} {fmt_ret(r['avg_last']):>10} "
                      f"{fmt_pct(r['up_rate']):>10} {fmt_pct(r['big_dn']):>10}")
            else:
                print(f"  {sp_name:<12} {r['smx_cat']:<20} {0:>6} {'--':>10} {'--':>10} {'--':>10}")

        print(f"  {'':12} {'':20} {'':6} {'':10} {'':10} {'':10} {conclusion:<30}")

    # === Part 2: 因子状态 × SMX状态 交叉分析 ===
    print(f"\n\n{'='*140}")
    print(f" Part 2: 各物种关键因子状态 × SMX状态 交叉收益矩阵")
    print(f"{'='*140}")

    all_cross_results = {}
    all_merged_data = {}

    for sp_name, sp_file in SPECIES_FILES.items():
        sp_path = EXP_DIR / sp_file
        if not sp_path.exists():
            continue
        top20_df = pl.read_parquet(str(sp_path))
        if top20_df['date'].dtype == pl.String:
            top20_df = top20_df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
        if "rank" not in top20_df.columns:
            continue

        min_d = smx_state['date'].min()
        max_d = smx_state['date'].max()
        top20_df = top20_df.filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d))

        key_factors = SPECIES_KEY_FACTORS.get(sp_name, [])
        if not key_factors:
            continue

        # 加载 CS 数据
        cs_data = load_cs_data_for_picks(
            top20_df.filter(pl.col("rank") <= TOP_N).select(["date", "symbol"]),
            key_factors
        )
        if cs_data.is_empty():
            print(f"\n  ⚠ {sp_name}: CS 数据加载失败, 跳过")
            continue

        print(f"\n\n{'─'*140}")
        print(f"  物种: {sp_name}  ({SPECIES_TRAITS.get(sp_name, '')})")
        print(f"  关键因子: {', '.join(key_factors)}")
        print(f"{'─'*140}")

        cross_results, merged = analyze_factor_smx_cross(sp_name, top20_df, smx_state, cs_data, key_factors)
        all_cross_results[sp_name] = cross_results
        all_merged_data[sp_name] = merged

        if not cross_results:
            print(f"  数据不足, 跳过")
            continue

        # 打印交叉矩阵 (每个因子一张表)
        for factor in key_factors:
            factor_results = {k: v for k, v in cross_results.items() if k[0] == factor}
            if not factor_results:
                continue

            print(f"\n  [{sp_name}] 因子: {factor}  ×  SMX状态")
            print(f"  {'SMX角度':<20} {'因子高(top33%)':>20} {'因子中(33-67%)':>20} {'因子低(bot33%)':>20}")
            print(f"  {'-'*20} {'-'*20} {'-'*20} {'-'*20}")

            for smx_label, _, _ in SMX_CATEGORIES:
                row = f"  {smx_label:<20} "
                for grp in ["高", "中", "低"]:
                    key = (factor, smx_label, grp)
                    if key in factor_results:
                        r = factor_results[key]
                        cell = f"n={r['n']:>4} {fmt_ret(r['avg_last'])}"
                    else:
                        cell = f"{'--':>20}"
                    row += f"{cell:>20} "
                print(row)

            # 找最佳组合
            valid_combos = [(k, v) for k, v in factor_results.items() if v["n"] >= 20]
            if valid_combos:
                best_combo = max(valid_combos, key=lambda x: x[1]["avg_last"])
                bk, bv = best_combo
                print(f"  → 最佳: {bk[1]} + {bk[2]}档  avg_last={fmt_ret(bv['avg_last'])}, up={fmt_pct(bv['up_rate'])}, big_dn={fmt_pct(bv['big_dn'])}, n={bv['n']}")

    # === Part 3: 最优因子+SMX组合排行 ===
    print(f"\n\n{'='*140}")
    print(f" Part 3: 最优 因子+SMX组合 排行 (各物种 top 3)")
    print(f"{'='*140}")

    print(f"\n  {'物种':<12} {'因子':<8} {'SMX角度':<20} {'因子档':<8} {'n':>6} {'avg_last':>10} {'up_rate':>10} {'big_dn':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*20} {'-'*8} {'-'*6} {'-'*10} {'-'*10} {'-'*10}")

    for sp_name in SPECIES_FILES.keys():
        cross_results = all_cross_results.get(sp_name, {})
        if not cross_results:
            continue

        # 排序, 取 top 3
        valid = [(k, v) for k, v in cross_results.items() if v["n"] >= 30]
        valid.sort(key=lambda x: x[1]["avg_last"], reverse=True)

        for i, (k, v) in enumerate(valid[:3]):
            factor, smx_label, grp = k
            print(f"  {sp_name:<12} {factor:<8} {smx_label:<20} {grp:<8} {v['n']:>6} "
                  f"{fmt_ret(v['avg_last']):>10} {fmt_pct(v['up_rate']):>10} {fmt_pct(v['big_dn']):>10}")

    # === Part 4: 综合结论 ===
    print(f"\n\n{'='*140}")
    print(f" Part 4: 综合结论")
    print(f"{'='*140}")

    # 回答用户假设: SMX角度越大, v2/vanguard是否更准确?
    print(f"\n  假设检验: SMX角度越大, 强势突破物种(v2/vanguard)是否更准确?")
    print(f"  {'':4}{'物种':<12} {'强向上avg_last':>16} {'中向上avg_last':>16} {'平稳avg_last':>16} {'向下avg_last':>16} {'结论':<30}")
    print(f"  {'-'*4}{'-'*12} {'-'*16} {'-'*16} {'-'*16} {'-'*16} {'-'*30}")

    for sp_name in ["v2", "vanguard", "v8", "cross_mp"]:
        results = smx_accuracy_results.get(sp_name, [])
        if not results:
            continue

        by_cat = {r["smx_cat"]: r for r in results if r["n"] >= 10}
        strong_up = by_cat.get("强向上 (>=1.0)", {}).get("avg_last")
        mid_up = by_cat.get("中向上 (0.3,1.0)", {}).get("avg_last")
        flat = by_cat.get("平稳 (-0.3,0.3)", {}).get("avg_last")
        down = by_cat.get("向下 (<-0.3)", {}).get("avg_last")

        # 判断结论
        if strong_up is not None and flat is not None:
            if strong_up > flat + 0.005:
                conclusion = "✓ 是, 强向上更准确"
            elif flat > strong_up + 0.005:
                conclusion = "✗ 否, 平稳更优"
            else:
                conclusion = "~ 无明显差异"
        else:
            conclusion = "数据不足"

        print(f"  {'':4}{sp_name:<12} {fmt_ret(strong_up):>16} {fmt_ret(mid_up):>16} "
              f"{fmt_ret(flat):>16} {fmt_ret(down):>16} {conclusion:<30}")

    # 各物种最佳因子+SMX组合
    print(f"\n  各物种最佳 因子+SMX 组合:")
    print(f"  {'物种':<12} {'最佳组合':<40} {'avg_last':>10} {'up_rate':>10} {'big_dn':>10} {'n':>6}")
    print(f"  {'-'*12} {'-'*40} {'-'*10} {'-'*10} {'-'*10} {'-'*6}")

    for sp_name in SPECIES_FILES.keys():
        cross_results = all_cross_results.get(sp_name, {})
        if not cross_results:
            continue

        valid = [(k, v) for k, v in cross_results.items() if v["n"] >= 30]
        if not valid:
            continue

        best = max(valid, key=lambda x: x[1]["avg_last"])
        bk, bv = best
        combo_str = f"{bk[0]} {bk[2]}档 + {bk[1]}"
        print(f"  {sp_name:<12} {combo_str:<40} {fmt_ret(bv['avg_last']):>10} "
              f"{fmt_pct(bv['up_rate']):>10} {fmt_pct(bv['big_dn']):>10} {bv['n']:>6}")


if __name__ == "__main__":
    main()
