"""44 vtype 当前表现分析 + 真实 V 型反转样本因子轨迹分析

用户反馈:
  vtype 只用 4 个日线因子的 extreme_low 作为翻转信号, 逻辑过于简单
  只适合大盘连续下跌后的 V 字反弹, 其他大部分时候表现不佳
  正确做法: 用日线和 60 分钟的因子轨迹来发现反转前后的状态事件

本脚本:
  1. 加载 vtype_top20.parquet (2022-2026)
  2. 按 regime (bull/sideways/bear/panic) 分析 vtype 表现
  3. 定义"真实 V 型反转"样本 (T-5 跌 + T+5 涨, 真正的 V 字)
  4. 对比 vtype picks vs 真实 V 型反转样本
  5. 分析真实 V 型反转在 T-5/T-3/T-1/T/T+1/T+3 各时间点的因子状态

输出:
  sandbox/experiments/july_reversal_v4/44_vtype_diagnosis_and_trajectory.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
VTYPE_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "vtype_top20.parquet"
SMART_GATED_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "smart_gated_top20.parquet"

# 33 个 CS 因子
ALL_FACTORS = [
    "pdi", "mdi", "adx",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3",
    "k", "d", "j",
    "cci", "adtm",
    "vol", "mavol5", "mavol35",
    "ub", "lb", "mb", "band_width", "bb",
    "dif", "dea", "macd",
]

REPORT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4" / "44_vtype_diagnosis_and_trajectory.txt"


def list_parquet_files(start, end, base_dir):
    files = []
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


def load_raw_with_cs(start_date, end_date, warmup_days=400):
    """加载日线 raw + CS 因子 (含 warmup)"""
    warmup_start = start_date - timedelta(days=warmup_days)
    raw_files = list_parquet_files(warmup_start, end_date, RAW_DAILY_DIR)
    cs_files = list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not raw_files or not cs_files:
        return pl.DataFrame()

    raw = pl.read_parquet(raw_files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))

    cs = pl.read_parquet(cs_files, columns=["symbol", "date"] + ALL_FACTORS)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in ALL_FACTORS})

    df = raw.join(cs, on=["symbol", "date"], how="inner")
    return df


def compute_returns_and_regime(df):
    """计算前向/后向收益 + regime"""
    df = df.sort(["symbol", "date"])

    # 前向收益 (T+5d)
    df = df.with_columns(
        ((pl.col("close").shift(-5).over("symbol") / pl.col("close")) - 1.0)
        .cast(pl.Float32).alias("fwd_ret_5d")
    )

    # 后向收益 (T-5d)
    df = df.with_columns(
        ((pl.col("close") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_5d")
    )

    # 市场整体走势 (跨股票中位数)
    mkt = (
        df.select(["date", "pre_ret_5d"])
        .group_by("date").agg([
            pl.col("pre_ret_5d").median().alias("market_ret_5d"),
        ])
        .sort("date")
    )
    mkt = mkt.with_columns([
        pl.col("market_ret_5d").rolling_mean(20).over("date").alias("market_ma20"),
        pl.col("market_ret_5d").rolling_mean(60).over("date").alias("market_ma60"),
    ])

    df = df.join(mkt, on="date", how="left")

    # regime 分类 (无前视)
    # panic: market_ret_5d < -3%
    # bear:  market_ma20 < market_ma60 AND market_ret_5d < -1%
    # bull:  market_ma20 > market_ma60 AND market_ret_5d > 0
    # sideways: otherwise
    df = df.with_columns(
        pl.when(pl.col("market_ret_5d") < -0.03).then(pl.lit("panic"))
        .when((pl.col("market_ma20") < pl.col("market_ma60")) & (pl.col("market_ret_5d") < -0.01)).then(pl.lit("bear"))
        .when((pl.col("market_ma20") > pl.col("market_ma60")) & (pl.col("market_ret_5d") > 0)).then(pl.lit("bull"))
        .otherwise(pl.lit("sideways")).alias("regime")
    )

    return df


def analyze_vtype_by_regime(vtype_df, raw_with_regime):
    """按 regime 分析 vtype 表现"""
    if vtype_df.is_empty():
        return pl.DataFrame()

    # 关联 regime 和 fwd_ret_5d
    vtype_with_ret = vtype_df.join(
        raw_with_regime.select(["date", "symbol", "fwd_ret_5d", "regime"]),
        on=["date", "symbol"], how="left"
    )
    vtype_with_ret = vtype_with_ret.filter(pl.col("fwd_ret_5d").is_not_null())

    # 整体统计
    overall = vtype_with_ret.select([
        pl.lit("ALL").alias("regime"),
        pl.len().alias("n"),
        pl.col("fwd_ret_5d").mean().alias("mean"),
        pl.col("fwd_ret_5d").median().alias("median"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate"),
        (pl.col("fwd_ret_5d") >= 0.08).mean().alias("big_up"),
        (pl.col("fwd_ret_5d") <= -0.05).mean().alias("big_dn"),
    ])

    # 按 regime 统计
    by_regime = (
        vtype_with_ret.group_by("regime")
        .agg([
            pl.len().alias("n"),
            pl.col("fwd_ret_5d").mean().alias("mean"),
            pl.col("fwd_ret_5d").median().alias("median"),
            (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate"),
            (pl.col("fwd_ret_5d") >= 0.08).mean().alias("big_up"),
            (pl.col("fwd_ret_5d") <= -0.05).mean().alias("big_dn"),
        ])
        .sort("regime")
    )

    return pl.concat([overall, by_regime], how="vertical_relaxed")


def find_true_vtype_samples(raw_with_regime):
    """定义"真实 V 型反转"样本

    定义 (无前视, 用 T-5 和 T+5 收益):
      - pre_ret_5d <= -0.05 (T-5 到 T 至少跌 5%, 真下跌)
      - fwd_ret_5d >= 0.08 (T 到 T+5 至少涨 8%, 真反弹)
      - 形成 V 字形态
    """
    df = raw_with_regime.filter(
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("fwd_ret_5d") >= 0.08) &
        pl.col("pre_ret_5d").is_not_null() &
        pl.col("fwd_ret_5d").is_not_null()
    )
    return df


def analyze_factor_trajectory(true_vtype, raw_with_regime):
    """分析真实 V 型反转样本在 T-5/T-3/T-1/T/T+1/T+3 的因子状态

    对比:
      - 真实 V 型样本 vs 全市场
      - 真实 V 型样本 vs 下跌继续下跌 (pre_ret<-5% AND fwd_ret<-5%)
    """
    # 下跌继续下跌 (非 V 型, 跌了继续跌)
    non_vtype = raw_with_regime.filter(
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("fwd_ret_5d") <= -0.05) &
        pl.col("pre_ret_5d").is_not_null() &
        pl.col("fwd_ret_5d").is_not_null()
    )

    offsets = [-5, -3, -1, 0, 1, 3]
    results = {}

    for offset in offsets:
        # 在 true_vtype 和 non_vtype 上, 取 T+offset 处的因子值
        # 通过 join 实现: 把 T+offset 的因子值关联到 T 日
        def shift_factors(df, off):
            cols = ["symbol", "date"] + [f"d_{f}" for f in ALL_FACTORS]
            shifted = df.select(cols).with_columns(
                pl.col("date").shift(-off).over("symbol").alias("_join_date")
            )
            shifted = shifted.drop("date").rename({"_join_date": "date"})
            shifted = shifted.filter(pl.col("date").is_not_null())
            rename_map = {f"d_{f}": f"d_{f}_T{'+' if off>=0 else ''}{off}".replace("+", "p").replace("-", "m") for f in ALL_FACTORS}
            # 简化命名
            tag = f"Tp{off}" if off >= 0 else f"Tm{abs(off)}"
            rename_map = {f"d_{f}": f"d_{f}_{tag}" for f in ALL_FACTORS}
            shifted = shifted.rename(rename_map)
            return shifted

        # 在 true_vtype 表上 join T+offset 因子
        vtype_base = true_vtype.select(["symbol", "date"]).sort(["symbol", "date"])
        nonv_base = non_vtype.select(["symbol", "date"]).sort(["symbol", "date"])
        raw_base = raw_with_regime.select(["symbol", "date"] + [f"d_{f}" for f in ALL_FACTORS]).sort(["symbol", "date"])

        vtype_shifted = shift_factors(raw_with_regime, offset)
        vtype_with_offset = vtype_base.join(vtype_shifted, on=["symbol", "date"], how="left")

        nonv_shifted = vtype_shifted  # 同样的 shifted
        nonv_with_offset = nonv_base.join(nonv_shifted, on=["symbol", "date"], how="left")

        all_shifted = vtype_shifted
        all_with_offset = raw_with_regime.select(["symbol", "date"]).join(all_shifted, on=["symbol", "date"], how="left")

        # 计算每个因子在三组的均值
        factor_stats = []
        for f in ALL_FACTORS:
            col = f"d_{f}_{f'Tp{offset}' if offset >= 0 else f'Tm{abs(offset)}'}"
            v_mean = vtype_with_offset.select(pl.col(col).mean()).item()
            n_mean = nonv_with_offset.select(pl.col(col).mean()).item()
            a_mean = all_with_offset.select(pl.col(col).mean()).item()
            v_std = vtype_with_offset.select(pl.col(col).std()).item()
            n_std = nonv_with_offset.select(pl.col(col).std()).item()
            a_std = all_with_offset.select(pl.col(col).std()).item()
            if v_std is None or n_std is None or a_std is None or v_std == 0 or n_std == 0 or a_std == 0:
                diff_std = None
            else:
                # |vtype - nonvtype| / pooled std
                pooled_std = np.sqrt((v_std**2 + n_std**2) / 2)
                diff_std = abs(v_mean - n_mean) / pooled_std if pooled_std > 0 else None
            factor_stats.append({
                "factor": f, "vtype_mean": v_mean, "nonvtype_mean": n_mean,
                "all_mean": a_mean, "diff_std": diff_std,
                "v_minus_n": v_mean - n_mean if v_mean is not None and n_mean is not None else None,
            })

        results[f"T{'+' if offset>=0 else ''}{offset}"] = factor_stats

    return results


def main():
    print("=" * 80)
    print("44 vtype 当前表现诊断 + 真实 V 型反转因子轨迹分析")
    print("=" * 80)

    # Step 1: 加载 vtype + smart_gated picks
    print("\n[1] 加载 vtype_top20 和 smart_gated_top20...")
    vtype_df = pl.read_parquet(VTYPE_PATH) if VTYPE_PATH.exists() else pl.DataFrame()
    print(f"  vtype picks: {len(vtype_df)} 行, {vtype_df['date'].n_unique()} 天")

    # Step 2: 加载 raw + CS + regime
    print("\n[2] 加载日线 raw + CS + regime (2022-01-01 ~ 2026-07-17)...")
    raw_with_regime = load_raw_with_cs(date(2022, 1, 1), date(2026, 7, 17))
    raw_with_regime = compute_returns_and_regime(raw_with_regime)
    print(f"  总样本: {len(raw_with_regime)} 行")
    regime_counts = raw_with_regime.group_by("regime").agg(pl.len().alias("n")).sort("regime")
    print(f"  regime 分布: {regime_counts.to_dicts()}")

    # Step 3: vtype 按 regime 表现
    print("\n[3] vtype 按 regime 表现分析...")
    vtype_by_regime = analyze_vtype_by_regime(vtype_df, raw_with_regime)
    print(vtype_by_regime)

    # 同时计算 random 基准 (每个 regime 内随机抽 20 只)
    print("\n[4] Random 基准 (每个 regime 内每日随机 20 只)...")
    # 用 polars shuffle
    rng = np.random.default_rng(42)
    raw_non_null = raw_with_regime.filter(pl.col("fwd_ret_5d").is_not_null())
    raw_non_null = raw_non_null.with_columns(
        pl.col("symbol").shuffle(seed=int(rng.integers(0, 2**31 - 1))).over("date").alias("_rnd_key")
    )
    random_top20 = (
        raw_non_null.sort(["date", "_rnd_key"])
        .group_by("date", maintain_order=True)
        .head(20)
    )

    random_overall = random_top20.select([
        pl.lit("ALL").alias("regime"),
        pl.len().alias("n"),
        pl.col("fwd_ret_5d").mean().alias("mean"),
        pl.col("fwd_ret_5d").median().alias("median"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate"),
        (pl.col("fwd_ret_5d") >= 0.08).mean().alias("big_up"),
        (pl.col("fwd_ret_5d") <= -0.05).mean().alias("big_dn"),
    ])
    random_by_regime = (
        random_top20.group_by("regime")
        .agg([
            pl.len().alias("n"),
            pl.col("fwd_ret_5d").mean().alias("mean"),
            pl.col("fwd_ret_5d").median().alias("median"),
            (pl.col("fwd_ret_5d") > 0).mean().alias("win_rate"),
            (pl.col("fwd_ret_5d") >= 0.08).mean().alias("big_up"),
            (pl.col("fwd_ret_5d") <= -0.05).mean().alias("big_dn"),
        ])
        .sort("regime")
    )
    random_stats = pl.concat([random_overall, random_by_regime], how="vertical_relaxed")
    print(random_stats)

    # Step 5: 定义真实 V 型反转样本
    print("\n[5] 定义真实 V 型反转样本 (pre_ret<=-5% AND fwd_ret>=+8%)...")
    true_vtype = find_true_vtype_samples(raw_with_regime)
    print(f"  真实 V 型样本: {len(true_vtype)} 行 ({len(true_vtype)/len(raw_with_regime)*100:.2f}%)")

    # 按 regime 分布
    vtype_regime_dist = true_vtype.group_by("regime").agg([
        pl.len().alias("n"),
        (pl.len() / len(true_vtype)).alias("ratio"),
    ]).sort("regime")
    print(f"  按 regime 分布:")
    print(vtype_regime_dist)

    # 对照组: 下跌继续下跌
    non_vtype = raw_with_regime.filter(
        (pl.col("pre_ret_5d") <= -0.05) &
        (pl.col("fwd_ret_5d") <= -0.05)
    )
    print(f"  对照组 (下跌继续下跌): {len(non_vtype)} 行 ({len(non_vtype)/len(raw_with_regime)*100:.2f}%)")

    # Step 6: 因子轨迹分析
    print("\n[6] 真实 V 型反转 vs 下跌继续下跌 在 T-5/T-3/T-1/T/T+1/T+3 的因子差异...")
    trajectory = analyze_factor_trajectory(true_vtype, raw_with_regime)

    # 写入报告
    print(f"\n[7] 写入报告: {REPORT_PATH}")
    lines = []
    lines.append("=" * 100)
    lines.append(" 44 vtype 当前表现诊断 + 真实 V 型反转因子轨迹分析")
    lines.append("=" * 100)
    lines.append(f"分析范围: 2022-01-01 ~ 2026-07-17")
    lines.append("")

    # vtype 表现
    lines.append("=" * 100)
    lines.append(" 一、当前 vtype (4 因子 extreme_low) 按 regime 表现")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  regime        n        mean    median  win_rate    big_up    big_dn")
    lines.append("  " + "-" * 80)
    for row in vtype_by_regime.iter_rows(named=True):
        lines.append(f"  {row['regime']:<10}  {int(row['n']):>6}  {row['mean']*100:>8.2f}%  {row['median']*100:>8.2f}%  {row['win_rate']*100:>8.2f}%  {row['big_up']*100:>8.2f}%  {row['big_dn']*100:>8.2f}%")
    lines.append("")
    lines.append("  对照 Random (每日随机 20 只):")
    lines.append("  regime        n        mean    median  win_rate    big_up    big_dn")
    lines.append("  " + "-" * 80)
    for row in random_stats.iter_rows(named=True):
        lines.append(f"  {row['regime']:<10}  {int(row['n']):>6}  {row['mean']*100:>8.2f}%  {row['median']*100:>8.2f}%  {row['win_rate']*100:>8.2f}%  {row['big_up']*100:>8.2f}%  {row['big_dn']*100:>8.2f}%")
    lines.append("")

    # 真实 V 型样本统计
    lines.append("=" * 100)
    lines.append(" 二、真实 V 型反转样本 (pre_ret_5d<=-5% AND fwd_ret_5d>=+8%)")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  真实 V 型样本: {len(true_vtype)} 行 ({len(true_vtype)/len(raw_with_regime)*100:.2f}%)")
    lines.append(f"  对照组 (下跌继续下跌): {len(non_vtype)} 行 ({len(non_vtype)/len(raw_with_regime)*100:.2f}%)")
    lines.append("")
    lines.append("  真实 V 型样本按 regime 分布:")
    lines.append("  regime        n        ratio")
    lines.append("  " + "-" * 40)
    for row in vtype_regime_dist.iter_rows(named=True):
        lines.append(f"  {row['regime']:<10}  {int(row['n']):>6}  {row['ratio']*100:>8.2f}%")
    lines.append("")

    # 因子轨迹
    lines.append("=" * 100)
    lines.append(" 三、真实 V 型 vs 下跌继续下跌 在各时间点的因子差异 (按 |diff_std| 排序)")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  时间点: T-5 (下跌中段), T-3 (下跌末期), T-1 (启动前), T (启动日), T+1 (启动后1日), T+3 (启动后3日)")
    lines.append("  diff_std = |vtype_mean - nonvtype_mean| / pooled_std")
    lines.append("")

    for tag, stats in trajectory.items():
        # 按 diff_std 降序排序
        sorted_stats = sorted([s for s in stats if s["diff_std"] is not None],
                              key=lambda x: x["diff_std"], reverse=True)
        lines.append(f"  === {tag} (Top 15 by |diff_std|) ===")
        lines.append(f"  {'factor':<15}  {'vtype_mean':>14}  {'nonvtype_mean':>14}  {'all_mean':>14}  {'diff_std':>10}  {'direction':>10}")
        lines.append("  " + "-" * 90)
        for s in sorted_stats[:15]:
            direction = "偏高" if s["v_minus_n"] > 0 else "偏低"
            lines.append(f"  {s['factor']:<15}  {s['vtype_mean']:>14.4f}  {s['nonvtype_mean']:>14.4f}  {s['all_mean']:>14.4f}  {s['diff_std']:>10.4f}  {direction:>10}")
        lines.append("")

    # 跨时间点对比
    lines.append("=" * 100)
    lines.append(" 四、跨时间点 diff_std 演变 (Top 20 因子, 显示 V 型反转启动前后差异变化)")
    lines.append("=" * 100)
    lines.append("")

    # 收集所有因子的跨时间点 diff_std
    factor_cross = {}
    for tag, stats in trajectory.items():
        for s in stats:
            if s["diff_std"] is not None:
                f = s["factor"]
                if f not in factor_cross:
                    factor_cross[f] = {}
                factor_cross[f][tag] = s["diff_std"]

    # 计算每个因子的最大 diff_std, 排序
    factor_max = [(f, max(tags.values())) for f, tags in factor_cross.items()]
    factor_max.sort(key=lambda x: x[1], reverse=True)

    time_tags = ["T-5", "T-3", "T-1", "T", "T+1", "T+3"]
    header = f"  {'factor':<15}" + "".join([f"  {t:>8}" for t in time_tags]) + "  {'最强时刻':>10}  {'最强值':>10}"
    lines.append(header)
    lines.append("  " + "-" * 100)
    for f, _ in factor_max[:20]:
        tags = factor_cross[f]
        max_tag = max(tags, key=tags.get)
        max_val = tags[max_tag]
        row = f"  {f:<15}"
        for t in time_tags:
            v = tags.get(t)
            row += f"  {v:>8.3f}" if v is not None else f"  {'N/A':>8}"
        row += f"  {max_tag:>10}  {max_val:>10.3f}"
        lines.append(row)

    lines.append("")
    lines.append("=" * 100)
    lines.append(" 五、总结")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  1. 当前 vtype 表现分析: 查看 vtype 在各 regime 的 mean/win_rate/big_dn vs random")
    lines.append("  2. 真实 V 型样本占比: 查看真实 V 型反转样本有多少, 在哪些 regime 集中")
    lines.append("  3. 因子轨迹差异: 查看真实 V 型反转在 T-5/T-3/T-1/T/T+1/T+3 的因子特征")
    lines.append("  4. 关键发现: 哪些因子在哪个时间点差异最大 → 用于设计新 vtype 事件")
    lines.append("  5. 下一步 (45号): 用 60min 因子轨迹 + 日线因子轨迹 combo 设计新 vtype")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已生成: {REPORT_PATH}")
    print(f"\n核心结论预览:")
    print(f"  vtype 当前整体: n={vtype_by_regime.filter(pl.col('regime')=='ALL')['n'][0]}, mean={vtype_by_regime.filter(pl.col('regime')=='ALL')['mean'][0]*100:.2f}%")
    print(f"  random 整体:    n={random_stats.filter(pl.col('regime')=='ALL')['n'][0]}, mean={random_stats.filter(pl.col('regime')=='ALL')['mean'][0]*100:.2f}%")
    print(f"  真实 V 型样本: {len(true_vtype)} 行 ({len(true_vtype)/len(raw_with_regime)*100:.2f}%)")


if __name__ == "__main__":
    main()
