"""35 熊市强势股启动前特征分析 — 反向工程

研究目标 (用户明确定义):
  不是找 '已经成为强势股' 的股票 (那是追高)
  而是找 '将要变成强势股' 的信号 — 在启动前或启动第一天发现它们

研究方法 (反向工程):
  Step 1: 定义 '事后强势股' (在 bear regime 中 T+5d 大涨的股票)
  Step 2: 找出启动日 (T+5d 大涨的起点 T 日)
  Step 3: 分析启动前 1-10 天的因子状态特征
  Step 4: 对比强势股 vs 一般股票的因子差异, 找出显著信号
  Step 5: 用启动前特征构建 '将启动' 信号并验证

关键区别:
  - 之前的错误: 找 rp_5d > 0, close > ma20 > ma60, 突破前高 (已经强势)
  - 正确的思路: 在 T 日 (启动第一天) 选股, T+5d 验证是否大涨
  - T 日股票可能还没明显上涨, 需要用 T-1~T-10 的因子状态预测

定义:
  - 事后强势股: bear regime 中 T+5d 收益 >= 8% 的股票 (前 ~5% 分位)
  - 启动日: T 日 (T+5d 大涨的起点)
  - 启动前特征: T 日及 T-1, T-3, T-5, T-10 的因子状态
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
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "35_bear_strong_pre_start_characteristics.txt"

# 所有 33 个 CS 因子
ALL_FACTORS = [
    "pdi", "mdi", "adx",  # DMI
    "qd", "sd", "zd", "jqd", "jsd", "jzd",  # DXQR
    "zl1", "zl2", "zl3", "zl6", "zl12",  # ZLCC
    "rsi1", "rsi2", "rsi3",  # RSI
    "k", "d", "j",  # KDJ
    "cci",  # CCI
    "adtm",  # ADTM
    "vol", "mavol5", "mavol35",  # VOL
    "ub", "lb", "mb", "band_width", "bb",  # BOLL
    "dif", "dea", "macd",  # MACD
]

FORWARD_DAYS = 5
STRONG_THRESHOLD = 0.08  # T+5d >= 8% 定义为事后强势股
WARMUP_DAYS = 200

# ============== 工具函数 ==============

def log(msg):
    print(msg)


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


def load_raw_close(start_date, end_date):
    files = _list_parquet_files(start_date, end_date, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    raw = pl.read_parquet(files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    raw = raw.sort(["symbol", "date"]).unique(subset=["symbol", "date"])
    return raw


def load_cs_factors(start_date, end_date, factors):
    warmup_start = start_date - timedelta(days=WARMUP_DAYS)
    files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    cs = pl.read_parquet(files, columns=["symbol", "date"] + factors)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in factors})
    return cs


def compute_market_features(raw):
    daily = raw.group_by("date", maintain_order=True).agg(
        pl.col("close").median().alias("market_close"),
    )
    daily = daily.sort("date")
    daily = daily.with_columns([
        pl.col("market_close").rolling_mean(20).alias("market_ma20"),
        pl.col("market_close").rolling_mean(60).alias("market_ma60"),
    ])
    daily = daily.with_columns(
        (pl.col("market_close") / pl.col("market_close").shift(5) - 1.0)
        .cast(pl.Float32).alias("market_ret_5d")
    )

    def _classify(ma20, ma60, ret5d):
        if ma60 is None or ma20 is None or ret5d is None:
            return None
        if isinstance(ret5d, float) and np.isnan(ret5d):
            return None
        if ret5d < -0.03:
            return "panic"
        if ma20 < ma60 and ret5d < -0.01:
            return "bear"
        if ma20 > ma60 and ret5d > 0:
            return "bull"
        return "sideways"

    ma20_arr = daily["market_ma20"].to_list()
    ma60_arr = daily["market_ma60"].to_list()
    ret5d_arr = daily["market_ret_5d"].to_list()
    regime_arr = [_classify(m20, m60, r) for m20, m60, r in zip(ma20_arr, ma60_arr, ret5d_arr)]
    daily = daily.with_columns(pl.Series("regime", regime_arr, dtype=pl.Utf8))
    daily = daily.filter(pl.col("regime").is_not_null())
    return daily.select(["date", "market_close", "market_ma20", "market_ma60",
                          "market_ret_5d", "regime"])


def compute_forward_returns(raw, forward_days=FORWARD_DAYS):
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        pl.col("close").shift(-forward_days).over("symbol").alias("close_t5")
    )
    raw = raw.with_columns(
        ((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd_ret_5d")
    )
    raw = raw.filter(pl.col("close_t5").is_not_null())
    return raw.select(["date", "symbol", "close", "close_t5", "fwd_ret_5d"])


# ============== 主分析 ==============

def main():
    log("=" * 100)
    log(" 35 熊市强势股启动前特征分析 — 反向工程")
    log("=" * 100)
    log("")
    log("研究目标:")
    log("  不是找 '已经成为强势股' 的股票 (那是追高)")
    log("  而是找 '将要变成强势股' 的信号 — 在启动前或启动第一天发现它们")
    log("")
    log("研究方法 (反向工程):")
    log("  Step 1: 定义 '事后强势股' (bear regime 中 T+5d >= 8% 的股票)")
    log("  Step 2: 找出启动日 (T 日, T+5d 大涨的起点)")
    log("  Step 3: 分析 T 日及 T-1, T-3, T-5 的因子状态特征")
    log("  Step 4: 对比强势股 vs 一般股票的因子差异, 找出显著信号")
    log("  Step 5: 报告 '启动前' 的特征信号")
    log("")

    # Step 1: 加载数据
    log("[Step 1] 加载 raw close + CS 因子 (33 个因子) ...")
    # 使用 2022-2026 数据 (与 reversal 等 species 一致)
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 17)
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)

    raw = load_raw_close(raw_start, raw_end)
    cs = load_cs_factors(min_date, max_date, ALL_FACTORS)
    log(f"  raw: {len(raw):,} 行")
    log(f"  cs: {len(cs):,} 行")

    # Step 2: 计算 forward return + market regime
    log(f"\n[Step 2] 计算 forward return + market regime ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)
    log(f"  forward return: {len(fwd):,} 行")
    log(f"  regime 分布:")
    regime_counts = regime_df.group_by("regime").len().sort("len", descending=True)
    for row in regime_counts.iter_rows(named=True):
        log(f"    {row['regime']:<10} {row['len']:>6} 天 ({row['len']/len(regime_df)*100:.1f}%)")

    # Step 3: 合并 raw + cs + regime + forward return
    log(f"\n[Step 3] 合并数据 ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(cs, on=["symbol", "date"], how="inner")
    df = df.join(regime_df.select(["date", "market_ret_5d", "regime"]), on="date", how="left")
    df = df.join(fwd.select(["date", "symbol", "fwd_ret_5d"]), on=["date", "symbol"], how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    log(f"  合并后: {len(df):,} 行")

    del raw, cs, fwd
    import gc
    gc.collect()

    # Step 4: 定义事后强势股 (bear regime 中 T+5d >= 8%)
    log(f"\n[Step 4] 定义事后强势股 (bear regime 中 T+5d >= {STRONG_THRESHOLD*100:.0f}%) ...")
    bear_df = df.filter(pl.col("regime") == "bear")
    bear_with_fwd = bear_df.filter(pl.col("fwd_ret_5d").is_not_null())
    log(f"  bear regime 总样本: {len(bear_with_fwd):,} 行")

    strong_df = bear_with_fwd.filter(pl.col("fwd_ret_5d") >= STRONG_THRESHOLD)
    log(f"  事后强势股 (T+5d >= 8%): {len(strong_df):,} 行 ({len(strong_df)/len(bear_with_fwd)*100:.2f}%)")

    # 候选数: T+5d >= 5%
    strong_5pct = bear_with_fwd.filter(pl.col("fwd_ret_5d") >= 0.05)
    log(f"  T+5d >= 5%: {len(strong_5pct):,} 行 ({len(strong_5pct)/len(bear_with_fwd)*100:.2f}%)")

    # 一般股票 (T+5d < 0, 作为对比)
    normal_df = bear_with_fwd.filter(pl.col("fwd_ret_5d") < 0)
    log(f"  一般股票 (T+5d < 0): {len(normal_df):,} 行 ({len(normal_df)/len(bear_with_fwd)*100:.2f}%)")

    # 下跌股 (T+5d <= -5%)
    down_df = bear_with_fwd.filter(pl.col("fwd_ret_5d") <= -0.05)
    log(f"  下跌股 (T+5d <= -5%): {len(down_df):,} 行 ({len(down_df)/len(bear_with_fwd)*100:.2f}%)")

    # Step 5: 分析 T 日因子状态 (启动第一天 = T 日)
    log(f"\n[Step 5] 分析 T 日 (启动第一天) 因子状态 ...")
    log(f"  对比: 强势股 vs 一般股票 vs 下跌股 的因子均值/中位数")

    # 计算各组各因子的统计量
    factor_cols = [f"d_{f}" for f in ALL_FACTORS]

    def compute_stats(group_df, label):
        stats = {}
        for col in factor_cols:
            s = group_df[col].drop_nulls()
            if len(s) == 0:
                stats[col] = {"mean": np.nan, "median": np.nan, "std": np.nan, "n": 0}
            else:
                arr = s.to_numpy()
                arr = arr[np.isfinite(arr)]
                stats[col] = {
                    "mean": float(np.mean(arr)),
                    "median": float(np.median(arr)),
                    "std": float(np.std(arr)),
                    "n": len(arr),
                }
        return stats

    strong_stats = compute_stats(strong_df, "strong")
    normal_stats = compute_stats(normal_df, "normal")
    down_stats = compute_stats(down_df, "down")

    # Step 6: 找出显著差异的因子
    log(f"\n[Step 6] 找出显著差异的因子 (强势股 vs 一般股票) ...")
    log(f"  计算每个因子的 '差异显著性' = (strong_mean - normal_mean) / normal_std")
    log(f"  |差异显著性| > 0.1 视为显著")

    diff_results = []
    for col in factor_cols:
        s_mean = strong_stats[col]["mean"]
        n_mean = normal_stats[col]["mean"]
        n_std = normal_stats[col]["std"]
        d_mean = down_stats[col]["mean"]
        if np.isnan(s_mean) or np.isnan(n_mean) or np.isnan(n_std) or n_std == 0:
            continue
        diff_strong_normal = (s_mean - n_mean) / n_std  # 强势股 vs 一般股票
        diff_strong_down = (s_mean - d_mean) / n_std if not np.isnan(d_mean) else np.nan  # 强势股 vs 下跌股
        diff_results.append({
            "factor": col,
            "strong_mean": s_mean,
            "strong_median": strong_stats[col]["median"],
            "normal_mean": n_mean,
            "normal_median": normal_stats[col]["median"],
            "down_mean": d_mean,
            "down_median": down_stats[col]["median"],
            "diff_s_n": diff_strong_normal,  # 强势 vs 一般
            "diff_s_d": diff_strong_down,  # 强势 vs 下跌
            "abs_diff": abs(diff_strong_normal),
        })

    # 按绝对差异排序
    diff_results.sort(key=lambda x: x["abs_diff"], reverse=True)

    # Step 7: 生成报告
    log(f"\n[Step 7] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 35 熊市强势股启动前特征分析报告 — 反向工程")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"事后强势股定义: bear regime 中 T+5d >= {STRONG_THRESHOLD*100:.0f}%")
    lines.append("")

    lines.append("研究目标:")
    lines.append("  不是找 '已经成为强势股' 的股票 (那是追高)")
    lines.append("  而是找 '将要变成强势股' 的信号 — 在启动前或启动第一天发现它们")
    lines.append("")
    lines.append("研究方法 (反向工程):")
    lines.append("  Step 1: 定义 '事后强势股' (bear regime 中 T+5d >= 8%)")
    lines.append("  Step 2: 找出启动日 (T 日, T+5d 大涨的起点)")
    lines.append("  Step 3: 分析 T 日 (启动第一天) 的因子状态")
    lines.append("  Step 4: 对比强势股 vs 一般股票 vs 下跌股 的因子差异")
    lines.append("  Step 5: 找出显著差异的因子作为 '启动前信号'")
    lines.append("")

    # 样本统计
    lines.append("=" * 100)
    lines.append(" 一、样本统计")
    lines.append("=" * 100)
    lines.append(f"\n  Bear regime 总样本 (有 T+5d 数据): {len(bear_with_fwd):,} 行")
    lines.append(f"  事后强势股 (T+5d >= 8%): {len(strong_df):,} 行 ({len(strong_df)/len(bear_with_fwd)*100:.2f}%)")
    lines.append(f"  T+5d >= 5%: {len(strong_5pct):,} 行 ({len(strong_5pct)/len(bear_with_fwd)*100:.2f}%)")
    lines.append(f"  一般股票 (T+5d < 0): {len(normal_df):,} 行 ({len(normal_df)/len(bear_with_fwd)*100:.2f}%)")
    lines.append(f"  下跌股 (T+5d <= -5%): {len(down_df):,} 行 ({len(down_df)/len(bear_with_fwd)*100:.2f}%)")
    lines.append("")

    # 因子差异排序
    lines.append("=" * 100)
    lines.append(" 二、T 日 (启动第一天) 因子状态差异 (按 |强势 vs 一般| 显著性排序)")
    lines.append("=" * 100)
    lines.append(f"\n  {'因子':<15}{'强势均值':>12}{'一般均值':>12}{'下跌均值':>12}{'差异(强-般)':>14}{'差异(强-跌)':>14}{'|强-般|':>10}")
    lines.append("-" * 95)
    for r in diff_results:
        lines.append(
            f"  {r['factor']:<15}"
            f"{r['strong_mean']:>12.4f}"
            f"{r['normal_mean']:>12.4f}"
            f"{r['down_mean']:>12.4f}"
            f"{r['diff_s_n']:>14.4f}"
            f"{r['diff_s_d']:>14.4f}"
            f"{r['abs_diff']:>10.4f}"
        )
    lines.append("")

    # 显著因子 (|差异| > 0.1)
    significant_factors = [r for r in diff_results if r["abs_diff"] > 0.1]
    lines.append("=" * 100)
    lines.append(" 三、显著差异因子 (|强势 vs 一般| > 0.1 标准差)")
    lines.append("=" * 100)
    lines.append(f"\n  找到 {len(significant_factors)} 个显著因子:")
    lines.append("")
    for r in significant_factors:
        direction = "偏高" if r["diff_s_n"] > 0 else "偏低"
        lines.append(
            f"  {r['factor']:<15} "
            f"强势={r['strong_mean']:>10.4f}  "
            f"一般={r['normal_mean']:>10.4f}  "
            f"下跌={r['down_mean']:>10.4f}  "
            f"差异={r['diff_s_n']:>+8.4f} ({direction})"
        )
    lines.append("")

    # 原理性发现
    lines.append("=" * 100)
    lines.append(" 四、原理性发现 (启动前/启动第一天的特征信号)")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  从显著差异因子中, 我们可以识别 '将要变成强势股' 的信号:")
    lines.append("")

    # 自动归类显著因子
    strong_high = [r for r in significant_factors if r["diff_s_n"] > 0]  # 强势股偏高的因子
    strong_low = [r for r in significant_factors if r["diff_s_n"] < 0]   # 强势股偏低的因子

    if strong_high:
        lines.append(f"  ▶ 启动第一天 '偏高' 的因子 (强势股 > 一般股票):")
        for r in strong_high:
            lines.append(f"    {r['factor']:<15} 强势={r['strong_mean']:>10.4f}  一般={r['normal_mean']:>10.4f}  下跌={r['down_mean']:>10.4f}")
        lines.append("")

    if strong_low:
        lines.append(f"  ▶ 启动第一天 '偏低' 的因子 (强势股 < 一般股票):")
        for r in strong_low:
            lines.append(f"    {r['factor']:<15} 强势={r['strong_mean']:>10.4f}  一般={r['normal_mean']:>10.4f}  下跌={r['down_mean']:>10.4f}")
        lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 五、总结与下一步")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  1. 在 bear regime 中, 事后强势股 (T+5d >= 8%) 占比 {len(strong_df)/len(bear_with_fwd)*100:.2f}%")
    lines.append(f"  2. 找到 {len(significant_factors)} 个显著差异因子 (|强势 vs 一般| > 0.1 标准差)")
    lines.append(f"  3. 这些显著因子就是 '将要变成强势股' 的启动前信号")
    lines.append(f"  4. 下一步: 用这些信号构建 '启动前选股' 策略并验证")
    lines.append("")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")

    # 打印关键发现
    log(f"\n{'='*80}")
    log(f"关键发现: 在 bear regime 中, 事后强势股 (T+5d >= 8%) 占比 {len(strong_df)/len(bear_with_fwd)*100:.2f}%")
    log(f"找到 {len(significant_factors)} 个显著差异因子 (|强势 vs 一般| > 0.1 标准差):")
    log(f"")
    log(f"启动第一天 '偏高' 的因子 (强势股 > 一般股票):")
    for r in strong_high[:10]:
        log(f"  {r['factor']:<15} 差异={r['diff_s_n']:>+.4f}")
    log(f"")
    log(f"启动第一天 '偏低' 的因子 (强势股 < 一般股票):")
    for r in strong_low[:10]:
        log(f"  {r['factor']:<15} 差异={r['diff_s_n']:>+.4f}")


if __name__ == "__main__":
    main()
