"""42 重新定义"启动第一天" + 分析启动后延续性

35-40 号失败的根因:
  反向工程方法用 T+5d>=8% 反推"启动前"特征, 受生存者偏差影响, 选股失败
  35号 T 日 21 因子 → 36号失败
  37号 T-5 多因子 → 38号失败
  39号 重新定义启动前 → 仍动量高位
  40号 T-1 少量精准因子 → 5变体全失败

新思路 (方向 D):
  不预测"哪些股票会启动" (已证明不可行)
  而是识别"已经启动第一天的股票", 从中选"能延续上涨"的
  这正是用户说的"在启动第一天发现它们"

启动第一天定义 (新):
  1. 当日涨幅 > 5% (明显启动, 不是震荡)
  2. T-5 到 T-1 涨幅 < 3% (前期未启动, 不是中段)
  3. vol > 1.5 * mavol5 (放量启动)
  4. bear regime (熊市环境)

延续性定义:
  启动后 T+1d, T+3d, T+5d 的收益
  - "能延续": T+5d >= 3% (启动后5天再涨3%)
  - "不延续": T+5d <= 0% (启动后5天跌回)

本脚本:
  Step 1: 识别所有"启动第一天"的股票 (bear regime)
  Step 2: 分析它们的 T+1d/T+3d/T+5d 延续性
  Step 3: 对比"能延续" vs "不延续" 在启动当日的 CS 因子差异
  Step 4: 找出"能延续"的预测因子 (这才是用户要的信号)

下一步 (43号):
  用"能延续"的预测因子构建评分, 在启动当日选股, 验证 T+5d 收益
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
REPORT_PATH = OUTPUT_DIR / "42_start_day_continuation_analysis.txt"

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

# 启动第一天定义
START_DAY_RET_THRESHOLD = 0.05    # 当日涨幅 > 5%
PRE_START_MAX_RET = 0.03          # T-5 到 T-1 涨幅 < 3% (前期未启动)
VOLUME_RATIO_THRESHOLD = 1.5      # vol > 1.5 * mavol5 (放量)

# 延续性定义
CONTINUE_5D = 0.03                # T+5d >= 3% (能延续)
NO_CONTINUE_5D = 0.0              # T+5d <= 0% (不延续)

WARMUP_DAYS = 200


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


def load_raw(start_date, end_date):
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


def compute_features(raw):
    """计算个股的多个时间窗口收益和量比"""
    raw = raw.sort(["symbol", "date"])
    # 当日涨幅
    raw = raw.with_columns(
        ((pl.col("close") / pl.col("close").shift(1).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("daily_ret")
    )
    # T-5 到 T-1 涨幅 (前4天到前1天的5天涨幅)
    raw = raw.with_columns(
        ((pl.col("close").shift(1).over("symbol") / pl.col("close").shift(5).over("symbol")) - 1.0)
        .cast(pl.Float32).alias("pre_ret_4d")
    )
    # 5日均量
    raw = raw.with_columns(
        pl.col("volume").rolling_mean(5).over("symbol").alias("mavol5_raw")
    )
    # 量比
    raw = raw.with_columns(
        (pl.col("volume") / pl.col("mavol5_raw")).cast(pl.Float32).alias("vol_ratio")
    )
    # T+1d, T+3d, T+5d 收益
    for n in [1, 3, 5]:
        raw = raw.with_columns(
            ((pl.col("close").shift(-n).over("symbol") / pl.col("close")) - 1.0)
            .cast(pl.Float32).alias(f"fwd_ret_{n}d")
        )
    return raw


def fmt_val(x, w=12):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    if abs(x) > 1000:
        return f"{x:>{w}.2f}"
    return f"{x:>{w}.4f}"


def fmt_pct(x, w=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    return f"{x*100:>{w}.2f}%"


def analyze_factor_diff(continue_df, no_continue_df, factors):
    """对比 能延续 vs 不延续 在启动当日的因子差异"""
    results = []
    for f in factors:
        col = f"d_{f}"
        if col not in continue_df.columns:
            continue
        c_vals = continue_df[col].drop_nulls().to_numpy()
        n_vals = no_continue_df[col].drop_nulls().to_numpy()
        if len(c_vals) == 0 or len(n_vals) == 0:
            continue
        c_vals = c_vals[np.isfinite(c_vals)]
        n_vals = n_vals[np.isfinite(n_vals)]
        if len(c_vals) == 0 or len(n_vals) == 0:
            continue
        c_mean = float(np.mean(c_vals))
        n_mean = float(np.mean(n_vals))
        n_std = float(np.std(n_vals))
        diff_std = (c_mean - n_mean) / n_std if n_std != 0 else 0.0
        results.append({
            "factor": f,
            "cont_mean": c_mean,
            "nocont_mean": n_mean,
            "diff": c_mean - n_mean,
            "diff_std": diff_std,
            "abs_diff_std": abs(diff_std),
        })
    results.sort(key=lambda x: x["abs_diff_std"], reverse=True)
    return results


def main():
    log("=" * 100)
    log(" 42 重新定义'启动第一天' + 分析启动后延续性")
    log("=" * 100)
    log("")
    log("35-40 号失败根因:")
    log("  反向工程方法用 T+5d>=8% 反推启动前特征, 受生存者偏差影响")
    log("")
    log("新思路 (方向 D):")
    log("  不预测'哪些股票会启动' (已证明不可行)")
    log("  而是识别'已经启动第一天的股票', 从中选'能延续上涨'的")
    log("  这正是用户说的'在启动第一天发现它们'")
    log("")
    log(f"启动第一天定义:")
    log(f"  1. 当日涨幅 > {START_DAY_RET_THRESHOLD*100:.0f}%")
    log(f"  2. T-5 到 T-1 涨幅 < {PRE_START_MAX_RET*100:.0f}% (前期未启动)")
    log(f"  3. vol > {VOLUME_RATIO_THRESHOLD} * mavol5 (放量)")
    log(f"  4. bear regime")
    log("")
    log(f"延续性定义:")
    log(f"  能延续: T+5d >= {CONTINUE_5D*100:.0f}%")
    log(f"  不延续: T+5d <= {NO_CONTINUE_5D*100:.0f}%")
    log("")

    # Step 1: 加载数据
    log("[Step 1] 加载 raw + CS 因子 ...")
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 17)
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)

    raw = load_raw(raw_start, raw_end)
    cs = load_cs_factors(min_date, max_date, ALL_FACTORS)
    log(f"  raw: {len(raw):,} 行")
    log(f"  cs: {len(cs):,} 行")

    # Step 2: 计算 features + regime
    log(f"\n[Step 2] 计算 features + regime ...")
    raw = compute_features(raw)
    regime_df = compute_market_features(raw)

    # Step 3: 合并数据
    log(f"\n[Step 3] 合并数据 ...")
    df = raw.select([
        "symbol", "date", "close", "volume", "daily_ret", "pre_ret_4d",
        "vol_ratio", "fwd_ret_1d", "fwd_ret_3d", "fwd_ret_5d"
    ]).join(cs, on=["symbol", "date"], how="inner")
    df = df.join(regime_df.select(["date", "regime", "market_ret_5d"]), on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    log(f"  合并后: {len(df):,} 行")

    # Step 4: 识别"启动第一天"
    log(f"\n[Step 4] 识别启动第一天 ...")
    start_days = df.filter(
        (pl.col("regime") == "bear") &
        (pl.col("daily_ret") > START_DAY_RET_THRESHOLD) &
        (pl.col("pre_ret_4d") < PRE_START_MAX_RET) &
        (pl.col("vol_ratio") > VOLUME_RATIO_THRESHOLD) &
        (pl.col("fwd_ret_5d").is_not_null())
    )
    log(f"  启动第一天候选: {len(start_days):,} 行, {start_days['date'].n_unique()} 天")

    if len(start_days) == 0:
        log("  ✗ 无候选, 退出")
        return

    # 启动后延续性分布
    cont_5d = start_days.filter(pl.col("fwd_ret_5d") >= CONTINUE_5D)
    nocont_5d = start_days.filter(pl.col("fwd_ret_5d") <= NO_CONTINUE_5D)
    mid_5d = start_days.filter(
        (pl.col("fwd_ret_5d") > NO_CONTINUE_5D) & (pl.col("fwd_ret_5d") < CONTINUE_5D)
    )

    log(f"  能延续 (T+5d >= {CONTINUE_5D*100:.0f}%): {len(cont_5d):,} ({len(cont_5d)/len(start_days)*100:.2f}%)")
    log(f"  不延续 (T+5d <= {NO_CONTINUE_5D*100:.0f}%): {len(nocont_5d):,} ({len(nocont_5d)/len(start_days)*100:.2f}%)")
    log(f"  中间: {len(mid_5d):,} ({len(mid_5d)/len(start_days)*100:.2f}%)")

    # T+1d/T+3d/T+5d 整体延续性统计
    log(f"\n  启动后收益分布 (所有启动第一天):")
    for n in [1, 3, 5]:
        vals = start_days[f"fwd_ret_{n}d"].drop_nulls().to_numpy()
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            log(f"    T+{n}d: mean={np.mean(vals)*100:+.2f}%, median={np.median(vals)*100:+.2f}%, win_rate={(vals>0).mean()*100:.2f}%, big_up={(vals>0.05).mean()*100:.2f}%, big_dn={(vals<-0.05).mean()*100:.2f}%")

    # Step 5: 对比"能延续" vs "不延续" 的因子差异
    log(f"\n[Step 5] 对比'能延续' vs '不延续' 在启动当日的因子差异 ...")
    factor_diff = analyze_factor_diff(cont_5d, nocont_5d, ALL_FACTORS)

    # 生成报告
    lines = []
    lines.append("=" * 100)
    lines.append(" 42 重新定义'启动第一天' + 分析启动后延续性报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append("")
    lines.append("35-40 号失败根因:")
    lines.append("  反向工程方法用 T+5d>=8% 反推启动前特征, 受生存者偏差影响")
    lines.append("")
    lines.append("新思路 (方向 D):")
    lines.append("  不预测'哪些股票会启动' (已证明不可行)")
    lines.append("  而是识别'已经启动第一天的股票', 从中选'能延续上涨'的")
    lines.append("  这正是用户说的'在启动第一天发现它们'")
    lines.append("")
    lines.append(f"启动第一天定义:")
    lines.append(f"  1. 当日涨幅 > {START_DAY_RET_THRESHOLD*100:.0f}%")
    lines.append(f"  2. T-5 到 T-1 涨幅 < {PRE_START_MAX_RET*100:.0f}% (前期未启动)")
    lines.append(f"  3. vol > {VOLUME_RATIO_THRESHOLD} * mavol5 (放量)")
    lines.append(f"  4. bear regime")
    lines.append("")
    lines.append(f"延续性定义:")
    lines.append(f"  能延续: T+5d >= {CONTINUE_5D*100:.0f}%")
    lines.append(f"  不延续: T+5d <= {NO_CONTINUE_5D*100:.0f}%")
    lines.append("")

    # 样本统计
    lines.append("=" * 100)
    lines.append(" 一、样本统计")
    lines.append("=" * 100)
    lines.append(f"\n  启动第一天候选 (bear regime): {len(start_days):,} 行, {start_days['date'].n_unique()} 天")
    lines.append(f"  能延续 (T+5d >= {CONTINUE_5D*100:.0f}%): {len(cont_5d):,} ({len(cont_5d)/len(start_days)*100:.2f}%)")
    lines.append(f"  不延续 (T+5d <= {NO_CONTINUE_5D*100:.0f}%): {len(nocont_5d):,} ({len(nocont_5d)/len(start_days)*100:.2f}%)")
    lines.append(f"  中间: {len(mid_5d):,} ({len(mid_5d)/len(start_days)*100:.2f}%)")
    lines.append("")

    # 启动后收益分布
    lines.append("=" * 100)
    lines.append(" 二、启动后收益分布 (所有启动第一天)")
    lines.append("=" * 100)
    lines.append(f"\n  {'horizon':<10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 60)
    for n in [1, 3, 5]:
        vals = start_days[f"fwd_ret_{n}d"].drop_nulls().to_numpy()
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            lines.append(
                f"  T+{n}d{'':<6}"
                f"{np.mean(vals)*100:>9.2f}%"
                f"{np.median(vals)*100:>9.2f}%"
                f"{(vals>0).mean()*100:>9.2f}%"
                f"{(vals>0.05).mean()*100:>9.2f}%"
                f"{(vals<-0.05).mean()*100:>9.2f}%"
            )
    lines.append("")

    # 因子差异 Top 20
    lines.append("=" * 100)
    lines.append(" 三、'能延续' vs '不延续' 在启动当日的因子差异 (Top 20)")
    lines.append("=" * 100)
    lines.append(f"\n  {'因子':<14}{'能延续':>14}{'不延续':>14}{'差异':>14}{'|差异|std':>12}")
    lines.append("-" * 80)
    for r in factor_diff[:20]:
        lines.append(
            f"  d_{r['factor']:<12}"
            f"{fmt_val(r['cont_mean'], 12):>14}"
            f"{fmt_val(r['nocont_mean'], 12):>14}"
            f"{fmt_val(r['diff'], 12):>14}"
            f"{r['abs_diff_std']:>12.4f}"
        )
    lines.append("")

    # 启动当日因子状态 (能延续 vs 不延续 vs 所有)
    lines.append("=" * 100)
    lines.append(" 四、启动当日关键因子状态对比 (能延续 vs 不延续 vs 所有启动)")
    lines.append("=" * 100)
    # 计算"所有启动"的因子均值
    lines.append(f"\n  {'因子':<14}{'能延续':>14}{'不延续':>14}{'所有启动':>14}{'方向':>10}{'|diff|std':>10}")
    lines.append("-" * 90)

    for r in factor_diff[:25]:
        f = r["factor"]
        col = f"d_{f}"
        all_vals = start_days[col].drop_nulls().to_numpy()
        all_vals = all_vals[np.isfinite(all_vals)] if len(all_vals) > 0 else all_vals
        all_mean = float(np.mean(all_vals)) if len(all_vals) > 0 else np.nan
        direction = "偏高" if r["diff"] > 0 else "偏低"
        lines.append(
            f"  d_{f:<12}"
            f"{fmt_val(r['cont_mean'], 12):>14}"
            f"{fmt_val(r['nocont_mean'], 12):>14}"
            f"{fmt_val(all_mean, 12):>14}"
            f"{direction:>10}"
            f"{r['abs_diff_std']:>10.4f}"
        )
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 五、总结")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  1. 启动第一天候选 (bear regime, 当日涨>5% + 前期未启动 + 放量): {len(start_days):,} 行")
    lines.append(f"  2. 启动后延续性: 能延续 {len(cont_5d)/len(start_days)*100:.2f}%, 不延续 {len(nocont_5d)/len(start_days)*100:.2f}%")
    lines.append(f"  3. 找出'能延续' vs '不延续' 的因子差异 (Top 因子见上表)")
    lines.append(f"  4. 下一步 (43号): 用这些因子构建评分, 在启动当日选股, 验证 T+5d 收益")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    REPORT_PATH.write_text(text, encoding="utf-8")
    log(f"\n  报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
