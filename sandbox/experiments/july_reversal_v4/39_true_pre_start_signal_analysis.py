"""39 真正的"启动前"信号分析 — 重新定义启动前 + 找出真正启动前因子

35-38 号失败的根因:
  35号定义的'事后强势股'(T+5d>=8%) 实际包含两类股票:
    A. 持续强势型: T-5到T已涨一波, T到T+5d再涨8% (37号发现这些T-5时已动量高位)
    B. 真正启动型: T-5到T平稳/下跌, T到T+5d才开始大涨 (这才是用户要找的)

  37号分析的'启动前'因子实际是A类的'已涨过'痕迹 (CCI=151, RSI1=73, j=92都是动量高位)
  38号用这些因子选股 = 选'5天前已超买'的股票 → T+5d 反而下跌 (mean -1.64%, big_dn 38%)

本脚本核心改进:
  1. 重新定义事后强势股 = T+5d >= 8% AND T-5到T涨幅 < 3% (确保T-5时还未启动)
  2. 对比 强势股 vs 一般股票 在 T-5 / T-10 / T-15 的因子差异
  3. 真正的'启动前'信号应该是: 底部反转/资金潜伏/量价背离, 而非动量高位

预期发现:
  在新定义下, T-5时强势股的因子应该是:
    - 趋势类 (pdi/mdi/adx): 接近一般股票, 但 mdi 偏低 (下跌动能减弱)
    - 振荡类 (rsi/kdj): 偏低 (从底部开始反转)
    - 量能类 (vol/mavol): 放大 (资金开始潜伏)
    - 资金类 (jzd/jqd/jsd): 出现底部背离 (资金开始流入)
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
REPORT_PATH = OUTPUT_DIR / "39_true_pre_start_signal_analysis.txt"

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

PRE_START_OFFSETS = [-1, -3, -5, -10, -15]

# 真正启动型强势股定义
STRONG_THRESHOLD = 0.08       # T+5d >= 8%
PRE_START_MAX_RET = 0.03      # T-5 到 T 涨幅 < 3% (确保T-5时还未启动)
GENERAL_UPPER = 0.0           # 一般股票 T+5d < 0
DOWN_THRESHOLD = -0.05        # 下跌股 T+5d <= -5%

WARMUP_DAYS = 200
FORWARD_DAYS = 5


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
    warmup_start = start_date - timedelta(days=WARMUP_DAYS * 2)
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
    return raw.select(["date", "symbol", "close", "fwd_ret_5d"])


def compute_pre_returns(raw, lookback_days):
    """计算 T-N 到 T 的涨幅 (close_T / close_{T-N} - 1)"""
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        pl.col("close").shift(lookback_days).over("symbol").alias(f"close_t_minus_{lookback_days}")
    )
    raw = raw.with_columns(
        ((pl.col("close") / pl.col(f"close_t_minus_{lookback_days}")) - 1.0)
        .cast(pl.Float32).alias(f"ret_{lookback_days}d")
    )
    return raw


def build_offset_table(raw_with_cs, factors):
    """构建 T-1, T-3, T-5, T-10, T-15 的因子偏移表"""
    log(f"  构建 offset 因子表 ...")
    df = raw_with_cs.sort(["symbol", "date"])

    offset_dfs = []
    for offset in PRE_START_OFFSETS:
        shift_n = -offset
        cols = ["symbol", "date"] + [f"d_{f}" for f in factors]
        shifted = df.select(cols).with_columns(
            pl.col("date").shift(shift_n).over("symbol").alias("_join_date")
        )
        shifted = shifted.drop("date").rename({"_join_date": "date"})
        rename_map = {f"d_{f}": f"d_{f}_Tm{abs(offset)}" for f in factors}
        shifted = shifted.rename(rename_map)
        shifted = shifted.filter(pl.col("date").is_not_null())
        offset_dfs.append(shifted)

    base = df.select(["symbol", "date"])
    for od in offset_dfs:
        base = base.join(od, on=["symbol", "date"], how="left")
    return base


def analyze_horizon(strong_df, general_df, factors, horizon_label):
    suffix = f"_Tm{horizon_label}"
    results = []
    for f in factors:
        col = f"d_{f}{suffix}"
        if col not in strong_df.columns:
            continue
        s_vals = strong_df[col].drop_nulls().to_numpy()
        g_vals = general_df[col].drop_nulls().to_numpy()
        if len(s_vals) == 0 or len(g_vals) == 0:
            continue
        s_vals = s_vals[np.isfinite(s_vals)]
        g_vals = g_vals[np.isfinite(g_vals)]
        if len(s_vals) == 0 or len(g_vals) == 0:
            continue
        s_mean = float(np.mean(s_vals))
        g_mean = float(np.mean(g_vals))
        g_std = float(np.std(g_vals))
        diff_std = (s_mean - g_mean) / g_std if g_std != 0 else 0.0
        results.append({
            "factor": f,
            "strong_mean": s_mean,
            "general_mean": g_mean,
            "diff": s_mean - g_mean,
            "diff_std": diff_std,
            "abs_diff_std": abs(diff_std),
        })
    results.sort(key=lambda x: x["abs_diff_std"], reverse=True)
    return results


def fmt_val(x, w=12):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    if abs(x) > 1000:
        return f"{x:>{w}.2f}"
    return f"{x:>{w}.4f}"


def main():
    log("=" * 100)
    log(" 39 真正的'启动前'信号分析 — 重新定义启动前 + 找出真正启动前因子")
    log("=" * 100)
    log("")
    log("35-38 号失败根因:")
    log("  事后强势股(T+5d>=8%) 包含两类:")
    log("    A. 持续强势型: T-5到T已涨一波, T到T+5d再涨8% (37号发现T-5时动量高位)")
    log("    B. 真正启动型: T-5到T平稳/下跌, T到T+5d才开始大涨 (用户要找的)")
    log("  37号分析的'启动前'因子实际是A类'已涨过'痕迹 → 38号用这些因子选股失败")
    log("")
    log("本脚本改进:")
    log("  1. 重新定义事后强势股 = T+5d >= 8% AND T-5到T涨幅 < 3% (确保T-5时未启动)")
    log("  2. 对比 强势股 vs 一般股票 在 T-1/T-3/T-5/T-10/T-15 的因子差异")
    log("  3. 真正的'启动前'信号应该是: 底部反转/资金潜伏/量价背离")
    log("")

    # Step 1: 加载数据
    log("[Step 1] 加载 raw close + CS 因子 ...")
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 17)
    raw_start = min_date - timedelta(days=400)
    raw_end = max_date + timedelta(days=15)

    raw = load_raw_close(raw_start, raw_end)
    cs = load_cs_factors(min_date, max_date, ALL_FACTORS)
    log(f"  raw: {len(raw):,} 行")
    log(f"  cs: {len(cs):,} 行")

    # Step 2: forward return + regime + pre_returns (T-5到T涨幅)
    log(f"\n[Step 2] 计算 forward return + market regime + pre_returns ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)
    # 计算 T-5 到 T 的涨幅
    raw_with_pre = compute_pre_returns(raw, 5)

    # Step 3: 合并 CS + regime
    log(f"\n[Step 3] 合并数据 + regime + pre_ret ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(
        cs, on=["symbol", "date"], how="inner"
    )
    df = df.join(regime_df.select(["date", "market_ret_5d", "regime"]),
                 on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    # 关联 T-5 到 T 的涨幅
    df = df.join(
        raw_with_pre.select(["symbol", "date", "ret_5d"]).rename({"ret_5d": "pre_ret_5d"}),
        on=["symbol", "date"], how="left"
    )
    df = df.join(fwd.select(["date", "symbol", "fwd_ret_5d"]),
                 on=["date", "symbol"], how="left")
    log(f"  合并后: {len(df):,} 行")

    # Step 4: 重新定义强势股
    log(f"\n[Step 4] 重新定义强势股 ...")
    bear_df = df.filter(pl.col("regime") == "bear").filter(
        pl.col("fwd_ret_5d").is_not_null()
    ).filter(pl.col("pre_ret_5d").is_not_null())

    log(f"  Bear regime (有 T+5d 和 pre_ret_5d): {len(bear_df):,} 行")

    # 原始强势股 (35号定义)
    strong_original = bear_df.filter(pl.col("fwd_ret_5d") >= STRONG_THRESHOLD)
    # 真正启动型强势股 (新定义: T+5d>=8% AND T-5到T涨幅<3%)
    strong_true = bear_df.filter(
        (pl.col("fwd_ret_5d") >= STRONG_THRESHOLD) &
        (pl.col("pre_ret_5d") < PRE_START_MAX_RET)
    )
    general_df = bear_df.filter(pl.col("fwd_ret_5d") < GENERAL_UPPER)
    down_df = bear_df.filter(pl.col("fwd_ret_5d") <= DOWN_THRESHOLD)

    log(f"  原始强势股 (T+5d>=8%): {len(strong_original):,} 行 ({len(strong_original)/len(bear_df)*100:.2f}%)")
    log(f"  真正启动型强势股 (T+5d>=8% AND pre_ret_5d<3%): {len(strong_true):,} 行 ({len(strong_true)/len(bear_df)*100:.2f}%)")
    log(f"  一般股票 (T+5d<0): {len(general_df):,} 行 ({len(general_df)/len(bear_df)*100:.2f}%)")
    log(f"  下跌股 (T+5d<=-5%): {len(down_df):,} 行 ({len(down_df)/len(bear_df)*100:.2f}%)")

    # 对比: 原始 vs 真正启动型 在 T-5 到 T 的涨幅分布
    log(f"\n  对比 原始强势股 vs 真正启动型 在 T-5 到 T 的涨幅分布:")
    orig_pre = strong_original["pre_ret_5d"].to_numpy()
    true_pre = strong_true["pre_ret_5d"].to_numpy()
    log(f"    原始强势股 pre_ret_5d: mean={np.mean(orig_pre)*100:.2f}%, median={np.median(orig_pre)*100:.2f}%, std={np.std(orig_pre)*100:.2f}%")
    log(f"    真正启动型 pre_ret_5d: mean={np.mean(true_pre)*100:.2f}%, median={np.median(true_pre)*100:.2f}%, std={np.std(true_pre)*100:.2f}%")
    log(f"    一般股票 pre_ret_5d:    mean={np.mean(general_df['pre_ret_5d'].to_numpy())*100:.2f}%, median={np.median(general_df['pre_ret_5d'].to_numpy())*100:.2f}%")

    # Step 5: 构建 offset 因子表
    log(f"\n[Step 5] 构建 offset 因子表 (T-1, T-3, T-5, T-10, T-15) ...")
    offset_table = build_offset_table(df, ALL_FACTORS)

    def _join_offsets(base_df):
        return base_df.select(["symbol", "date", "fwd_ret_5d", "pre_ret_5d"]).join(
            offset_table, on=["symbol", "date"], how="left"
        )

    strong_true_off = _join_offsets(strong_true)
    strong_original_off = _join_offsets(strong_original)
    general_off = _join_offsets(general_df)
    down_off = _join_offsets(down_df)

    # Step 6: 分析各 horizon (真正启动型 vs 一般股票)
    log(f"\n[Step 6] 分析真正启动型强势股 vs 一般股票 的因子差异 ...")

    lines = []
    lines.append("=" * 100)
    lines.append(" 39 真正的'启动前'信号分析报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append("")
    lines.append("35-38 号失败根因:")
    lines.append("  事后强势股(T+5d>=8%) 包含两类:")
    lines.append("    A. 持续强势型: T-5到T已涨一波, T到T+5d再涨8% (37号发现T-5时动量高位)")
    lines.append("    B. 真正启动型: T-5到T平稳/下跌, T到T+5d才开始大涨 (用户要找的)")
    lines.append("  37号分析的'启动前'因子实际是A类'已涨过'痕迹 → 38号用这些因子选股失败")
    lines.append("")
    lines.append("本脚本改进:")
    lines.append(f"  重新定义事后强势股 = T+5d >= {STRONG_THRESHOLD*100:.0f}% AND T-5到T涨幅 < {PRE_START_MAX_RET*100:.0f}%")
    lines.append("  对比 真正启动型强势股 vs 一般股票 在 T-1/T-3/T-5/T-10/T-15 的因子差异")
    lines.append("")
    lines.append("预期:")
    lines.append("  真正的'启动前'信号应该是: 底部反转/资金潜伏/量价背离, 而非动量高位")
    lines.append("")

    # 样本统计
    lines.append("=" * 100)
    lines.append(" 一、样本统计")
    lines.append("=" * 100)
    lines.append(f"\n  Bear regime 总样本: {len(bear_df):,} 行")
    lines.append(f"  原始强势股 (T+5d>=8%): {len(strong_original):,} 行 ({len(strong_original)/len(bear_df)*100:.2f}%)")
    lines.append(f"  真正启动型强势股 (T+5d>=8% AND pre_ret_5d<3%): {len(strong_true):,} 行 ({len(strong_true)/len(bear_df)*100:.2f}%)")
    lines.append(f"  一般股票 (T+5d<0): {len(general_df):,} 行 ({len(general_df)/len(bear_df)*100:.2f}%)")
    lines.append(f"  下跌股 (T+5d<=-5%): {len(down_df):,} 行 ({len(down_df)/len(bear_df)*100:.2f}%)")
    lines.append("")
    lines.append("  pre_ret_5d (T-5 到 T 涨幅) 分布对比:")
    lines.append(f"    原始强势股:    mean={np.mean(orig_pre)*100:>+7.2f}%, median={np.median(orig_pre)*100:>+7.2f}%, std={np.std(orig_pre)*100:>+7.2f}%")
    lines.append(f"    真正启动型:    mean={np.mean(true_pre)*100:>+7.2f}%, median={np.median(true_pre)*100:>+7.2f}%, std={np.std(true_pre)*100:>+7.2f}%")
    lines.append(f"    一般股票:      mean={np.mean(general_df['pre_ret_5d'].to_numpy())*100:>+7.2f}%, median={np.median(general_df['pre_ret_5d'].to_numpy())*100:>+7.2f}%")
    lines.append(f"    下跌股:        mean={np.mean(down_df['pre_ret_5d'].to_numpy())*100:>+7.2f}%, median={np.median(down_df['pre_ret_5d'].to_numpy())*100:>+7.2f}%")
    lines.append("")

    # 对比 原始强势股 vs 真正启动型 在 T-5 的因子状态
    lines.append("=" * 100)
    lines.append(" 二、原始强势股 vs 真正启动型 vs 一般股票 在 T-5 的因子状态对比 (Top 15 by |真正启动型 - 一般|)")
    lines.append("=" * 100)
    # 计算真正启动型 vs 一般股票 在 T-5 的差异
    true_vs_general_t5 = analyze_horizon(strong_true_off, general_off, ALL_FACTORS, 5)
    # 同时计算原始强势股 vs 一般股票 在 T-5 的差异
    orig_vs_general_t5 = analyze_horizon(strong_original_off, general_off, ALL_FACTORS, 5)

    lines.append(f"\n  {'因子':<14}{'真启动T-5':>14}{'原始T-5':>14}{'一般T-5':>14}{'下跌T-5':>14}{'真-般':>10}{'原-般':>10}{'真-原':>10}")
    lines.append("-" * 110)
    for r in true_vs_general_t5[:20]:
        f = r["factor"]
        col = f"d_{f}_Tm5"
        # 原始强势股均值
        o_vals = strong_original_off[col].drop_nulls().to_numpy()
        o_vals = o_vals[np.isfinite(o_vals)] if len(o_vals) > 0 else o_vals
        o_mean = float(np.mean(o_vals)) if len(o_vals) > 0 else np.nan
        # 下跌股均值
        d_vals = down_off[col].drop_nulls().to_numpy()
        d_vals = d_vals[np.isfinite(d_vals)] if len(d_vals) > 0 else d_vals
        d_mean = float(np.mean(d_vals)) if len(d_vals) > 0 else np.nan
        # 原始 vs 一般的差异
        o_res = next((x for x in orig_vs_general_t5 if x["factor"] == f), None)
        o_diff_std = o_res["diff_std"] if o_res else np.nan
        # 真启动型 - 原始
        d_to = r["strong_mean"] - o_mean if not np.isnan(o_mean) else np.nan
        lines.append(
            f"  d_{f:<12}"
            f"{fmt_val(r['strong_mean'], 12):>14}"
            f"{fmt_val(o_mean, 12):>14}"
            f"{fmt_val(r['general_mean'], 12):>14}"
            f"{fmt_val(d_mean, 12):>14}"
            f"{r['diff_std']:>10.3f}"
            f"{o_diff_std if not np.isnan(o_diff_std) else 0:>10.3f}"
            f"{d_to if not np.isnan(d_to) else 0:>10.3f}"
        )
    lines.append("")

    # 各 horizon 的 top 显著因子 (真正启动型 vs 一般股票)
    horizon_results_true = {}
    for offset in PRE_START_OFFSETS:
        horizon_label = abs(offset)
        results = analyze_horizon(strong_true_off, general_off, ALL_FACTORS, horizon_label)
        horizon_results_true[horizon_label] = results

        lines.append("=" * 100)
        lines.append(f" 三、T-{horizon_label} 因子差异 (真正启动型 vs 一般股票, Top 15)")
        lines.append("=" * 100)
        lines.append(f"\n  {'因子':<14}{'真启动均值':>14}{'一般均值':>14}{'下跌均值':>14}{'差异(真-般)':>14}{'|真-般|std':>12}")
        lines.append("-" * 90)
        for r in results[:15]:
            f = r["factor"]
            col = f"d_{f}_Tm{horizon_label}"
            d_vals = down_off[col].drop_nulls().to_numpy()
            d_vals = d_vals[np.isfinite(d_vals)] if len(d_vals) > 0 else d_vals
            d_mean = float(np.mean(d_vals)) if len(d_vals) > 0 else np.nan
            diff_t_d = r["strong_mean"] - d_mean if not np.isnan(d_mean) else np.nan
            lines.append(
                f"  d_{f:<12}"
                f"{fmt_val(r['strong_mean'], 12):>14}"
                f"{fmt_val(r['general_mean'], 12):>14}"
                f"{fmt_val(d_mean, 12):>14}"
                f"{fmt_val(diff_t_d, 12):>14}"
                f"{r['abs_diff_std']:>12.4f}"
            )
        lines.append("")

    # 跨 horizon 对比 (真正启动型 vs 一般股票)
    lines.append("=" * 100)
    lines.append(" 四、跨 horizon 对比 — 真正启动型强势股在各时间点的因子差异演变 (Top 20)")
    lines.append("=" * 100)
    lines.append(f"\n  {'因子':<14}{'T-1':>10}{'T-3':>10}{'T-5':>10}{'T-10':>10}{'T-15':>10}   {'最强时刻':<10}{'最强值':>10}")
    lines.append("-" * 100)
    # 按 T-5 排序
    all_factor_evolutions = []
    for f in ALL_FACTORS:
        evo = {"factor": f}
        for offset in PRE_START_OFFSETS:
            horizon_label = abs(offset)
            res = next((r for r in horizon_results_true[horizon_label] if r["factor"] == f), None)
            evo[f"Tm{horizon_label}"] = res["diff_std"] if res else 0.0
            evo[f"Tm{horizon_label}_abs"] = res["abs_diff_std"] if res else 0.0
        all_factor_evolutions.append(evo)

    all_factor_evolutions.sort(key=lambda x: x.get("Tm5_abs", 0), reverse=True)
    for evo in all_factor_evolutions[:20]:
        # 找最强时刻
        horizons = [("T-1", evo.get("Tm1", 0)), ("T-3", evo.get("Tm3", 0)),
                    ("T-5", evo.get("Tm5", 0)), ("T-10", evo.get("Tm10", 0)),
                    ("T-15", evo.get("Tm15", 0))]
        strongest = max(horizons, key=lambda x: abs(x[1]))
        lines.append(
            f"  d_{evo['factor']:<12}"
            f"{evo.get('Tm1', 0):>10.3f}"
            f"{evo.get('Tm3', 0):>10.3f}"
            f"{evo.get('Tm5', 0):>10.3f}"
            f"{evo.get('Tm10', 0):>10.3f}"
            f"{evo.get('Tm15', 0):>10.3f}"
            f"   {strongest[0]:<10}{strongest[1]:>10.3f}"
        )
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 五、总结")
    lines.append("=" * 100)
    lines.append("")
    lines.append(f"  1. 重新定义后, 真正启动型强势股 (T+5d>=8% AND pre_ret_5d<3%) 数量: {len(strong_true):,} ({len(strong_true)/len(bear_df)*100:.2f}%)")
    lines.append(f"  2. 对比原始强势股, 真正启动型在 T-5 时 pre_ret_5d 应明显更低 (尚未启动)")
    lines.append(f"  3. 真正启动型 vs 一般股票 的因子差异, 才是真正的'启动前'信号")
    lines.append(f"  4. 下一步: 用这些真正的启动前因子构建评分, 验证 T+5d 收益")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    REPORT_PATH.write_text(text, encoding="utf-8")
    log(f"\n  报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
