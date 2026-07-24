"""32 BearStrong 物种验证 — 从原理出发设计熊市强势股物种

设计原理 (从市场逻辑出发, 不是统计筛选):
  熊市强势股 = 在熊市中持续上涨的股票, 本质是 "强者恒强"
  与 reversal "超跌反弹" 原理相反 (reversal 选弱者转强, BearStrong 选强者恒强)

熊市强势股的 5 大原理特征 → 因子映射:
  1. 抗跌性 (核心): rp_60d > 0 (60日收益为正, 在熊市中逆势上涨)
     - 与 reversal 的 rp_60d <= -5% 完全相反
  2. 趋势独立: close > ma20 > ma60 (均线多头排列, 独立于大盘)
     - 与 reversal 的 bear_align (close < ma20 < ma60) 完全相反
  3. 相对强度: rsi1 >= rolling p90 (RSI1 跨期高位, 持续跑赢市场)
     - 与 reversal 的 rsi1_extreme_high 共振事件相似, 但作为主信号
  4. 资金流入: jzd 上升 (主力资金持续流入, 真金白银推动)
     - 与 reversal 的 jzd_trend_dn (主力出货减弱) 相反
  5. 量能配合: vol > mavol5 (放量上涨, 量价齐升)

BearStrong 硬过滤 (5 项全部满足, 宁缺毋滥):
  1. market regime = bear (仅在熊市中选股)
  2. close > ma20 > ma60 (均线多头排列)
  3. rp_60d > 0 (60日抗跌/上涨)
  4. rsi1 >= rolling p90 (相对强度高位)
  5. jzd diff > 0 (资金流入)

BearStrong 评分公式 (各项权重反映原理重要性):
  score = 2.0 * rp_60d              # 抗跌性 (核心, 权重最大)
        + 1.5 * rsi1_zscore          # 相对强度 (第二重要)
        + 1.0 * rp_5d                # 近期动能
        + 1.0 * jzd_delta_norm       # 资金流入
        + 0.5 * vol_ratio_norm       # 量能配合
        + 0.5 * adx_norm             # 趋势强度 (ADX)

对比基线:
  - reversal (V6d): 超跌反弹物种, 原理相反
  - vtype: 极端超卖信号, 原理相反
  - cross_mp: 趋势+突破, 原理相似但在 bear regime 失效
  - random: 随机基准
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from collections import defaultdict
from datetime import date, timedelta

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "32_bear_strong_report.txt"
BEAR_STRONG_PARQUET = OUTPUT_DIR / "32_bear_strong_top20.parquet"

SPECIES_FILES = {
    "v8":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
    "v4":        PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
    "v2":        PROJECT_ROOT / "sandbox" / "experiments" / "acos21_mp_top20.parquet",
    "vanguard":  PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet",
    "vtype":     PROJECT_ROOT / "sandbox" / "experiments" / "vtype_top20.parquet",
    "reversal":  PROJECT_ROOT / "sandbox" / "experiments" / "reversal_top20.parquet",
    "cross_mp":  PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet",
}

FORWARD_DAYS = 5
TOP_N = 20
WARMUP_DAYS = 200
ROLL_WINDOW = 120  # rolling 分位窗口
Z_P90 = 1.282
Z_P10 = -1.282

# BearStrong 硬过滤阈值
RP_60D_MIN = 0.0    # 60日收益 > 0 (抗跌)
RSI1_HIGH_PCT = 90  # RSI1 >= rolling p90 (相对强度高位)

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
    """加载 CS 因子, 返回 df[symbol, date, d_<factor>...]"""
    warmup_start = start_date - timedelta(days=WARMUP_DAYS)
    files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    cs = pl.read_parquet(files, columns=["symbol", "date"] + factors)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in factors})
    return cs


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


def compute_market_features(raw):
    """计算 market regime (与 smart_gated_species 一致, 无前视)"""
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


def load_species_top20():
    out = {}
    for name, path in SPECIES_FILES.items():
        if not path.exists():
            continue
        df = pl.read_parquet(str(path))
        if "date" not in df.columns or "symbol" not in df.columns or "rank" not in df.columns:
            continue
        df = df.select(["date", "symbol", "rank"])
        df = df.unique(subset=["date", "symbol"])
        out[name] = df
    return out


# ============== BearStrong 物种实现 ==============

def compute_bear_strong_features(df):
    """计算 BearStrong 物种所需的全部特征

    输入: df[symbol, date, close, volume, d_rsi1, d_jzd, d_adx, d_mavol5]
    输出: 添加列
      _ma20, _ma60: 均线
      _rp_5d, _rp_60d: 5日/60日收益
      _p90_rsi1: rsi1 rolling p90 (相对强度阈值)
      _delta_jzd: jzd 日 diff (资金流入方向)
      _vol_ratio: vol / mavol5 (量能比)
      _bear_strong_align: close > ma20 > ma60 (多头排列)
    """
    # 均线 + 收益
    df = df.with_columns([
        pl.col("close").rolling_mean(20).over("symbol").alias("_ma20"),
        pl.col("close").rolling_mean(60).over("symbol").alias("_ma60"),
        (pl.col("close") / pl.col("close").shift(5).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_5d"),
        (pl.col("close") / pl.col("close").shift(60).over("symbol") - 1.0).cast(pl.Float32).alias("_rp_60d"),
    ])

    # rsi1 rolling p90 (相对强度阈值)
    c = pl.col("d_rsi1")
    rm = c.rolling_mean(ROLL_WINDOW).over("symbol")
    rs = c.rolling_std(ROLL_WINDOW).over("symbol")
    df = df.with_columns((rm + Z_P90 * rs).cast(pl.Float32).alias("_p90_rsi1"))

    # jzd diff (资金流入: jzd 上升 = 主力资金流入)
    df = df.with_columns(
        pl.col("d_jzd").diff().over("symbol").cast(pl.Float32).alias("_delta_jzd")
    )

    # vol ratio (量能比: vol / mavol5)
    df = df.with_columns(
        (pl.col("volume") / pl.col("d_mavol5").replace(0, None)).cast(pl.Float32).alias("_vol_ratio")
    )

    # 多头排列 (趋势独立)
    df = df.with_columns(
        ((pl.col("close") > pl.col("_ma20"))
         & (pl.col("_ma20") > pl.col("_ma60"))
         & pl.col("_ma20").is_not_null()
         & pl.col("_ma60").is_not_null()).alias("_bear_strong_align")
    )

    return df


def compute_bear_strong_scores(df, target_dates):
    """计算 BearStrong 物种评分

    硬过滤 (5 项全部满足):
      1. (外部) market regime = bear
      2. bear_strong_align: close > ma20 > ma60
      3. rp_60d > 0 (60日抗跌)
      4. rsi1 >= rolling p90 (相对强度高位)
      5. jzd diff > 0 (资金流入)

    评分公式 (各项权重反映原理重要性):
      score = 2.0 * rp_60d              # 抗跌性 (核心)
            + 1.5 * rsi1_zscore          # 相对强度
            + 1.0 * rp_5d                # 近期动能
            + 1.0 * jzd_delta_norm       # 资金流入
            + 0.5 * vol_ratio_norm       # 量能配合
            + 0.5 * adx_norm             # 趋势强度
    """
    df = df.filter(pl.col("date").is_in(list(set(target_dates))))
    if df.is_empty():
        return pl.DataFrame()

    # 硬过滤
    df = df.filter(
        pl.col("_bear_strong_align")
        & (pl.col("_rp_60d") > RP_60D_MIN)
        & (pl.col("d_rsi1") >= pl.col("_p90_rsi1"))
        & (pl.col("_delta_jzd") > 0)
        & pl.col("d_rsi1").is_not_null()
        & pl.col("_p90_rsi1").is_not_null()
        & pl.col("_rp_60d").is_not_null()
        & pl.col("_delta_jzd").is_not_null()
    )
    if df.is_empty():
        return pl.DataFrame()

    # 截面标准化 (按 date 分组 zscore)
    df = df.with_columns([
        ((pl.col("_rp_60d") - pl.col("_rp_60d").mean().over("date"))
         / pl.col("_rp_60d").std().over("date").replace(0, None)).cast(pl.Float32).alias("_rp_60d_z"),
        ((pl.col("d_rsi1") - pl.col("d_rsi1").mean().over("date"))
         / pl.col("d_rsi1").std().over("date").replace(0, None)).cast(pl.Float32).alias("_rsi1_z"),
        ((pl.col("_rp_5d") - pl.col("_rp_5d").mean().over("date"))
         / pl.col("_rp_5d").std().over("date").replace(0, None)).cast(pl.Float32).alias("_rp_5d_z"),
        ((pl.col("_delta_jzd") - pl.col("_delta_jzd").mean().over("date"))
         / pl.col("_delta_jzd").std().over("date").replace(0, None)).cast(pl.Float32).alias("_jzd_z"),
        ((pl.col("_vol_ratio") - pl.col("_vol_ratio").mean().over("date"))
         / pl.col("_vol_ratio").std().over("date").replace(0, None)).cast(pl.Float32).alias("_vol_z"),
        ((pl.col("d_adx") - pl.col("d_adx").mean().over("date"))
         / pl.col("d_adx").std().over("date").replace(0, None)).cast(pl.Float32).alias("_adx_z"),
    ])

    # 评分公式
    df = df.with_columns(
        (
            2.0 * pl.col("_rp_60d_z").fill_null(0.0)
            + 1.5 * pl.col("_rsi1_z").fill_null(0.0)
            + 1.0 * pl.col("_rp_5d_z").fill_null(0.0)
            + 1.0 * pl.col("_jzd_z").fill_null(0.0)
            + 0.5 * pl.col("_vol_z").fill_null(0.0)
            + 0.5 * pl.col("_adx_z").fill_null(0.0)
        ).cast(pl.Float32).alias("final_score")
    )

    # 按 (date, final_score) 排序, 每日 top20
    df = df.sort(["date", "final_score"], descending=[False, True])
    df = df.group_by("date", maintain_order=True).head(TOP_N)

    return df.select(["date", "symbol", "final_score"])


def stats_block(df, label):
    s = df["fwd_ret_5d"].drop_nulls()
    if len(s) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan}
    s_arr = s.to_numpy()
    s_filtered = s_arr[np.isfinite(s_arr)]
    if len(s_filtered) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan}
    return {
        "label": label,
        "n": len(s_filtered),
        "mean": float(np.mean(s_filtered)),
        "median": float(np.median(s_filtered)),
        "win_rate": float((s_filtered > 0).mean()),
        "big_up": float((s_filtered > 0.05).mean()),
        "big_dn": float((s_filtered < -0.05).mean()),
    }


def fmt_pct(x, w=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    return f"{x*100:>{w}.2f}%"


def main():
    log("=" * 100)
    log(" 32 BearStrong 物种验证 — 从原理出发设计熊市强势股物种")
    log("=" * 100)
    log("")
    log("设计原理 (从市场逻辑出发, 不是统计筛选):")
    log("  熊市强势股 = '强者恒强', 与 reversal '超跌反弹' 原理相反")
    log("")
    log("  5 大原理特征 → 因子映射:")
    log("    1. 抗跌性 (核心): rp_60d > 0 (vs reversal rp_60d <= -5%)")
    log("    2. 趋势独立: close > ma20 > ma60 (vs reversal bear_align)")
    log("    3. 相对强度: rsi1 >= rolling p90 (与 reversal rsi1_eh 共振相似但作主信号)")
    log("    4. 资金流入: jzd diff > 0 (vs reversal jzd_trend_dn 出货减弱)")
    log("    5. 量能配合: vol > mavol5 (放量上涨)")
    log("")
    log("  硬过滤 (5 项全部满足, 宁缺毋滥):")
    log("    bear regime + 多头排列 + rp_60d>0 + rsi1>=p90 + jzd流入")
    log("")
    log("  评分公式 (各项权重反映原理重要性):")
    log("    score = 2.0*rp_60d_z + 1.5*rsi1_z + 1.0*rp_5d_z + 1.0*jzd_z + 0.5*vol_z + 0.5*adx_z")
    log("")

    # Step 1: 加载子物种 top20 (用于对比)
    log("[Step 1] 加载子物种 top20 ...")
    species_data = load_species_top20()
    for name, df in species_data.items():
        log(f"  ✓ {name}: {len(df):,} 行, {df['date'].n_unique()} 天")

    # Step 2: 确定 bear regime 日期范围
    all_dates = set()
    for df in species_data.values():
        for d in df["date"].unique().to_list():
            all_dates.add(d)
    min_date = min(all_dates)
    max_date = max(all_dates)
    log(f"\n[Step 2] 日期范围: {min_date} ~ {max_date}")

    # Step 3: 加载 raw close + 计算 market regime + forward return
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)
    log(f"\n[Step 3] 加载 raw close [{raw_start} ~ {raw_end}] ...")
    raw = load_raw_close(raw_start, raw_end)
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)
    log(f"  regime 分布:")
    regime_counts = regime_df.group_by("regime").len().sort("len", descending=True)
    for row in regime_counts.iter_rows(named=True):
        log(f"    {row['regime']:<10} {row['len']:>6} 天 ({row['len']/len(regime_df)*100:.1f}%)")

    # Step 4: 加载 CS 因子 (rsi1, jzd, adx, mavol5)
    log(f"\n[Step 4] 加载 CS 因子 (rsi1, jzd, adx, mavol5) ...")
    cs_factors = ["rsi1", "jzd", "adx", "mavol5"]
    cs = load_cs_factors(min_date, max_date, cs_factors)
    log(f"  CS 行数: {len(cs):,}")

    # Step 5: 合并 raw + cs
    log(f"\n[Step 5] 合并 raw + cs ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(cs, on=["symbol", "date"], how="inner")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    log(f"  合并后行数: {len(df):,}")
    del raw, cs
    import gc
    gc.collect()

    # Step 6: 计算 BearStrong 特征
    log(f"\n[Step 6] 计算 BearStrong 特征 ...")
    df = compute_bear_strong_features(df)

    # Step 7: 仅在 bear regime 日期选股
    bear_dates = regime_df.filter(pl.col("regime") == "bear")["date"].to_list()
    log(f"\n[Step 7] Bear regime 日期数: {len(bear_dates)}")
    log(f"  BearStrong 选股 (仅在 bear regime 中) ...")

    bear_strong_scores = compute_bear_strong_scores(df, bear_dates)
    if bear_strong_scores.is_empty():
        log("  ✗ BearStrong 无候选 (硬过滤过严)")
        # 报告并退出
        return
    log(f"  ✓ BearStrong 候选: {len(bear_strong_scores):,} 行, {bear_strong_scores['date'].n_unique()} 天")

    # 保存 parquet
    bear_strong_scores.write_parquet(str(BEAR_STRONG_PARQUET))
    log(f"  已保存: {BEAR_STRONG_PARQUET}")

    # Step 8: 关联 forward return + regime
    log(f"\n[Step 8] 关联 forward return + regime ...")
    bs_with_ret = bear_strong_scores.join(
        fwd.select(["date", "symbol", "fwd_ret_5d"]),
        on=["date", "symbol"], how="left"
    ).join(
        regime_df.select(["date", "regime", "market_ret_5d"]),
        on="date", how="left"
    )

    # 各物种在 bear regime 的表现
    species_with_ret = {}
    for name, df_sp in species_data.items():
        joined = df_sp.join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        ).join(
            regime_df.select(["date", "regime"]),
            on="date", how="left"
        )
        species_with_ret[name] = joined

    # Step 9: 计算随机 baseline (bear regime)
    log(f"\n[Step 9] 计算随机 baseline (bear regime) ...")
    rng = np.random.default_rng(42)
    fwd_bear = fwd.join(
        regime_df.filter(pl.col("regime") == "bear").select(["date"]),
        on="date", how="inner"
    )
    rng_rows = []
    for d, group in fwd_bear.to_pandas().groupby("date"):
        if len(group) <= TOP_N:
            picked = group
        else:
            picked = group.sample(n=TOP_N, random_state=int(rng.integers(0, 2**31 - 1)))
        for _, row in picked.iterrows():
            rng_rows.append({"date": d, "fwd_ret_5d": row["fwd_ret_5d"]})
    random_bear = pl.DataFrame(rng_rows) if rng_rows else pl.DataFrame()
    log(f"  random bear baseline: {len(random_bear)} 行")

    # Step 10: 生成报告
    log(f"\n[Step 10] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 32 BearStrong 物种验证报告 — 从原理出发设计熊市强势股物种")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"Bear regime 日期数: {len(bear_dates)}")
    lines.append("")

    lines.append("设计原理 (从市场逻辑出发, 不是统计筛选):")
    lines.append("  熊市强势股 = '强者恒强', 与 reversal '超跌反弹' 原理相反")
    lines.append("")
    lines.append("  5 大原理特征 → 因子映射:")
    lines.append("    1. 抗跌性 (核心): rp_60d > 0 (vs reversal rp_60d <= -5%)")
    lines.append("    2. 趋势独立: close > ma20 > ma60 (vs reversal bear_align)")
    lines.append("    3. 相对强度: rsi1 >= rolling p90 (与 reversal rsi1_eh 相似但作主信号)")
    lines.append("    4. 资金流入: jzd diff > 0 (vs reversal jzd_trend_dn 出货减弱)")
    lines.append("    5. 量能配合: vol > mavol5 (放量上涨)")
    lines.append("")
    lines.append("  硬过滤 (5 项全部满足, 宁缺毋滥):")
    lines.append("    bear regime + 多头排列 + rp_60d>0 + rsi1>=p90 + jzd流入")
    lines.append("")
    lines.append("  评分公式 (各项权重反映原理重要性):")
    lines.append("    score = 2.0*rp_60d_z + 1.5*rsi1_z + 1.0*rp_5d_z + 1.0*jzd_z + 0.5*vol_z + 0.5*adx_z")
    lines.append("")

    # 整体对比 (bear regime)
    lines.append("=" * 100)
    lines.append(" 一、Bear Regime 整体 T+5d 收益对比 (BearStrong vs 各物种 vs 随机)")
    lines.append("=" * 100)
    lines.append(f"{'source':<20}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 80)
    sources = [("random_bear", random_bear),
               ("BearStrong", bs_with_ret)] + \
              [(name, species_with_ret[name].filter(pl.col("regime") == "bear"))
               for name in species_data.keys()]
    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<20}{st['n']:>10,}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # BearStrong vs reversal 在 bear regime 详细对比
    lines.append("=" * 100)
    lines.append(" 二、BearStrong vs Reversal 在 Bear Regime 详细对比 (原理相反的两个物种)")
    lines.append("=" * 100)
    bs_st = stats_block(bs_with_ret, "BearStrong")
    rev_st = stats_block(species_with_ret["reversal"].filter(pl.col("regime") == "bear"), "reversal")
    rnd_st = stats_block(random_bear, "random")
    lines.append(f"\n  {'指标':<15}{'BearStrong':>15}{'Reversal':>15}{'Random':>15}{'BS-R':>12}{'BS-Rev':>12}")
    lines.append("-" * 90)
    for metric, key in [("n", "n"), ("mean", "mean"), ("median", "median"),
                         ("win_rate", "win_rate"), ("big_up", "big_up"), ("big_dn", "big_dn")]:
        if metric == "n":
            lines.append(f"  {metric:<15}{bs_st[key]:>15,}{rev_st[key]:>15,}{rnd_st[key]:>15,}{'':>12}{'':>12}")
        else:
            d_bs_r = bs_st[key] - rnd_st[key] if not (np.isnan(bs_st[key]) or np.isnan(rnd_st[key])) else np.nan
            d_bs_rev = bs_st[key] - rev_st[key] if not (np.isnan(bs_st[key]) or np.isnan(rev_st[key])) else np.nan
            lines.append(
                f"  {metric:<15}"
                f"{fmt_pct(bs_st[key], 13):>15}"
                f"{fmt_pct(rev_st[key], 13):>15}"
                f"{fmt_pct(rnd_st[key], 13):>15}"
                f"{fmt_pct(d_bs_r, 10):>12}"
                f"{fmt_pct(d_bs_rev, 10):>12}"
            )
    lines.append("")

    # 原理对比表
    lines.append("=" * 100)
    lines.append(" 三、原理对比表")
    lines.append("=" * 100)
    lines.append(f"\n  {'维度':<25}{'BearStrong':<30}{'Reversal':<30}")
    lines.append("-" * 85)
    lines.append(f"  {'选股原理':<25}{'强者恒强':<30}{'超跌反弹':<30}")
    lines.append(f"  {'目标股票':<25}{'熊市中持续上涨':<30}{'前期超跌+开始反弹':<30}")
    lines.append(f"  {'rp_60d 要求':<25}{'> 0 (抗跌)':<30}{'<= -5% (超跌)':<30}")
    lines.append(f"  {'均线要求':<25}{'close > ma20 > ma60':<30}{'close < ma20 < ma60':<30}")
    lines.append(f"  {'RSI1 信号':<25}{'>= rolling p90 (持续强)':<30}{'>= rolling p90 (反弹转强)':<30}")
    lines.append(f"  {'JZD 信号':<25}{'diff > 0 (资金流入)':<30}{'diff < 0 (出货减弱)':<30}")
    lines.append(f"  {'Vol 信号':<25}{'vol > mavol5 (放量)':<30}{'(无)':<30}")
    lines.append(f"  {'市场环境':<25}{'bear regime':<30}{'bear/panic regime':<30}")
    lines.append(f"  {'候选数预期':<25}{'稀疏 (高质量)':<30}{'稀疏 (高质量)':<30}")
    lines.append("")

    # BearStrong 在不同 bear 月份的表现
    lines.append("=" * 100)
    lines.append(" 四、BearStrong 在历史 bear 月份的表现")
    lines.append("=" * 100)
    bs_monthly = bs_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("bs_mean"),
        pl.col("fwd_ret_5d").count().alias("bs_n"),
    ).sort("ym")
    rev_monthly = species_with_ret["reversal"].filter(pl.col("regime") == "bear").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym")
    ).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rev_mean"),
        pl.col("fwd_ret_5d").count().alias("rev_n"),
    ).sort("ym")
    rnd_monthly = random_bear.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rnd_mean"),
    ).sort("ym")
    monthly = bs_monthly.join(rev_monthly, on="ym", how="outer", suffix="_rev").join(rnd_monthly, on="ym", how="outer", suffix="_rnd").sort("ym")
    lines.append(f"\n  {'月份':<10}{'BearStrong':>15}{'Reversal':>15}{'Random':>15}{'BS-R':>12}{'BS-Rev':>12}")
    lines.append("-" * 80)
    for row in monthly.iter_rows(named=True):
        ym = row["ym"] if row["ym"] is not None else (row.get("ym_rev") or row.get("ym_rnd") or "?")
        bs_m = row.get("bs_mean")
        rev_m = row.get("rev_mean")
        rnd_m = row.get("rnd_mean")
        bs_n = row.get("bs_n") or 0
        rev_n = row.get("rev_n") or 0
        d_bs_r = bs_m - rnd_m if bs_m is not None and rnd_m is not None else np.nan
        d_bs_rev = bs_m - rev_m if bs_m is not None and rev_m is not None else np.nan
        lines.append(
            f"  {ym:<10}"
            f"{fmt_pct(bs_m, 12) + f' ({bs_n})':>15}"
            f"{fmt_pct(rev_m, 12) + f' ({rev_n})':>15}"
            f"{fmt_pct(rnd_m, 13):>15}"
            f"{fmt_pct(d_bs_r, 10):>12}"
            f"{fmt_pct(d_bs_rev, 10):>12}"
        )
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 五、总结")
    lines.append("=" * 100)
    if not np.isnan(bs_st["mean"]):
        delta_bs_r = bs_st["mean"] - rnd_st["mean"] if not np.isnan(rnd_st["mean"]) else np.nan
        delta_bs_rev = bs_st["mean"] - rev_st["mean"] if not np.isnan(rev_st["mean"]) else np.nan
        lines.append(f"\n  BearStrong 整体 (bear regime):")
        lines.append(f"    mean:     {fmt_pct(bs_st['mean'])}  (n={bs_st['n']})")
        lines.append(f"    win_rate: {fmt_pct(bs_st['win_rate'])}")
        lines.append(f"    big_up:   {fmt_pct(bs_st['big_up'])}")
        lines.append(f"    big_dn:   {fmt_pct(bs_st['big_dn'])}")
        lines.append(f"  vs Random:  Δmean = {fmt_pct(delta_bs_r)}")
        lines.append(f"  vs Reversal: Δmean = {fmt_pct(delta_bs_rev)}")
    lines.append("")
    lines.append("  原理性结论:")
    lines.append("    1. BearStrong 基于 '强者恒强' 原理, 在熊市中选持续上涨的强势股")
    lines.append("    2. Reversal 基于 '超跌反弹' 原理, 在熊市中选前期超跌+开始反弹的股票")
    lines.append("    3. 两者原理完全相反, 适用于不同的熊市阶段:")
    lines.append("       - BearStrong: 适合熊市初期/中期 (强势股持续上涨)")
    lines.append("       - Reversal: 适合熊市末期/恐慌期 (超跌股开始反弹)")
    lines.append("    4. 数据验证将证明哪种原理在历史 bear regime 更有效")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    log(f"  BearStrong picks: {BEAR_STRONG_PARQUET}")


if __name__ == "__main__":
    main()
