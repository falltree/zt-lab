"""28 V1 2026-07 日级诊断 + V4 设计 (V1 + 风险开关 + 止损 + bear严格模式)

目的:
  1. 诊断 V1 在 2026-07 每日的 picks 表现, 找出问题根源
  2. 设计 V4 改进方案:
     - V1 配置为底座
     - 加入 market risk-off 开关 (单日大跌立即停手)
     - 加入 per-stock 趋势过滤 (排除下跌趋势股票)
     - bear regime 严格化 (只用 reversal, 不补充其他物种)
     - panic regime 限制 picks 数量 (10 而非 20)

V4 关键改进:
  - 早期信号: market_ret_1d (单日) 比 market_ret_5d (5日) 更早触发
  - 风险开关: market_close < market_ma20 * 0.98 时, 减仓 50%
  - 严格 bear: 不再用 vtype/cross_mp 补充 (它们 bear 跑输 random)
  - 止损: 排除近 5 日已大跌 (>=8%) 的股票
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from collections import defaultdict

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "28_v4_diagnosis_report.txt"
SMART_GATED_V4_PARQUET = OUTPUT_DIR / "28_smart_gated_v4_top20.parquet"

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

# V4 配置: V1 严格化版本
SMART_GATED_V4_CONFIG = {
    "bull":     {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"], "max_picks": 20},
    "sideways": {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"], "max_picks": 20},
    "bear":     {"primary": ["reversal"], "secondary": [], "max_picks": 10},  # 严格 bear, 只用 reversal, 最多 10 只
    "panic":    {"primary": ["reversal"], "secondary": ["vtype"], "max_picks": 10},  # 严格 panic, 最多 10 只
}

# 风险开关: 单日大跌或破位
RISK_OFF_THRESHOLD_1D = -0.015  # 单日市场跌幅 > 1.5% 触发风险开关
RISK_OFF_BREAK_MA = 0.98  # market_close < market_ma20 * 0.98 触发减仓
RISK_OFF_REDUCE_RATIO = 0.5  # 风险开关触发时, 减仓 50%

# 个股趋势过滤: 排除近 5 日已大跌的股票
STOCK_DROP_THRESHOLD = -0.08  # 近 5 日跌幅 > 8% 的股票排除


def log(msg):
    print(msg)


def load_species_top20():
    out = {}
    for name, path in SPECIES_FILES.items():
        if not path.exists():
            continue
        df = pl.read_parquet(str(path))
        cols = df.columns
        if "date" not in cols or "symbol" not in cols or "rank" not in cols:
            continue
        df = df.select(["date", "symbol", "rank"])
        df = df.unique(subset=["date", "symbol"])
        out[name] = df
    return out


def load_raw_close(start_date, end_date):
    files = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        f = RAW_DAILY_DIR / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    if not files:
        return pl.DataFrame()
    raw = pl.read_parquet(files, columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    raw = raw.sort(["symbol", "date"]).unique(subset=["symbol", "date"])
    return raw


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
    """计算市场级别的特征: regime + ret_1d + ma5 + ma20 + close/ma20"""
    daily = raw.group_by("date", maintain_order=True).agg(
        pl.col("close").median().alias("market_close"),
    )
    daily = daily.sort("date")
    daily = daily.with_columns([
        pl.col("market_close").rolling_mean(5).alias("market_ma5"),
        pl.col("market_close").rolling_mean(20).alias("market_ma20"),
        pl.col("market_close").rolling_mean(60).alias("market_ma60"),
    ])
    daily = daily.with_columns([
        (pl.col("market_close") / pl.col("market_close").shift(5) - 1.0)
        .cast(pl.Float32).alias("market_ret_5d"),
        (pl.col("market_close") / pl.col("market_close").shift(1) - 1.0)
        .cast(pl.Float32).alias("market_ret_1d"),
        (pl.col("market_close") / pl.col("market_ma20") - 1.0)
        .cast(pl.Float32).alias("market_close_vs_ma20"),
    ])

    def _classify(ma20, ma60, ret5d):
        if ma60 is None or ma20 is None or ret5d is None:
            return None
        if np.isnan(ret5d):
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
    return daily.select(["date", "market_close", "market_ma5", "market_ma20",
                          "market_ma60", "market_ret_1d", "market_ret_5d",
                          "market_close_vs_ma20", "regime"])


def compute_stock_features(raw):
    """计算个股级别的特征: 5日收益率 (用于趋势过滤)"""
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        (pl.col("close") / pl.col("close").shift(5) - 1.0)
        .cast(pl.Float32).over("symbol").alias("stock_ret_5d")
    )
    return raw.select(["date", "symbol", "close", "stock_ret_5d"])


def build_smart_gated_picks_v4(species_data, regime_df, stock_features):
    """V4 构建: V1 配置 + 风险开关 + 个股趋势过滤 + bear严格化"""
    log("\n  构建 Smart-Gated V4 picks (V1 + 风险开关 + 趋势过滤 + bear严格化) ...")
    date_to_species_picks = defaultdict(dict)
    for name, df in species_data.items():
        for (d, group) in df.group_by("date", maintain_order=True):
            d_key = d[0] if isinstance(d, tuple) else d
            picks = group.sort("rank").select(["symbol", "rank"]).to_dicts()
            date_to_species_picks[d_key][name] = picks

    regime_map = {row["date"]: row for row in regime_df.select([
        "date", "regime", "market_ret_1d", "market_close_vs_ma20"
    ]).iter_rows(named=True)}

    stock_feat_map = {}  # date -> {symbol: stock_ret_5d}
    for row in stock_features.select(["date", "symbol", "stock_ret_5d"]).iter_rows(named=True):
        d = row["date"]
        if d not in stock_feat_map:
            stock_feat_map[d] = {}
        stock_feat_map[d][row["symbol"]] = row["stock_ret_5d"]

    smart_picks_rows = []
    n_days = 0
    n_no_picks = 0
    n_risk_off_days = 0
    n_filter_excluded = 0
    risk_off_dates = []

    for d in sorted(date_to_species_picks.keys()):
        if d not in regime_map:
            continue
        regime_info = regime_map[d]
        regime = regime_info["regime"]
        config = SMART_GATED_V4_CONFIG.get(regime, SMART_GATED_V4_CONFIG["sideways"])
        primary_species = config["primary"]
        secondary_species = config["secondary"]
        max_picks = config["max_picks"]
        day_picks = date_to_species_picks[d]

        # 检查风险开关
        ret_1d = regime_info["market_ret_1d"]
        close_vs_ma20 = regime_info["market_close_vs_ma20"]
        risk_off = False
        if ret_1d is not None and not np.isnan(ret_1d) and ret_1d < RISK_OFF_THRESHOLD_1D:
            risk_off = True
        if close_vs_ma20 is not None and not np.isnan(close_vs_ma20) and close_vs_ma20 < (RISK_OFF_BREAK_MA - 1.0):
            risk_off = True

        if risk_off:
            n_risk_off_days += 1
            risk_off_dates.append((d, regime, ret_1d, close_vs_ma20))
            # 风险开关触发: 减仓 50%
            effective_max_picks = max(1, int(max_picks * RISK_OFF_REDUCE_RATIO))
        else:
            effective_max_picks = max_picks

        # 收集候选 picks (按 species 优先级 + rank)
        # primary 物种全部纳入 (按 rank 排序), 不足时从 secondary 补充
        candidate_picks = []  # [(symbol, source, rank, priority)]
        seen_symbols = set()

        # primary 物种
        for sp in primary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] in seen_symbols:
                    continue
                candidate_picks.append((pick["symbol"], sp, pick["rank"], 0))  # priority=0 (primary)
                seen_symbols.add(pick["symbol"])

        # secondary 物种补充
        for sp in secondary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] in seen_symbols:
                    continue
                candidate_picks.append((pick["symbol"], sp, pick["rank"], 1))  # priority=1 (secondary)
                seen_symbols.add(pick["symbol"])

        # 个股趋势过滤: 排除近 5 日大跌的股票
        stock_feats_d = stock_feat_map.get(d, {})
        filtered_candidates = []
        for sym, sp, rank, prio in candidate_picks:
            stock_ret = stock_feats_d.get(sym)
            if stock_ret is not None and not np.isnan(stock_ret):
                if stock_ret < STOCK_DROP_THRESHOLD:
                    n_filter_excluded += 1
                    continue
            filtered_candidates.append((sym, sp, rank, prio))

        # 排序: 先按 priority, 再按 rank
        filtered_candidates.sort(key=lambda x: (x[3], x[2]))

        # 截断至 effective_max_picks
        final_picks = filtered_candidates[:effective_max_picks]
        n_days += 1

        for i, (sym, sp, rank, prio) in enumerate(final_picks):
            smart_picks_rows.append({
                "date": d,
                "symbol": sym,
                "source": sp,
                "rank": i + 1,
                "primary_priority": prio,
                "risk_off": risk_off,
                "max_picks": effective_max_picks,
                "species_id": "SP_SMART_GATED_V4",
            })

    smart_df = pl.DataFrame(smart_picks_rows) if smart_picks_rows else pl.DataFrame()
    if not smart_df.is_empty():
        log(f"    V4 picks: {len(smart_df):,} 行, {n_days} 天")
        log(f"    风险开关触发天数: {n_risk_off_days}")
        log(f"    个股趋势过滤排除数: {n_filter_excluded}")
        log(f"    物种分布:")
        sp_counts = smart_df.group_by("source").len().sort("len", descending=True)
        for row in sp_counts.iter_rows(named=True):
            log(f"      {row['source']:<10} {row['len']:>8,} ({row['len']/len(smart_df)*100:.1f}%)")
    return smart_df, risk_off_dates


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
    log(" 28 V1 2026-07 日级诊断 + V4 设计")
    log("=" * 100)
    log("\nV4 配置 (V1 严格化):")
    for regime, cfg in SMART_GATED_V4_CONFIG.items():
        log(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}  max_picks={cfg['max_picks']}")
    log(f"\n  风险开关: market_ret_1d < {RISK_OFF_THRESHOLD_1D*100:.1f}% OR market_close < market_ma20 * {RISK_OFF_BREAK_MA}")
    log(f"  风险开关触发: 减仓至 {RISK_OFF_REDUCE_RATIO*100:.0f}%")
    log(f"  个股趋势过滤: 排除近 5 日跌幅 > {STOCK_DROP_THRESHOLD*100:.0f}% 的股票")

    log("\n[Step 1] 加载7物种 top20 picks ...")
    species_data = load_species_top20()
    for name, df in species_data.items():
        log(f"  ✓ {name}: {len(df):,} 行, {df['date'].n_unique()} 天")

    all_dates = set()
    for df in species_data.values():
        for d in df["date"].unique().to_list():
            all_dates.add(d)
    min_date = min(all_dates)
    max_date = max(all_dates)
    from datetime import timedelta
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)
    log(f"\n[Step 2] 加载 raw close [{raw_start} ~ {raw_end}] ...")
    raw = load_raw_close(raw_start, raw_end)

    log("\n[Step 3] 计算 forward return + market features + stock features ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)
    stock_feats = compute_stock_features(raw)

    log("\n[Step 4] 构建 V4 picks ...")
    smart_df, risk_off_dates = build_smart_gated_picks_v4(species_data, regime_df, stock_feats)
    if smart_df.is_empty():
        return

    log("\n[Step 5] 关联 forward return + regime ...")
    smart_with_ret = smart_df.join(
        fwd.select(["date", "symbol", "fwd_ret_5d"]),
        on=["date", "symbol"], how="left"
    ).join(
        regime_df.select(["date", "regime", "market_ret_5d"]),
        on="date", how="left"
    )

    species_with_ret = {}
    for name, df in species_data.items():
        joined = df.join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        ).join(
            regime_df.select(["date", "regime", "market_ret_5d"]),
            on="date", how="left"
        )
        species_with_ret[name] = joined

    # 随机 baseline
    log("\n[Step 6] 计算随机 baseline ...")
    rng = np.random.default_rng(42)
    fwd_with_regime = fwd.join(regime_df.select(["date", "regime"]), on="date", how="inner")
    fwd_pd = fwd_with_regime.select(["date", "symbol", "regime", "fwd_ret_5d"]).to_pandas()
    fwd_pd = fwd_pd.dropna(subset=["fwd_ret_5d"])
    rng_rows = []
    for d, group in fwd_pd.groupby("date"):
        if len(group) <= TOP_N:
            picked = group
        else:
            picked = group.sample(n=TOP_N, random_state=int(rng.integers(0, 2**31 - 1)))
        for _, row in picked.iterrows():
            rng_rows.append({"date": d, "regime": row["regime"], "fwd_ret_5d": row["fwd_ret_5d"]})
    random_baseline = pl.DataFrame(rng_rows)

    # V1 对比
    v1_with_ret = None
    v1_path = OUTPUT_DIR / "25_smart_gated_top20.parquet"
    if v1_path.exists():
        v1_with_ret = pl.read_parquet(str(v1_path)).join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        ).join(
            regime_df.select(["date", "regime", "market_ret_5d"]),
            on="date", how="left"
        )

    # ============= 2026-07 日级诊断 =============
    log("\n[Step 7] 2026-07 日级诊断 (V1) ...")
    v1_july = v1_with_ret.filter(
        (pl.col("date") >= __import__("datetime").date(2026, 7, 1)) &
        (pl.col("date") <= __import__("datetime").date(2026, 7, 31))
    ) if v1_with_ret is not None else None

    v4_july = smart_with_ret.filter(
        (pl.col("date") >= __import__("datetime").date(2026, 7, 1)) &
        (pl.col("date") <= __import__("datetime").date(2026, 7, 31))
    )

    log("\n[Step 8] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 28 V4 (V1 + 风险开关 + 趋势过滤 + bear严格化) 验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append("")
    lines.append("V4 配置:")
    for regime, cfg in SMART_GATED_V4_CONFIG.items():
        lines.append(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}  max_picks={cfg['max_picks']}")
    lines.append(f"  风险开关: market_ret_1d < {RISK_OFF_THRESHOLD_1D*100:.1f}% OR market_close < market_ma20 * {RISK_OFF_BREAK_MA}")
    lines.append(f"  风险开关触发: 减仓至 {RISK_OFF_REDUCE_RATIO*100:.0f}%")
    lines.append(f"  个股趋势过滤: 排除近 5 日跌幅 > {STOCK_DROP_THRESHOLD*100:.0f}% 的股票")
    lines.append("")

    # ===== 1. 2026-07 日级诊断 =====
    lines.append("=" * 100)
    lines.append(" 一、2026-07 日级诊断 (V1 vs V4 vs random)")
    lines.append("=" * 100)
    lines.append(f"\n{'日期':<12}{'regime':<10}{'ret1d':>8}{'V1_n':>6}{'V1_mean':>10}{'V4_n':>6}{'V4_mean':>10}{'R_n':>6}{'R_mean':>10}{'V4_risk':>10}")
    lines.append("-" * 100)

    july_dates = sorted([d for d in regime_df["date"].to_list()
                          if d.year == 2026 and d.month == 7])
    for d in july_dates:
        regime_row = regime_df.filter(pl.col("date") == d)
        if regime_row.is_empty():
            continue
        regime = regime_row["regime"][0]
        ret_1d = regime_row["market_ret_1d"][0]
        risk_off = (ret_1d is not None and not np.isnan(ret_1d) and ret_1d < RISK_OFF_THRESHOLD_1D) or \
                   (regime_row["market_close_vs_ma20"][0] is not None and
                    not np.isnan(regime_row["market_close_vs_ma20"][0]) and
                    regime_row["market_close_vs_ma20"][0] < (RISK_OFF_BREAK_MA - 1.0))

        v1_d = v1_july.filter(pl.col("date") == d) if v1_july is not None else None
        v4_d = v4_july.filter(pl.col("date") == d)
        rb_d = random_baseline.filter(pl.col("date") == d)

        v1_st = stats_block(v1_d, "v1") if v1_d is not None and not v1_d.is_empty() else {"n": 0, "mean": np.nan}
        v4_st = stats_block(v4_d, "v4") if not v4_d.is_empty() else {"n": 0, "mean": np.nan}
        rb_st = stats_block(rb_d, "rb") if not rb_d.is_empty() else {"n": 0, "mean": np.nan}

        risk_str = "RISK_OFF" if risk_off else ""
        lines.append(
            f"{str(d):<12}{regime:<10}"
            f"{fmt_pct(ret_1d):>8}"
            f"{v1_st['n']:>6}{fmt_pct(v1_st['mean']):>10}"
            f"{v4_st['n']:>6}{fmt_pct(v4_st['mean']):>10}"
            f"{rb_st['n']:>6}{fmt_pct(rb_st['mean']):>10}"
            f"{risk_str:>10}"
        )
    lines.append("")

    # ===== 2. 风险开关触发日期 =====
    lines.append("=" * 100)
    lines.append(" 二、风险开关触发的日期")
    lines.append("=" * 100)
    lines.append(f"\n  触发天数: {len(risk_off_dates)}")
    lines.append(f"{'日期':<12}{'regime':<10}{'ret1d':>10}{'close_vs_ma20':>15}")
    lines.append("-" * 50)
    for d, regime, ret_1d, cvm in risk_off_dates[-30:]:  # 显示最近 30 个
        lines.append(
            f"{str(d):<12}{regime:<10}"
            f"{fmt_pct(ret_1d):>10}"
            f"{fmt_pct(cvm):>15}"
        )
    lines.append("")

    # ===== 3. 整体对比 =====
    lines.append("=" * 100)
    lines.append(" 三、整体 T+5d 收益对比 (V4 vs V1 vs 各物种 vs 随机)")
    lines.append("=" * 100)
    lines.append(f"{'source':<18}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 80)
    sources = [("random", random_baseline)] + \
              [(name, species_with_ret[name]) for name in species_data.keys()] + \
              ([("smart_gated_v1", v1_with_ret)] if v1_with_ret is not None else []) + \
              [("smart_gated_v4", smart_with_ret)]
    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<18}{st['n']:>10,}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # ===== 4. 按 regime 对比 =====
    lines.append("=" * 100)
    lines.append(" 四、按 regime 对比 - V4 vs V1 vs 随机")
    lines.append("=" * 100)
    for regime in ["bull", "sideways", "bear", "panic"]:
        lines.append(f"\n  ◆ Regime: {regime.upper()}")
        lines.append(f"{'source':<18}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        sources_r = [("random", random_baseline.filter(pl.col("regime") == regime))] + \
                    [(name, species_with_ret[name].filter(pl.col("regime") == regime)) for name in species_data.keys()] + \
                    ([("smart_gated_v1", v1_with_ret.filter(pl.col("regime") == regime))] if v1_with_ret is not None else []) + \
                    [("smart_gated_v4", smart_with_ret.filter(pl.col("regime") == regime))]
        all_stats_r = [(label, stats_block(df, label)) for label, df in sources_r]
        all_stats_r_sorted = sorted(all_stats_r, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
        for label, st in all_stats_r_sorted:
            lines.append(
                f"{label:<18}{st['n']:>10,}"
                f"{fmt_pct(st['mean']):>10}"
                f"{fmt_pct(st['median']):>10}"
                f"{fmt_pct(st['win_rate']):>10}"
                f"{fmt_pct(st['big_up']):>10}"
                f"{fmt_pct(st['big_dn']):>10}"
            )
    lines.append("")

    # ===== 5. V1 vs V4 改善对比 =====
    lines.append("=" * 100)
    lines.append(" 五、V1 vs V4 改善对比 (按 regime)")
    lines.append("=" * 100)
    lines.append(f"\n{'regime':<10}{'random':>10}{'V1':>10}{'V4':>10}{'V1-R':>10}{'V4-R':>10}{'V4-V1':>10}")
    lines.append("-" * 80)
    for regime in ["bull", "sideways", "bear", "panic"]:
        rb_st = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        v1_st = stats_block(v1_with_ret.filter(pl.col("regime") == regime), "v1") if v1_with_ret is not None else {"mean": np.nan}
        v4_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v4")
        d1 = v1_st["mean"] - rb_st["mean"] if not (np.isnan(v1_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        d4 = v4_st["mean"] - rb_st["mean"] if not (np.isnan(v4_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        d_v4_v1 = v4_st["mean"] - v1_st["mean"] if not (np.isnan(v4_st["mean"]) or np.isnan(v1_st["mean"])) else np.nan
        lines.append(
            f"{regime:<10}"
            f"{fmt_pct(rb_st['mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v4_st['mean']):>10}"
            f"{fmt_pct(d1):>10}"
            f"{fmt_pct(d4):>10}"
            f"{fmt_pct(d_v4_v1):>10}"
        )
    lines.append("")

    # ===== 6. 2026-06 ~ 2026-07 月度 =====
    lines.append("=" * 100)
    lines.append(" 六、2026-06 ~ 2026-07 月度对比 (重点)")
    lines.append("=" * 100)
    for ym in ["2026-06", "2026-07"]:
        lines.append(f"\n  ◆ 月份: {ym}")
        lines.append(f"{'source':<18}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        rb = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        sources_ym = [("random", rb.filter(pl.col("ym") == ym))]
        for name in species_data.keys():
            sp = species_with_ret[name].with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
            sources_ym.append((name, sp.filter(pl.col("ym") == ym)))
        if v1_with_ret is not None:
            v1 = v1_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
            sources_ym.append(("smart_gated_v1", v1.filter(pl.col("ym") == ym)))
        sg = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        sources_ym.append(("smart_gated_v4", sg.filter(pl.col("ym") == ym)))
        all_stats_ym = [(label, stats_block(df, label)) for label, df in sources_ym]
        all_stats_ym_sorted = sorted(all_stats_ym, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
        for label, st in all_stats_ym_sorted:
            lines.append(
                f"{label:<18}{st['n']:>10,}"
                f"{fmt_pct(st['mean']):>10}"
                f"{fmt_pct(st['median']):>10}"
                f"{fmt_pct(st['win_rate']):>10}"
                f"{fmt_pct(st['big_up']):>10}"
                f"{fmt_pct(st['big_dn']):>10}"
            )
    lines.append("")

    # ===== 7. 历史 panic 月份对比 =====
    lines.append("=" * 100)
    lines.append(" 七、历史 panic 月份 (random mean < -1%) V1 vs V4 对比")
    lines.append("=" * 100)
    rb_monthly = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rb_mean")
    ).filter(pl.col("rb_mean") < -0.01).sort("rb_mean")
    lines.append(f"\n{'月份':<10}{'random':>10}{'V1':>10}{'V4':>10}{'V1-R':>10}{'V4-R':>10}")
    lines.append("-" * 60)
    for row in rb_monthly.iter_rows(named=True):
        ym = row["ym"]
        v1_m = v1_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).filter(pl.col("ym") == ym)
        v4_m = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).filter(pl.col("ym") == ym)
        v1_st = stats_block(v1_m, "v1")
        v4_st = stats_block(v4_m, "v4")
        d1 = v1_st["mean"] - row["rb_mean"] if not np.isnan(v1_st["mean"]) else np.nan
        d4 = v4_st["mean"] - row["rb_mean"] if not np.isnan(v4_st["mean"]) else np.nan
        lines.append(
            f"{ym:<10}"
            f"{fmt_pct(row['rb_mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v4_st['mean']):>10}"
            f"{fmt_pct(d1):>10}"
            f"{fmt_pct(d4):>10}"
        )
    lines.append("")

    # ===== 8. 总结 =====
    lines.append("=" * 100)
    lines.append(" 八、总结")
    lines.append("=" * 100)
    sg_v4_overall = stats_block(smart_with_ret, "v4")
    rb_overall = stats_block(random_baseline, "random")
    delta_v4 = sg_v4_overall["mean"] - rb_overall["mean"]
    if v1_with_ret is not None:
        v1_overall = stats_block(v1_with_ret, "v1")
        delta_v4_v1 = sg_v4_overall["mean"] - v1_overall["mean"]
        lines.append(f"\n  V4 整体 vs random:    {fmt_pct(sg_v4_overall['mean'])}  vs  {fmt_pct(rb_overall['mean'])}  (Δ={fmt_pct(delta_v4)})")
        lines.append(f"  V4 整体 vs V1:        {fmt_pct(sg_v4_overall['mean'])}  vs  {fmt_pct(v1_overall['mean'])}  (Δ={fmt_pct(delta_v4_v1)})")
    else:
        lines.append(f"\n  V4 整体 vs random:    {fmt_pct(sg_v4_overall['mean'])}  vs  {fmt_pct(rb_overall['mean'])}  (Δ={fmt_pct(delta_v4)})")

    for regime in ["bull", "sideways", "bear", "panic"]:
        v4_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v4")
        rb_st = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        if v1_with_ret is not None:
            v1_st = stats_block(v1_with_ret.filter(pl.col("regime") == regime), "v1")
            d_v4_v1 = v4_st["mean"] - v1_st["mean"] if not (np.isnan(v4_st["mean"]) or np.isnan(v1_st["mean"])) else np.nan
            lines.append(f"\n  V4 在 {regime} regime:  mean={fmt_pct(v4_st['mean'])}  V1={fmt_pct(v1_st['mean'])}  random={fmt_pct(rb_st['mean'])}  (V4-V1={fmt_pct(d_v4_v1)})")
        else:
            lines.append(f"\n  V4 在 {regime} regime:  mean={fmt_pct(v4_st['mean'])}  random={fmt_pct(rb_st['mean'])}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    smart_df.write_parquet(str(SMART_GATED_V4_PARQUET))
    log(f"  V4 picks: {SMART_GATED_V4_PARQUET}")


if __name__ == "__main__":
    main()
