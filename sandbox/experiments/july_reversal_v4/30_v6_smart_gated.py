"""30 V6 Smart-Gated - V1 配置 + bear regime 严格化 (只用 reversal, 不补充)

V5 教训:
  - 风险开关 + 趋势过滤在 panic 反而恶化 (-0.70%)
  - 2026-07 V5 -4.22% vs V1 -1.69% (大幅恶化)
  - 原因: 趋势过滤排除反弹股, 减仓在反弹中错失收益

V4 教训:
  - bear regime 严格化 (只用 reversal, 不补充) 是有效的 (+0.65% vs V1)
  - 但 V4 也在 panic 限制 max_picks=10 导致 -0.77% 恶化

V1 在 2026-07 的亏损根源:
  - 7月1日 (bear, ret1d=+2.20%, 反弹): V1 -8.02%
    原因: reversal 没 picks, V1 用 vtype/cross_mp/v2 补充, 这些在 bear regime 跑输 random
  - 7月6日 (sideways): V1 -8.76% (这天市场下跌, 但 V1 没 avoidance)
  - 7月8-10日 (panic): V1 实际盈利 (+6.35%, +5.41%, +0.56%) -> panic 检测有效

V6 设计 (V1 + bear 严格化):
  - bear: primary=reversal, secondary=[] (严格, 不补充, reversal 没 picks 就 0 picks)
  - bull/sideways/panic: V1 配置 (保持)
  - 不加风险开关 (V5 证明反而恶化)
  - 不加趋势过滤 (V5 证明在反弹时反向)
  - 不限 max_picks (保持 20)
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
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "30_v6_report.txt"
SMART_GATED_V6_PARQUET = OUTPUT_DIR / "30_smart_gated_v6_top20.parquet"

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

# V6 配置: V1 + bear 严格化 (只用 reversal, 不补充)
SMART_GATED_V6_CONFIG = {
    "bull":     {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"]},
    "sideways": {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"]},
    "bear":     {"primary": ["reversal"], "secondary": []},  # 严格 bear, 不补充
    "panic":    {"primary": ["reversal"], "secondary": ["vtype", "cross_mp"]},
}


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
    daily = raw.group_by("date", maintain_order=True).agg(
        pl.col("close").median().alias("market_close"),
    )
    daily = daily.sort("date")
    daily = daily.with_columns([
        pl.col("market_close").rolling_mean(20).alias("market_ma20"),
        pl.col("market_close").rolling_mean(60).alias("market_ma60"),
    ])
    daily = daily.with_columns([
        (pl.col("market_close") / pl.col("market_close").shift(5) - 1.0)
        .cast(pl.Float32).alias("market_ret_5d"),
        (pl.col("market_close") / pl.col("market_close").shift(1) - 1.0)
        .cast(pl.Float32).alias("market_ret_1d"),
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
    return daily.select(["date", "market_close", "market_ma20", "market_ma60",
                          "market_ret_1d", "market_ret_5d", "regime"])


def build_smart_gated_picks_v6(species_data, regime_df):
    """V6 构建: V1 + bear 严格化 (只用 reversal, 不补充)"""
    log("\n  构建 Smart-Gated V6 picks (V1 + bear 严格化) ...")
    date_to_species_picks = defaultdict(dict)
    for name, df in species_data.items():
        for (d, group) in df.group_by("date", maintain_order=True):
            d_key = d[0] if isinstance(d, tuple) else d
            picks = group.sort("rank").select(["symbol", "rank"]).to_dicts()
            date_to_species_picks[d_key][name] = picks

    regime_map = {row["date"]: row["regime"] for row in regime_df.select(["date", "regime"]).iter_rows(named=True)}

    smart_picks_rows = []
    n_days = 0
    n_no_picks = 0
    bear_no_picks_days = 0

    for d in sorted(date_to_species_picks.keys()):
        if d not in regime_map:
            continue
        regime = regime_map[d]
        config = SMART_GATED_V6_CONFIG.get(regime, SMART_GATED_V6_CONFIG["sideways"])
        primary_species = config["primary"]
        secondary_species = config["secondary"]
        day_picks = date_to_species_picks[d]

        # 收集候选 picks (primary 全部 + secondary 补充)
        candidate_picks = []
        seen_symbols = set()

        for sp in primary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] in seen_symbols:
                    continue
                candidate_picks.append((pick["symbol"], sp, pick["rank"], 0))
                seen_symbols.add(pick["symbol"])

        for sp in secondary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] in seen_symbols:
                    continue
                candidate_picks.append((pick["symbol"], sp, pick["rank"], 1))
                seen_symbols.add(pick["symbol"])

        if not candidate_picks:
            n_no_picks += 1
            if regime == "bear":
                bear_no_picks_days += 1
            continue

        # 排序: 先按 priority, 再按 rank
        candidate_picks.sort(key=lambda x: (x[3], x[2]))

        # 截断至 TOP_N
        final_picks = candidate_picks[:TOP_N]
        n_days += 1

        for i, (sym, sp, rank, prio) in enumerate(final_picks):
            smart_picks_rows.append({
                "date": d,
                "symbol": sym,
                "source": sp,
                "rank": i + 1,
                "primary_priority": prio,
                "species_id": "SP_SMART_GATED_V6",
            })

    smart_df = pl.DataFrame(smart_picks_rows) if smart_picks_rows else pl.DataFrame()
    if not smart_df.is_empty():
        log(f"    V6 picks: {len(smart_df):,} 行, {n_days} 天, 无 picks 天数: {n_no_picks}")
        log(f"    bear regime 无 picks 天数: {bear_no_picks_days}")
        log(f"    物种分布:")
        sp_counts = smart_df.group_by("source").len().sort("len", descending=True)
        for row in sp_counts.iter_rows(named=True):
            log(f"      {row['source']:<10} {row['len']:>8,} ({row['len']/len(smart_df)*100:.1f}%)")
    return smart_df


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
    log(" 30 V6 Smart-Gated (V1 + bear 严格化) 验证")
    log("=" * 100)
    log("\nV6 配置 (= V1 + bear 严格化, 只用 reversal 不补充):")
    for regime, cfg in SMART_GATED_V6_CONFIG.items():
        sec_str = cfg['secondary'] if cfg['secondary'] else "[] (严格, 不补充)"
        log(f"  {regime:<10} primary={cfg['primary']}  secondary={sec_str}")
    log(f"  不加风险开关, 不加趋势过滤, max_picks=20 (保持)")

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
    raw_start = min_date - timedelta(days=120)
    raw_end = max_date + timedelta(days=15)
    log(f"\n[Step 2] 加载 raw close [{raw_start} ~ {raw_end}] ...")
    raw = load_raw_close(raw_start, raw_end)

    log("\n[Step 3] 计算 forward return + market features ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)

    log("\n[Step 4] 构建 V6 picks ...")
    smart_df = build_smart_gated_picks_v6(species_data, regime_df)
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

    log("\n[Step 7] 生成报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 30 V6 Smart-Gated (V1 + bear 严格化) 验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append("")
    lines.append("V6 配置 (= V1 + bear 严格化):")
    for regime, cfg in SMART_GATED_V6_CONFIG.items():
        sec_str = cfg['secondary'] if cfg['secondary'] else "[] (严格, 不补充)"
        lines.append(f"  {regime:<10} primary={cfg['primary']}  secondary={sec_str}")
    lines.append(f"  不加风险开关, 不加趋势过滤, max_picks=20 (保持)")
    lines.append("")

    # 整体对比
    lines.append("=" * 100)
    lines.append(" 一、整体 T+5d 收益对比 (V6 vs V1 vs 各物种 vs 随机)")
    lines.append("=" * 100)
    lines.append(f"{'source':<18}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 80)
    sources = [("random", random_baseline)] + \
              [(name, species_with_ret[name]) for name in species_data.keys()] + \
              ([("smart_gated_v1", v1_with_ret)] if v1_with_ret is not None else []) + \
              [("smart_gated_v6", smart_with_ret)]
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

    # 按 regime 对比
    lines.append("=" * 100)
    lines.append(" 二、按 regime 对比 - V6 vs V1 vs 随机")
    lines.append("=" * 100)
    for regime in ["bull", "sideways", "bear", "panic"]:
        lines.append(f"\n  ◆ Regime: {regime.upper()}")
        lines.append(f"{'source':<18}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        sources_r = [("random", random_baseline.filter(pl.col("regime") == regime))] + \
                    [(name, species_with_ret[name].filter(pl.col("regime") == regime)) for name in species_data.keys()] + \
                    ([("smart_gated_v1", v1_with_ret.filter(pl.col("regime") == regime))] if v1_with_ret is not None else []) + \
                    [("smart_gated_v6", smart_with_ret.filter(pl.col("regime") == regime))]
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

    # V1 vs V6 改善对比
    lines.append("=" * 100)
    lines.append(" 三、V1 vs V6 改善对比 (按 regime)")
    lines.append("=" * 100)
    lines.append(f"\n{'regime':<10}{'random':>10}{'V1':>10}{'V6':>10}{'V1-R':>10}{'V6-R':>10}{'V6-V1':>10}")
    lines.append("-" * 80)
    for regime in ["bull", "sideways", "bear", "panic"]:
        rb_st = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        v1_st = stats_block(v1_with_ret.filter(pl.col("regime") == regime), "v1") if v1_with_ret is not None else {"mean": np.nan}
        v6_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v6")
        d1 = v1_st["mean"] - rb_st["mean"] if not (np.isnan(v1_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        d6 = v6_st["mean"] - rb_st["mean"] if not (np.isnan(v6_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        d_v6_v1 = v6_st["mean"] - v1_st["mean"] if not (np.isnan(v6_st["mean"]) or np.isnan(v1_st["mean"])) else np.nan
        lines.append(
            f"{regime:<10}"
            f"{fmt_pct(rb_st['mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v6_st['mean']):>10}"
            f"{fmt_pct(d1):>10}"
            f"{fmt_pct(d6):>10}"
            f"{fmt_pct(d_v6_v1):>10}"
        )
    lines.append("")

    # 2026-06 ~ 2026-07 月度
    lines.append("=" * 100)
    lines.append(" 四、2026-06 ~ 2026-07 月度对比 (重点)")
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
        sources_ym.append(("smart_gated_v6", sg.filter(pl.col("ym") == ym)))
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

    # 2026-07 日级诊断
    lines.append("=" * 100)
    lines.append(" 五、2026-07 日级诊断 (V6 vs V1 vs random)")
    lines.append("=" * 100)
    lines.append(f"\n{'日期':<12}{'regime':<10}{'ret1d':>8}{'V1_n':>6}{'V1_m':>9}{'V6_n':>6}{'V6_m':>9}{'R_n':>6}{'R_m':>9}")
    lines.append("-" * 90)

    v1_july = v1_with_ret.filter((pl.col("date") >= date(2026, 7, 1)) & (pl.col("date") <= date(2026, 7, 31))) if v1_with_ret is not None else None
    v6_july = smart_with_ret.filter((pl.col("date") >= date(2026, 7, 1)) & (pl.col("date") <= date(2026, 7, 31)))

    july_dates = sorted([d for d in regime_df["date"].to_list()
                          if d.year == 2026 and d.month == 7])
    for d in july_dates:
        regime_row = regime_df.filter(pl.col("date") == d)
        if regime_row.is_empty():
            continue
        regime = regime_row["regime"][0]
        ret_1d = regime_row["market_ret_1d"][0]

        v1_d = v1_july.filter(pl.col("date") == d) if v1_july is not None else None
        v6_d = v6_july.filter(pl.col("date") == d)
        rb_d = random_baseline.filter(pl.col("date") == d)

        v1_st = stats_block(v1_d, "v1") if v1_d is not None and not v1_d.is_empty() else {"n": 0, "mean": np.nan}
        v6_st = stats_block(v6_d, "v6") if not v6_d.is_empty() else {"n": 0, "mean": np.nan}
        rb_st = stats_block(rb_d, "rb") if not rb_d.is_empty() else {"n": 0, "mean": np.nan}

        lines.append(
            f"{str(d):<12}{regime:<10}"
            f"{fmt_pct(ret_1d):>8}"
            f"{v1_st['n']:>6}{fmt_pct(v1_st['mean']):>9}"
            f"{v6_st['n']:>6}{fmt_pct(v6_st['mean']):>9}"
            f"{rb_st['n']:>6}{fmt_pct(rb_st['mean']):>9}"
        )
    lines.append("")

    # 历史 panic 月份对比
    lines.append("=" * 100)
    lines.append(" 六、历史 panic 月份 (random mean < -1%) V1 vs V6 对比")
    lines.append("=" * 100)
    rb_monthly = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rb_mean")
    ).filter(pl.col("rb_mean") < -0.01).sort("rb_mean")
    lines.append(f"\n{'月份':<10}{'random':>10}{'V1':>10}{'V6':>10}{'V1-R':>10}{'V6-R':>10}{'V6-V1':>10}")
    lines.append("-" * 70)
    for row in rb_monthly.iter_rows(named=True):
        ym = row["ym"]
        v1_m = v1_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).filter(pl.col("ym") == ym)
        v6_m = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).filter(pl.col("ym") == ym)
        v1_st = stats_block(v1_m, "v1")
        v6_st = stats_block(v6_m, "v6")
        d1 = v1_st["mean"] - row["rb_mean"] if not np.isnan(v1_st["mean"]) else np.nan
        d6 = v6_st["mean"] - row["rb_mean"] if not np.isnan(v6_st["mean"]) else np.nan
        d_v6_v1 = v6_st["mean"] - v1_st["mean"] if not (np.isnan(v6_st["mean"]) or np.isnan(v1_st["mean"])) else np.nan
        lines.append(
            f"{ym:<10}"
            f"{fmt_pct(row['rb_mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v6_st['mean']):>10}"
            f"{fmt_pct(d1):>10}"
            f"{fmt_pct(d6):>10}"
            f"{fmt_pct(d_v6_v1):>10}"
        )
    lines.append("")

    # 历史 bear 月份对比 (V6 的核心改进是 bear)
    lines.append("=" * 100)
    lines.append(" 七、历史 bear 月份 (random mean < 0%) V1 vs V6 对比")
    lines.append("=" * 100)
    # 找出 bear regime 占比 > 50% 的月份
    bear_dates = regime_df.filter(pl.col("regime") == "bear").with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym")
    )
    bear_monthly_counts = bear_dates.group_by("ym").len().rename({"len": "bear_days"})
    all_monthly_counts = regime_df.with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("ym")
    ).group_by("ym").len().rename({"len": "total_days"})
    bear_pct = bear_monthly_counts.join(all_monthly_counts, on="ym", how="inner")
    bear_pct = bear_pct.with_columns((pl.col("bear_days") / pl.col("total_days")).alias("bear_pct"))
    bear_months = bear_pct.filter(pl.col("bear_pct") >= 0.3).sort("bear_pct", descending=True)

    lines.append(f"\n  Bear 占比 >= 30% 的月份:")
    lines.append(f"{'月份':<10}{'bear_pct':>10}{'random':>10}{'V1':>10}{'V6':>10}{'V6-V1':>10}")
    lines.append("-" * 60)
    for row in bear_months.iter_rows(named=True):
        ym = row["ym"]
        v1_m = v1_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).filter(pl.col("ym") == ym)
        v6_m = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).filter(pl.col("ym") == ym)
        rb_m = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym")).filter(pl.col("ym") == ym)
        v1_st = stats_block(v1_m, "v1")
        v6_st = stats_block(v6_m, "v6")
        rb_st = stats_block(rb_m, "rb")
        d_v6_v1 = v6_st["mean"] - v1_st["mean"] if not (np.isnan(v6_st["mean"]) or np.isnan(v1_st["mean"])) else np.nan
        lines.append(
            f"{ym:<10}"
            f"{row['bear_pct']*100:>9.1f}%"
            f"{fmt_pct(rb_st['mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v6_st['mean']):>10}"
            f"{fmt_pct(d_v6_v1):>10}"
        )
    lines.append("")

    # 总结
    lines.append("=" * 100)
    lines.append(" 八、总结")
    lines.append("=" * 100)
    sg_v6_overall = stats_block(smart_with_ret, "v6")
    rb_overall = stats_block(random_baseline, "random")
    delta_v6 = sg_v6_overall["mean"] - rb_overall["mean"]
    if v1_with_ret is not None:
        v1_overall = stats_block(v1_with_ret, "v1")
        delta_v6_v1 = sg_v6_overall["mean"] - v1_overall["mean"]
        lines.append(f"\n  V6 整体 vs random:    {fmt_pct(sg_v6_overall['mean'])}  vs  {fmt_pct(rb_overall['mean'])}  (Δ={fmt_pct(delta_v6)})")
        lines.append(f"  V6 整体 vs V1:        {fmt_pct(sg_v6_overall['mean'])}  vs  {fmt_pct(v1_overall['mean'])}  (Δ={fmt_pct(delta_v6_v1)})")
        lines.append(f"  V6 整体 win_rate:     {fmt_pct(sg_v6_overall['win_rate'])}  vs  V1={fmt_pct(v1_overall['win_rate'])}  vs  R={fmt_pct(rb_overall['win_rate'])}")
        lines.append(f"  V6 整体 big_dn:       {fmt_pct(sg_v6_overall['big_dn'])}  vs  V1={fmt_pct(v1_overall['big_dn'])}  vs  R={fmt_pct(rb_overall['big_dn'])}")

    for regime in ["bull", "sideways", "bear", "panic"]:
        v6_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v6")
        rb_st = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        if v1_with_ret is not None:
            v1_st = stats_block(v1_with_ret.filter(pl.col("regime") == regime), "v1")
            d_v6_v1 = v6_st["mean"] - v1_st["mean"] if not (np.isnan(v6_st["mean"]) or np.isnan(v1_st["mean"])) else np.nan
            d_v6_r = v6_st["mean"] - rb_st["mean"] if not (np.isnan(v6_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
            lines.append(f"\n  V6 在 {regime} regime:")
            lines.append(f"    mean:  V6={fmt_pct(v6_st['mean'])}  V1={fmt_pct(v1_st['mean'])}  R={fmt_pct(rb_st['mean'])}  (V6-V1={fmt_pct(d_v6_v1)}, V6-R={fmt_pct(d_v6_r)})")
            lines.append(f"    win:   V6={fmt_pct(v6_st['win_rate'])}  V1={fmt_pct(v1_st['win_rate'])}  R={fmt_pct(rb_st['win_rate'])}")
            lines.append(f"    bigdn: V6={fmt_pct(v6_st['big_dn'])}  V1={fmt_pct(v1_st['big_dn'])}  R={fmt_pct(rb_st['big_dn'])}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    smart_df.write_parquet(str(SMART_GATED_V6_PARQUET))
    log(f"  V6 picks: {SMART_GATED_V6_PARQUET}")


if __name__ == "__main__":
    main()
