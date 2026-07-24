"""25 Regime-Gated Smart Selection 改进方法设计与验证
=====================================================
基于 24 号诊断结论:
  - v8/v4/vanguard 在所有 regime 都跑输 random → 应禁用
  - reversal/vtype 在 panic/bear 跑赢 random → 防守型
  - cross_mp 在 bull/sideways 跑赢 random → 进攻型
  - v2 在 bull/sideways/bear 跑赢 random → 中性偏好

改进方法 - Regime-Gated Smart Selection (智能门控):
  每日根据无前视 regime (前5日 mkt_ret_5d + ma20 vs ma60) 选择物种:
    - bull/sideways: cross_mp(主) + vtype(备) + reversal(备) + v2(备)
    - bear:          reversal(主) + vtype(备) + cross_mp(备)
    - panic:         reversal(主) + vtype(备) + cross_mp(备)

  每日生成 20 只 picks:
    1. 主物种 picks 全部纳入 (≤20)
    2. 不足 20 只时,从备选物种 picks 补足 (按 rank 排序)
    3. 永远禁用: v8, v4, vanguard

验证:
  - 对比 smart_gated vs 各原物种 vs random
  - 按 regime 分桶统计
  - 按月统计 (重点 2026-06/07)
  - 检查 "下跌市提升" + "上涨市不损害"

输出:
  25_smart_gated_report.txt       - 验证报告
  25_smart_gated_top20.parquet    - smart_gated picks (用于后续 web 集成)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "25_smart_gated_report.txt"
SMART_GATED_PARQUET = OUTPUT_DIR / "25_smart_gated_top20.parquet"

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

# Smart-Gated 配置: 每个 regime 的主物种 + 备物种 (按优先级)
# 永远禁用: v8, v4, vanguard
SMART_GATED_CONFIG = {
    "bull":     {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"]},
    "sideways": {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"]},
    "bear":     {"primary": ["reversal"], "secondary": ["vtype", "cross_mp", "v2"]},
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
            log(f"  ⚠ {name}: 缺少 date/symbol/rank 列, 跳过")
            continue
        df = df.select(["date", "symbol", "rank"] + (["source"] if "source" in cols else []))
        df = df.unique(subset=["date", "symbol"])
        out[name] = df
        log(f"  ✓ {name}: {len(out[name]):,} 行, {out[name]['date'].n_unique()} 天")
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


def compute_market_regime(raw):
    """计算每日市场 regime (无前视: 用 T-5 ~ T 的 ret_5d 判断 T 日的 regime)
    注意: ret_5d = (close[T] / close[T-5] - 1) 是 T 日已知信息
    """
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
                          "market_ret_5d", "regime"])


def build_smart_gated_picks(species_data, regime_df):
    """构建 Smart-Gated picks

    策略:
      对每个交易日:
        1. 根据 regime 选择 primary/secondary 物种
        2. 把 primary 物种的当日 picks 全部纳入 (按 rank 排序)
        3. 不足 TOP_N 只时,从 secondary 物种 picks 补足
        4. 同一股票只取一次 (按 primary > secondary 优先级)
    """
    log("\n  构建 Smart-Gated picks ...")
    # 把 species_data 转换为 {date: {species: [picks]}} 索引
    date_to_species_picks = defaultdict(dict)
    for name, df in species_data.items():
        for (d, group) in df.group_by("date", maintain_order=True):
            d_key = d[0] if isinstance(d, tuple) else d
            picks = group.sort("rank").select(["symbol", "rank"]).to_dicts()
            date_to_species_picks[d_key][name] = picks

    # regime 索引
    regime_map = {row["date"]: row["regime"] for row in regime_df.select(["date", "regime"]).iter_rows(named=True)}

    smart_picks_rows = []
    n_days = 0
    n_fallback_days = 0  # 没有任何 picks 的天数

    for d in sorted(date_to_species_picks.keys()):
        if d not in regime_map:
            continue
        regime = regime_map[d]
        config = SMART_GATED_CONFIG.get(regime, SMART_GATED_CONFIG["sideways"])
        primary_species = config["primary"]
        secondary_species = config["secondary"]
        day_picks = date_to_species_picks[d]

        # 收集 picks, primary 优先, secondary 补足, 去重
        seen_symbols = set()
        final_picks = []  # list of (symbol, source, rank_in_source, priority_tier)

        # Tier 1: primary
        for sp in primary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] not in seen_symbols:
                    seen_symbols.add(pick["symbol"])
                    final_picks.append({
                        "symbol": pick["symbol"],
                        "source": sp,
                        "rank_in_source": pick["rank"],
                        "tier": 1,
                    })

        # Tier 2: secondary (按物种顺序 + rank)
        if len(final_picks) < TOP_N:
            for sp in secondary_species:
                if sp not in day_picks:
                    continue
                for pick in day_picks[sp]:
                    if pick["symbol"] not in seen_symbols:
                        seen_symbols.add(pick["symbol"])
                        final_picks.append({
                            "symbol": pick["symbol"],
                            "source": sp,
                            "rank_in_source": pick["rank"],
                            "tier": 2,
                        })
                        if len(final_picks) >= TOP_N:
                            break
                if len(final_picks) >= TOP_N:
                    break

        # 截断到 TOP_N
        final_picks = final_picks[:TOP_N]

        if not final_picks:
            n_fallback_days += 1
            continue

        n_days += 1
        for i, p in enumerate(final_picks):
            smart_picks_rows.append({
                "date": d,
                "symbol": p["symbol"],
                "source": p["source"],
                "rank": i + 1,
                "tier": p["tier"],
                "species_id": "SP_SMART_GATED",
            })

    smart_df = pl.DataFrame(smart_picks_rows) if smart_picks_rows else pl.DataFrame()
    if not smart_df.is_empty():
        log(f"    Smart-Gated picks: {len(smart_df):,} 行, {n_days} 天")
        log(f"    无 picks 的天数: {n_fallback_days}")
        # 按物种分布
        sp_counts = smart_df.group_by("source").len().sort("len", descending=True)
        log(f"    物种分布:")
        for row in sp_counts.iter_rows(named=True):
            log(f"      {row['source']:<10} {row['len']:>8,} ({row['len']/len(smart_df)*100:.1f}%)")
    return smart_df


def stats_block(df, label):
    s = df["fwd_ret_5d"].drop_nulls()
    if len(s) == 0:
        return {"label": label, "n": 0, "mean": np.nan, "median": np.nan,
                "win_rate": np.nan, "big_up": np.nan, "big_dn": np.nan}
    return {
        "label": label,
        "n": len(s),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "win_rate": float((s > 0).mean()),
        "big_up": float((s > 0.05).mean()),
        "big_dn": float((s < -0.05).mean()),
    }


def fmt_pct(x, w=8):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    return f"{x*100:>{w}.2f}%"


def main():
    log("=" * 100)
    log(" 25 Regime-Gated Smart Selection 改进方法设计与验证")
    log("=" * 100)
    log("\n改进方法配置:")
    for regime, cfg in SMART_GATED_CONFIG.items():
        log(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}")
    log(f"  永远禁用: v8, v4, vanguard (在所有 regime 都跑输 random)")
    log(f"  每日 picks: 主物种全部 + 备物种补足, 截断至 TOP {TOP_N}")

    # Step 1: 加载物种
    log("\n[Step 1] 加载7物种 top20 picks ...")
    species_data = load_species_top20()

    # Step 2: 加载 raw close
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
    log(f"  {len(raw):,} 行, {raw['symbol'].n_unique()} 股票, {raw['date'].n_unique()} 天")

    # Step 3: 计算 forward return
    log("\n[Step 3] 计算 T+5d forward return ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    log(f"  {len(fwd):,} 行")

    # Step 4: 计算市场 regime
    log("\n[Step 4] 计算市场 regime ...")
    regime_df = compute_market_regime(raw)
    log(f"  regime: {len(regime_df)} 天")
    regime_dist = regime_df.group_by("regime").len().sort("regime")
    for row in regime_dist.iter_rows(named=True):
        log(f"    {row['regime']:<10} {row['len']:>6} 天 ({row['len']/len(regime_df)*100:.1f}%)")

    # Step 5: 构建 Smart-Gated picks
    log("\n[Step 5] 构建 Smart-Gated picks ...")
    smart_df = build_smart_gated_picks(species_data, regime_df)
    if smart_df.is_empty():
        log("✗ 无 Smart-Gated picks")
        return

    # Step 6: 关联 forward return + regime
    log("\n[Step 6] 关联 forward return + regime ...")
    smart_with_ret = smart_df.join(
        fwd.select(["date", "symbol", "fwd_ret_5d"]),
        on=["date", "symbol"], how="left"
    )
    smart_with_ret = smart_with_ret.join(
        regime_df.select(["date", "regime", "market_ret_5d"]),
        on="date", how="left"
    )
    n_null = smart_with_ret.filter(pl.col("fwd_ret_5d").is_null()).height
    log(f"  Smart-Gated: {len(smart_with_ret):,} 行, 无 forward return: {n_null}")

    # 各原物种也关联
    species_with_ret = {}
    for name, df in species_data.items():
        joined = df.join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        )
        joined = joined.join(
            regime_df.select(["date", "regime", "market_ret_5d"]),
            on="date", how="left"
        )
        species_with_ret[name] = joined

    # 随机 baseline
    log("\n[Step 7] 计算随机 baseline ...")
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
    log(f"  随机 baseline: {len(random_baseline):,} 行")

    # Step 8: 生成对比报告
    log("\n[Step 8] 生成对比报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 25 Regime-Gated Smart Selection 验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append(f"Smart-Gated 物种数: {sum(len(cfg['primary']) + len(cfg['secondary']) for cfg in SMART_GATED_CONFIG.values())}")
    lines.append("")
    lines.append("Smart-Gated 配置:")
    for regime, cfg in SMART_GATED_CONFIG.items():
        lines.append(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}")
    lines.append(f"  永远禁用: v8, v4, vanguard (在所有 regime 都跑输 random)")
    lines.append(f"  每日 picks: 主物种全部 + 备物种补足, 截断至 TOP {TOP_N}")
    lines.append("")

    # 8.1 整体对比
    lines.append("=" * 100)
    lines.append(" 一、整体 T+5d 收益对比 (全期间)")
    lines.append("=" * 100)
    lines.append(f"{'source':<14}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 80)
    sources = [("random", random_baseline)] + \
              [(name, species_with_ret[name]) for name in species_data.keys()] + \
              [("smart_gated", smart_with_ret)]
    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<14}{st['n']:>10,}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # 8.2 按 regime 对比 (重点)
    lines.append("=" * 100)
    lines.append(" 二、按 regime 对比 - Smart-Gated vs 各物种 vs 随机")
    lines.append("=" * 100)
    for regime in ["bull", "sideways", "bear", "panic"]:
        lines.append(f"\n  ◆ Regime: {regime.upper()}")
        lines.append(f"{'source':<14}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        sources_r = [("random", random_baseline.filter(pl.col("regime") == regime))] + \
                    [(name, species_with_ret[name].filter(pl.col("regime") == regime)) for name in species_data.keys()] + \
                    [("smart_gated", smart_with_ret.filter(pl.col("regime") == regime))]
        all_stats_r = [(label, stats_block(df, label)) for label, df in sources_r]
        all_stats_r_sorted = sorted(all_stats_r, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
        for label, st in all_stats_r_sorted:
            lines.append(
                f"{label:<14}{st['n']:>10,}"
                f"{fmt_pct(st['mean']):>10}"
                f"{fmt_pct(st['median']):>10}"
                f"{fmt_pct(st['win_rate']):>10}"
                f"{fmt_pct(st['big_up']):>10}"
                f"{fmt_pct(st['big_dn']):>10}"
            )
    lines.append("")

    # 8.3 重点: 2026-06 / 2026-07 对比
    lines.append("=" * 100)
    lines.append(" 三、2026-06 ~ 2026-07 月度对比 (重点)")
    lines.append("=" * 100)
    for ym in ["2026-06", "2026-07"]:
        lines.append(f"\n  ◆ 月份: {ym}")
        lines.append(f"{'source':<14}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        # random
        rb = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        sources_ym = [("random", rb.filter(pl.col("ym") == ym))]
        # species
        for name in species_data.keys():
            sp = species_with_ret[name].with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
            sources_ym.append((name, sp.filter(pl.col("ym") == ym)))
        # smart_gated
        sg = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        sources_ym.append(("smart_gated", sg.filter(pl.col("ym") == ym)))
        all_stats_ym = [(label, stats_block(df, label)) for label, df in sources_ym]
        all_stats_ym_sorted = sorted(all_stats_ym, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
        for label, st in all_stats_ym_sorted:
            lines.append(
                f"{label:<14}{st['n']:>10,}"
                f"{fmt_pct(st['mean']):>10}"
                f"{fmt_pct(st['median']):>10}"
                f"{fmt_pct(st['win_rate']):>10}"
                f"{fmt_pct(st['big_up']):>10}"
                f"{fmt_pct(st['big_dn']):>10}"
            )
    lines.append("")

    # 8.4 历史下跌期对比 (找出所有 panic 持续期)
    lines.append("=" * 100)
    lines.append(" 四、历史 panic 月份表现对比 (Smart-Gated 应跑赢 random)")
    lines.append("=" * 100)
    # 按 ym 统计 random mean,找出 panic 月份 (random mean < -2%)
    rb_ym = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
    rb_ym_stats = rb_ym.group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rb_mean"),
        pl.len().alias("rb_n"),
    )
    sg_ym = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
    sg_ym_stats = sg_ym.group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("sg_mean"),
        pl.len().alias("sg_n"),
    )
    ym_compare = rb_ym_stats.join(sg_ym_stats, on="ym", how="inner")
    ym_compare = ym_compare.with_columns(
        (pl.col("sg_mean") - pl.col("rb_mean")).alias("delta")
    )
    # 筛选 random mean < -2% 的月份 (panic 月)
    panic_months = ym_compare.filter(pl.col("rb_mean") < -0.02).sort("rb_mean")
    lines.append(f"\n  Random 月均 T+5d < -2% 的月份 (共 {len(panic_months)} 个):")
    lines.append(f"{'月份':<10}{'random_mean':>14}{'smart_gated_mean':>18}{'delta':>10}{'random_n':>10}{'smart_n':>10}")
    lines.append("-" * 80)
    for row in panic_months.iter_rows(named=True):
        lines.append(
            f"{row['ym']:<10}"
            f"{fmt_pct(row['rb_mean']):>14}"
            f"{fmt_pct(row['sg_mean']):>18}"
            f"{fmt_pct(row['delta']):>10}"
            f"{row['rb_n']:>10,}"
            f"{row['sg_n']:>10,}"
        )
    lines.append("")

    # 8.5 历史上涨期对比 (Smart-Gated 不应损害)
    lines.append("=" * 100)
    lines.append(" 五、历史 bull 月份表现对比 (Smart-Gated 不应损害)")
    lines.append("=" * 100)
    bull_months = ym_compare.filter(pl.col("rb_mean") > 0.03).sort("rb_mean", descending=True)
    lines.append(f"\n  Random 月均 T+5d > +3% 的月份 (共 {len(bull_months)} 个):")
    lines.append(f"{'月份':<10}{'random_mean':>14}{'smart_gated_mean':>18}{'delta':>10}{'random_n':>10}{'smart_n':>10}")
    lines.append("-" * 80)
    for row in bull_months.iter_rows(named=True):
        lines.append(
            f"{row['ym']:<10}"
            f"{fmt_pct(row['rb_mean']):>14}"
            f"{fmt_pct(row['sg_mean']):>18}"
            f"{fmt_pct(row['delta']):>10}"
            f"{row['rb_n']:>10,}"
            f"{row['sg_n']:>10,}"
        )
    lines.append("")

    # 8.6 Smart-Gated 在不同 regime 的 picks 物种来源分布
    lines.append("=" * 100)
    lines.append(" 六、Smart-Gated picks 物种来源分布")
    lines.append("=" * 100)
    lines.append(f"\n{'regime':<10}{'source':<14}{'n':>10}{'占比':>10}")
    lines.append("-" * 50)
    src_dist = smart_with_ret.group_by(["regime", "source"]).len().sort(["regime", "len"], descending=[False, True])
    # 计算每个 regime 的总数
    regime_totals = smart_with_ret.group_by("regime").len().rename({"len": "total"})
    src_dist = src_dist.join(regime_totals, on="regime", how="left")
    for row in src_dist.iter_rows(named=True):
        pct = row["len"] / row["total"] * 100
        lines.append(f"{row['regime']:<10}{row['source']:<14}{row['len']:>10,}{pct:>9.1f}%")
    lines.append("")

    # 8.7 Smart-Gated 日均 picks 数 + 不足 20 的天数
    lines.append("=" * 100)
    lines.append(" 七、Smart-Gated 每日 picks 数分布")
    lines.append("=" * 100)
    daily_n = smart_with_ret.group_by("date").len().rename({"len": "n_picks"})
    lines.append(f"\n  日均 picks: {daily_n['n_picks'].mean():.1f}")
    lines.append(f"  最小: {daily_n['n_picks'].min()}, 最大: {daily_n['n_picks'].max()}")
    n_full = daily_n.filter(pl.col("n_picks") == TOP_N).height
    n_partial = daily_n.filter(pl.col("n_picks") < TOP_N).height
    lines.append(f"  满 {TOP_N} 只的天数: {n_full} ({n_full/len(daily_n)*100:.1f}%)")
    lines.append(f"  不足 {TOP_N} 只的天数: {n_partial} ({n_partial/len(daily_n)*100:.1f}%)")
    lines.append("")

    # 8.8 总结
    lines.append("=" * 100)
    lines.append(" 八、总结")
    lines.append("=" * 100)
    # 整体 vs random
    sg_overall = stats_block(smart_with_ret, "smart_gated")
    rb_overall = stats_block(random_baseline, "random")
    delta_mean = sg_overall["mean"] - rb_overall["mean"]
    delta_win = sg_overall["win_rate"] - rb_overall["win_rate"]
    lines.append(f"\n  Smart-Gated 整体 vs random:")
    lines.append(f"    mean:    {fmt_pct(sg_overall['mean'])}  vs  {fmt_pct(rb_overall['mean'])}  (Δ={fmt_pct(delta_mean)})")
    lines.append(f"    win:     {fmt_pct(sg_overall['win_rate'])}  vs  {fmt_pct(rb_overall['win_rate'])}  (Δ={fmt_pct(delta_win)})")
    lines.append(f"    big_dn:  {fmt_pct(sg_overall['big_dn'])}  vs  {fmt_pct(rb_overall['big_dn'])}")

    # panic regime
    sg_panic = stats_block(smart_with_ret.filter(pl.col("regime") == "panic"), "smart_gated")
    rb_panic = stats_block(random_baseline.filter(pl.col("regime") == "panic"), "random")
    delta_panic_mean = sg_panic["mean"] - rb_panic["mean"]
    lines.append(f"\n  Smart-Gated 在 panic regime vs random:")
    lines.append(f"    mean:    {fmt_pct(sg_panic['mean'])}  vs  {fmt_pct(rb_panic['mean'])}  (Δ={fmt_pct(delta_panic_mean)})")
    lines.append(f"    win:     {fmt_pct(sg_panic['win_rate'])}  vs  {fmt_pct(rb_panic['win_rate'])}")

    # bear regime
    sg_bear = stats_block(smart_with_ret.filter(pl.col("regime") == "bear"), "smart_gated")
    rb_bear = stats_block(random_baseline.filter(pl.col("regime") == "bear"), "random")
    delta_bear_mean = sg_bear["mean"] - rb_bear["mean"]
    lines.append(f"\n  Smart-Gated 在 bear regime vs random:")
    lines.append(f"    mean:    {fmt_pct(sg_bear['mean'])}  vs  {fmt_pct(rb_bear['mean'])}  (Δ={fmt_pct(delta_bear_mean)})")
    lines.append(f"    win:     {fmt_pct(sg_bear['win_rate'])}  vs  {fmt_pct(rb_bear['win_rate'])}")

    # bull regime
    sg_bull = stats_block(smart_with_ret.filter(pl.col("regime") == "bull"), "smart_gated")
    rb_bull = stats_block(random_baseline.filter(pl.col("regime") == "bull"), "random")
    delta_bull_mean = sg_bull["mean"] - rb_bull["mean"]
    lines.append(f"\n  Smart-Gated 在 bull regime vs random:")
    lines.append(f"    mean:    {fmt_pct(sg_bull['mean'])}  vs  {fmt_pct(rb_bull['mean'])}  (Δ={fmt_pct(delta_bull_mean)})")
    lines.append(f"    win:     {fmt_pct(sg_bull['win_rate'])}  vs  {fmt_pct(rb_bull['win_rate'])}")

    # 写文件
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")

    # 保存 smart_gated picks
    smart_df.write_parquet(str(SMART_GATED_PARQUET))
    log(f"  Smart-Gated picks: {SMART_GATED_PARQUET}")


if __name__ == "__main__":
    main()
