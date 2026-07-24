"""27 Smart-Gated V3 - V1 配置 + 多物种推荐加权 + 历史 panic 持续期验证
==========================================================================
V3 设计:
  - 沿用 V1 的 regime 配置 (V1 在 panic +1.19%, V2 在 bear/panic 反而下降)
  - 改进 picks 选择逻辑: 多物种推荐加权 (同股票被多物种推荐时优先纳入)
  - 验证: V1/V2/V3 三者对比, 找最优

V3 picks 选择逻辑:
  1. 收集当日所有激活物种 (primary + secondary) 的 picks
  2. 计算每只股票的 endorsement_score:
     - primary 物种推荐: +2 / rank_in_species
     - secondary 物种推荐: +1 / rank_in_species
     - 多物种推荐累加
  3. 按 endorsement_score 降序排序, 取前 20

  这样:
  - 同股票被多物种推荐时优先入选 (因子共振)
  - 单物种推荐的股票按 rank 排序
  - primary 物种推荐的股票权重更高

验证维度:
  1. 整体 + 按 regime + 按月 (重点 2026-06/07)
  2. V1 vs V2 vs V3 对比
  3. 历史 panic 持续期 (≥3 天) 表现
  4. 历史 bull 持续期 (≥5 天) 表现 (验证不损害)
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
REPORT_PATH = OUTPUT_DIR / "27_smart_gated_v3_report.txt"
SMART_GATED_V3_PARQUET = OUTPUT_DIR / "27_smart_gated_v3_top20.parquet"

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

# V3 配置 = V1 配置 (V1 在 panic +1.19% 优于 V2)
SMART_GATED_V3_CONFIG = {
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


def compute_market_regime(raw):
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


def build_smart_gated_picks_v3(species_data, regime_df):
    """V3 构建: V1 配置 + 多物种推荐加权 (endorsement scoring)"""
    log("\n  构建 Smart-Gated V3 picks (V1 配置 + endorsement 加权) ...")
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

    for d in sorted(date_to_species_picks.keys()):
        if d not in regime_map:
            continue
        regime = regime_map[d]
        config = SMART_GATED_V3_CONFIG.get(regime, SMART_GATED_V3_CONFIG["sideways"])
        primary_species = config["primary"]
        secondary_species = config["secondary"]
        day_picks = date_to_species_picks[d]

        # 收集所有候选 picks + 计算 endorsement score
        # score = sum(weight_species / rank_in_species)
        # primary 物种 weight=2, secondary 物种 weight=1
        symbol_scores = defaultdict(float)
        symbol_sources = defaultdict(list)  # 记录股票被哪些物种推荐
        for sp in primary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                score = 2.0 / max(pick["rank"], 1)  # primary weight=2
                symbol_scores[pick["symbol"]] += score
                symbol_sources[pick["symbol"]].append((sp, pick["rank"], "primary"))
        for sp in secondary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                score = 1.0 / max(pick["rank"], 1)  # secondary weight=1
                symbol_scores[pick["symbol"]] += score
                symbol_sources[pick["symbol"]].append((sp, pick["rank"], "secondary"))

        if not symbol_scores:
            n_no_picks += 1
            continue

        # 按 endorsement score 降序排序, 取前 TOP_N
        sorted_symbols = sorted(symbol_scores.items(), key=lambda x: -x[1])[:TOP_N]
        n_days += 1
        for i, (sym, score) in enumerate(sorted_symbols):
            # 取第一个推荐物种作为 source
            first_source = symbol_sources[sym][0][0] if symbol_sources[sym] else "unknown"
            n_endorsements = len(symbol_sources[sym])
            smart_picks_rows.append({
                "date": d,
                "symbol": sym,
                "source": first_source,
                "rank": i + 1,
                "endorsement_score": score,
                "n_endorsements": n_endorsements,
                "species_id": "SP_SMART_GATED_V3",
            })

    smart_df = pl.DataFrame(smart_picks_rows) if smart_picks_rows else pl.DataFrame()
    if not smart_df.is_empty():
        log(f"    V3 picks: {len(smart_df):,} 行, {n_days} 天, 无 picks 天数: {n_no_picks}")
        sp_counts = smart_df.group_by("source").len().sort("len", descending=True)
        log(f"    物种分布 (按主推荐物种):")
        for row in sp_counts.iter_rows(named=True):
            log(f"      {row['source']:<10} {row['len']:>8,} ({row['len']/len(smart_df)*100:.1f}%)")
        # 推荐物种数分布
        endo_dist = smart_df.group_by("n_endorsements").len().sort("n_endorsements")
        log(f"    推荐物种数分布:")
        for row in endo_dist.iter_rows(named=True):
            log(f"      {row['n_endorsements']} 物种推荐: {row['len']:>8,} ({row['len']/len(smart_df)*100:.1f}%)")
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


def find_regime_episodes(regime_df, regime_name, min_days=3):
    """找出 regime 持续期 (≥ min_days 天)"""
    dates = regime_df.filter(pl.col("regime") == regime_name).sort("date")["date"].to_list()
    if not dates:
        return []
    episodes = []
    cur_start = dates[0]
    cur_end = dates[0]
    prev = dates[0]
    for d in dates[1:]:
        if (d - prev).days <= 5:  # 允许 5 天内中断 (节假日)
            cur_end = d
        else:
            if (cur_end - cur_start).days >= min_days:
                episodes.append((cur_start, cur_end))
            cur_start = d
            cur_end = d
        prev = d
    if (cur_end - cur_start).days >= min_days:
        episodes.append((cur_start, cur_end))
    return episodes


def main():
    log("=" * 100)
    log(" 27 Smart-Gated V3 (V1 配置 + Endorsement 加权) 验证")
    log("=" * 100)
    log("\nV3 配置 (= V1 配置):")
    for regime, cfg in SMART_GATED_V3_CONFIG.items():
        log(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}")
    log(f"  V3 改进: picks 选择用 endorsement score 排序")
    log(f"    primary 物种推荐 weight=2/rank, secondary weight=1/rank")
    log(f"    同股票被多物种推荐时 score 累加, 优先入选")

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

    log("\n[Step 3] 计算 forward return + regime ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_regime(raw)

    log("\n[Step 4] 构建 V3 picks ...")
    smart_df = build_smart_gated_picks_v3(species_data, regime_df)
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

    # 加载 V1, V2 对比
    v1_with_ret = None
    v2_with_ret = None
    v1_path = OUTPUT_DIR / "25_smart_gated_top20.parquet"
    v2_path = OUTPUT_DIR / "26_smart_gated_v2_top20.parquet"
    if v1_path.exists():
        v1_with_ret = pl.read_parquet(str(v1_path)).join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        ).join(
            regime_df.select(["date", "regime", "market_ret_5d"]),
            on="date", how="left"
        )
    if v2_path.exists():
        v2_with_ret = pl.read_parquet(str(v2_path)).join(
            fwd.select(["date", "symbol", "fwd_ret_5d"]),
            on=["date", "symbol"], how="left"
        ).join(
            regime_df.select(["date", "regime", "market_ret_5d"]),
            on="date", how="left"
        )

    log("\n[Step 7] 生成对比报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 27 Smart-Gated V3 验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append("")
    lines.append("V3 配置 = V1 配置:")
    for regime, cfg in SMART_GATED_V3_CONFIG.items():
        lines.append(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}")
    lines.append(f"  V3 改进: picks 选择用 endorsement score 排序")
    lines.append(f"    primary 物种推荐 weight=2/rank, secondary weight=1/rank")
    lines.append(f"    同股票被多物种推荐时 score 累加, 优先入选")
    lines.append("")

    # 1. 整体对比
    lines.append("=" * 100)
    lines.append(" 一、整体 T+5d 收益对比")
    lines.append("=" * 100)
    lines.append(f"{'source':<18}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 80)
    sources = [("random", random_baseline)] + \
              [(name, species_with_ret[name]) for name in species_data.keys()] + \
              ([("smart_gated_v1", v1_with_ret)] if v1_with_ret is not None else []) + \
              ([("smart_gated_v2", v2_with_ret)] if v2_with_ret is not None else []) + \
              [("smart_gated_v3", smart_with_ret)]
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

    # 2. 按 regime 对比
    lines.append("=" * 100)
    lines.append(" 二、按 regime 对比 - V1/V2/V3 vs 各物种 vs 随机")
    lines.append("=" * 100)
    for regime in ["bull", "sideways", "bear", "panic"]:
        lines.append(f"\n  ◆ Regime: {regime.upper()}")
        lines.append(f"{'source':<18}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        sources_r = [("random", random_baseline.filter(pl.col("regime") == regime))] + \
                    [(name, species_with_ret[name].filter(pl.col("regime") == regime)) for name in species_data.keys()] + \
                    ([("smart_gated_v1", v1_with_ret.filter(pl.col("regime") == regime))] if v1_with_ret is not None else []) + \
                    ([("smart_gated_v2", v2_with_ret.filter(pl.col("regime") == regime))] if v2_with_ret is not None else []) + \
                    [("smart_gated_v3", smart_with_ret.filter(pl.col("regime") == regime))]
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

    # 3. V1/V2/V3 改善对比
    lines.append("=" * 100)
    lines.append(" 三、V1/V2/V3 改善对比 (按 regime, mean T+5d)")
    lines.append("=" * 100)
    lines.append(f"\n{'regime':<10}{'random':>10}{'V1':>10}{'V2':>10}{'V3':>10}{'V1-R':>10}{'V2-R':>10}{'V3-R':>10}")
    lines.append("-" * 80)
    for regime in ["bull", "sideways", "bear", "panic"]:
        rb_st = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        v1_st = stats_block(v1_with_ret.filter(pl.col("regime") == regime), "v1") if v1_with_ret is not None else {"mean": np.nan}
        v2_st = stats_block(v2_with_ret.filter(pl.col("regime") == regime), "v2") if v2_with_ret is not None else {"mean": np.nan}
        v3_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v3")
        d1 = v1_st["mean"] - rb_st["mean"] if not (np.isnan(v1_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        d2 = v2_st["mean"] - rb_st["mean"] if not (np.isnan(v2_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        d3 = v3_st["mean"] - rb_st["mean"] if not (np.isnan(v3_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        lines.append(
            f"{regime:<10}"
            f"{fmt_pct(rb_st['mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v2_st['mean']):>10}"
            f"{fmt_pct(v3_st['mean']):>10}"
            f"{fmt_pct(d1):>10}"
            f"{fmt_pct(d2):>10}"
            f"{fmt_pct(d3):>10}"
        )
    lines.append("")

    # 4. 2026-06/07 月度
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
        if v2_with_ret is not None:
            v2 = v2_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
            sources_ym.append(("smart_gated_v2", v2.filter(pl.col("ym") == ym)))
        sg = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        sources_ym.append(("smart_gated_v3", sg.filter(pl.col("ym") == ym)))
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

    # 5. 历史 panic/bear 持续期对比
    lines.append("=" * 100)
    lines.append(" 五、历史 panic 持续期 (≥3 天) 表现对比")
    lines.append("=" * 100)
    panic_episodes = find_regime_episodes(regime_df, "panic", min_days=3)
    lines.append(f"\n  panic 持续期数: {len(panic_episodes)}")
    lines.append(f"{'起始日':<12}{'结束日':<12}{'天数':>6}{'random':>10}{'V1':>10}{'V2':>10}{'V3':>10}{'V3-R':>10}")
    lines.append("-" * 80)
    for start, end in panic_episodes:
        n_days = (end - start).days
        rb_st = stats_block(random_baseline.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "rb")
        v1_st = stats_block(v1_with_ret.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "v1") if v1_with_ret is not None else {"mean": np.nan}
        v2_st = stats_block(v2_with_ret.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "v2") if v2_with_ret is not None else {"mean": np.nan}
        v3_st = stats_block(smart_with_ret.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "v3")
        delta = v3_st["mean"] - rb_st["mean"] if not (np.isnan(v3_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        lines.append(
            f"{str(start):<12}{str(end):<12}{n_days:>6}"
            f"{fmt_pct(rb_st['mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v2_st['mean']):>10}"
            f"{fmt_pct(v3_st['mean']):>10}"
            f"{fmt_pct(delta):>10}"
        )
    lines.append("")

    # 6. 历史 bull 持续期 (≥5 天) 验证不损害
    lines.append("=" * 100)
    lines.append(" 六、历史 bull 持续期 (≥5 天) 表现对比 (验证 V3 不损害)")
    lines.append("=" * 100)
    bull_episodes = find_regime_episodes(regime_df, "bull", min_days=5)
    lines.append(f"\n  bull 持续期数: {len(bull_episodes)}")
    lines.append(f"{'起始日':<12}{'结束日':<12}{'天数':>6}{'random':>10}{'V1':>10}{'V2':>10}{'V3':>10}{'V3-R':>10}")
    lines.append("-" * 80)
    for start, end in bull_episodes[:30]:  # 限制前 30 个
        n_days = (end - start).days
        rb_st = stats_block(random_baseline.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "rb")
        v1_st = stats_block(v1_with_ret.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "v1") if v1_with_ret is not None else {"mean": np.nan}
        v2_st = stats_block(v2_with_ret.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "v2") if v2_with_ret is not None else {"mean": np.nan}
        v3_st = stats_block(smart_with_ret.filter((pl.col("date") >= start) & (pl.col("date") <= end)), "v3")
        delta = v3_st["mean"] - rb_st["mean"] if not (np.isnan(v3_st["mean"]) or np.isnan(rb_st["mean"])) else np.nan
        lines.append(
            f"{str(start):<12}{str(end):<12}{n_days:>6}"
            f"{fmt_pct(rb_st['mean']):>10}"
            f"{fmt_pct(v1_st['mean']):>10}"
            f"{fmt_pct(v2_st['mean']):>10}"
            f"{fmt_pct(v3_st['mean']):>10}"
            f"{fmt_pct(delta):>10}"
        )
    lines.append("")

    # 7. V3 物种分布
    lines.append("=" * 100)
    lines.append(" 七、V3 picks 物种来源分布 (按 regime)")
    lines.append("=" * 100)
    lines.append(f"\n{'regime':<10}{'source':<14}{'n':>10}{'占比':>10}")
    lines.append("-" * 50)
    src_dist = smart_with_ret.group_by(["regime", "source"]).len().sort(["regime", "len"], descending=[False, True])
    regime_totals = smart_with_ret.group_by("regime").len().rename({"len": "total"})
    src_dist = src_dist.join(regime_totals, on="regime", how="left")
    for row in src_dist.iter_rows(named=True):
        pct = row["len"] / row["total"] * 100
        lines.append(f"{row['regime']:<10}{row['source']:<14}{row['len']:>10,}{pct:>9.1f}%")
    lines.append("")

    # 8. V3 推荐物种数 (endorsement) 分布
    lines.append("=" * 100)
    lines.append(" 八、V3 picks 推荐物种数分布 (按 regime)")
    lines.append("=" * 100)
    lines.append(f"\n{'regime':<10}{'n_endorse':>10}{'n_picks':>10}{'mean':>10}{'win':>10}")
    lines.append("-" * 50)
    endo_dist = smart_with_ret.group_by(["regime", "n_endorsements"]).agg(
        pl.len().alias("n_picks"),
        pl.col("fwd_ret_5d").mean().alias("mean"),
        (pl.col("fwd_ret_5d") > 0).mean().alias("win"),
    ).sort(["regime", "n_endorsements"])
    for row in endo_dist.iter_rows(named=True):
        lines.append(
            f"{row['regime']:<10}{row['n_endorsements']:>10}"
            f"{row['n_picks']:>10,}"
            f"{fmt_pct(row['mean']):>10}"
            f"{fmt_pct(row['win']):>10}"
        )
    lines.append("")

    # 9. 总结
    lines.append("=" * 100)
    lines.append(" 九、总结")
    lines.append("=" * 100)
    sg_v3_overall = stats_block(smart_with_ret, "v3")
    rb_overall = stats_block(random_baseline, "random")
    delta_mean = sg_v3_overall["mean"] - rb_overall["mean"]
    lines.append(f"\n  V3 整体 vs random:")
    lines.append(f"    mean:    {fmt_pct(sg_v3_overall['mean'])}  vs  {fmt_pct(rb_overall['mean'])}  (Δ={fmt_pct(delta_mean)})")
    lines.append(f"    win:     {fmt_pct(sg_v3_overall['win_rate'])}  vs  {fmt_pct(rb_overall['win_rate'])}")
    lines.append(f"    big_dn:  {fmt_pct(sg_v3_overall['big_dn'])}  vs  {fmt_pct(rb_overall['big_dn'])}")

    for regime in ["bull", "sideways", "bear", "panic"]:
        sg_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v3")
        rb_st = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        d_mean = sg_st["mean"] - rb_st["mean"]
        d_win = sg_st["win_rate"] - rb_st["win_rate"]
        lines.append(f"\n  V3 在 {regime} regime vs random:")
        lines.append(f"    mean:    {fmt_pct(sg_st['mean'])}  vs  {fmt_pct(rb_st['mean'])}  (Δ={fmt_pct(d_mean)})")
        lines.append(f"    win:     {fmt_pct(sg_st['win_rate'])}  vs  {fmt_pct(rb_st['win_rate'])}  (Δ={fmt_pct(d_win)})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    smart_df.write_parquet(str(SMART_GATED_V3_PARQUET))
    log(f"  V3 picks: {SMART_GATED_V3_PARQUET}")


if __name__ == "__main__":
    main()
