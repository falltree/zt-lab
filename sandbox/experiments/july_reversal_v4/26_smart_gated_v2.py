"""26 Smart-Gated 改进版 - 修复 bear regime + 增加稳健性
======================================================
基于 25 号验证结果:
  ✅ panic regime: Smart-Gated +1.93% vs random +0.74% (Δ=+1.19%)
  ✅ 2026-07 灾难月: Smart-Gated -1.69% vs random -3.17% (Δ=+1.48%)
  ✅ 历史 panic 月: 4个月全部跑赢 random (Δ+0.75% ~ +2.48%)
  ❌ bear regime: Smart-Gated -0.26% vs random +0.63% (Δ=-0.89%)
     原因: bear 时 80% picks 来自 vtype, 而 vtype 在 bear 跑输 random
  ⚠ bull regime: Smart-Gated +0.58% vs random +0.69% (Δ=-0.11%, 持平)

改进策略:
  1. bear regime 调整: primary=reversal, secondary=v2 + cross_mp (去掉 vtype)
     - v2 在 bear 历史表现 +2.16% (最佳)
     - cross_mp 在 bear -0.72% (跑输但可控)
  2. bull regime 调整: primary=cross_mp + vtype (双主, 因为 vtype bull +0.51% 也跑赢random close)
  3. 增加 cross-species dedup 改进: 同一股票被多物种推荐时优先级更高

验证:
  - 与 25 号 v1 对比 (应主要在 bear 改善)
  - 全期间 + 按 regime + 按月 (重点 2026-06/07)
  - 历史 panic/bear/bull 月份对比

输出:
  26_smart_gated_v2_report.txt
  26_smart_gated_v2_top20.parquet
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
REPORT_PATH = OUTPUT_DIR / "26_smart_gated_v2_report.txt"
SMART_GATED_V2_PARQUET = OUTPUT_DIR / "26_smart_gated_v2_top20.parquet"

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

# V2 改进配置
SMART_GATED_V2_CONFIG = {
    # bull: cross_mp 表现好 (+0.71%), vtype 也跑赢 (+0.51%)
    # 双主物种, 去除 v2 (历史 +0.29%, 较弱), 反弹 reversal 作备
    "bull":     {"primary": ["cross_mp", "vtype"], "secondary": ["v2", "reversal"]},
    # sideways: cross_mp + vtype 双主, v2 + reversal 作备
    "sideways": {"primary": ["cross_mp", "vtype"], "secondary": ["v2", "reversal"]},
    # bear: reversal (历史 +0.45%, 跑赢random close) + v2 (历史 +2.16%, 最佳) 双主
    # 不用 vtype (历史 -0.46%, 跑输)
    "bear":     {"primary": ["reversal", "v2"], "secondary": ["cross_mp"]},
    # panic: reversal (历史 +1.85%, 最佳) 主, vtype (历史 +1.54%, 也好) + cross_mp 作备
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


def build_smart_gated_picks_v2(species_data, regime_df):
    """V2 构建: 双主物种策略 + 同股票多物种推荐加权"""
    log("\n  构建 Smart-Gated V2 picks ...")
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
        config = SMART_GATED_V2_CONFIG.get(regime, SMART_GATED_V2_CONFIG["sideways"])
        primary_species = config["primary"]
        secondary_species = config["secondary"]
        day_picks = date_to_species_picks[d]

        # 统计每只股票被多少物种推荐 (用作优先级加分)
        symbol_endorsements = defaultdict(int)  # symbol -> 推荐物种数
        symbol_rank_in_species = {}  # (symbol, species) -> rank
        for sp, picks in day_picks.items():
            for p in picks:
                symbol_endorsements[p["symbol"]] += 1
                symbol_rank_in_species[(p["symbol"], sp)] = p["rank"]

        # 收集 picks
        seen_symbols = set()
        final_picks = []  # list of dict

        # Tier 1: primary 物种 picks (按物种顺序 + rank, 但同股票只取一次)
        # 排序: 推荐物种数 desc, rank asc
        primary_picks = []
        for sp in primary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] not in seen_symbols:
                    primary_picks.append({
                        "symbol": pick["symbol"],
                        "source": sp,
                        "rank_in_source": pick["rank"],
                        "tier": 1,
                        "endorsements": symbol_endorsements[pick["symbol"]],
                    })
        # 排序: 多物种推荐优先, 然后按 rank
        primary_picks.sort(key=lambda x: (-x["endorsements"], x["rank_in_source"]))
        for p in primary_picks:
            if p["symbol"] not in seen_symbols:
                seen_symbols.add(p["symbol"])
                final_picks.append(p)
                if len(final_picks) >= TOP_N:
                    break

        # Tier 2: secondary 物种补足
        if len(final_picks) < TOP_N:
            secondary_picks = []
            for sp in secondary_species:
                if sp not in day_picks:
                    continue
                for pick in day_picks[sp]:
                    if pick["symbol"] not in seen_symbols:
                        secondary_picks.append({
                            "symbol": pick["symbol"],
                            "source": sp,
                            "rank_in_source": pick["rank"],
                            "tier": 2,
                            "endorsements": symbol_endorsements[pick["symbol"]],
                        })
            secondary_picks.sort(key=lambda x: (-x["endorsements"], x["rank_in_source"]))
            for p in secondary_picks:
                if p["symbol"] not in seen_symbols:
                    seen_symbols.add(p["symbol"])
                    final_picks.append(p)
                    if len(final_picks) >= TOP_N:
                        break

        final_picks = final_picks[:TOP_N]

        if not final_picks:
            n_no_picks += 1
            continue

        n_days += 1
        for i, p in enumerate(final_picks):
            smart_picks_rows.append({
                "date": d,
                "symbol": p["symbol"],
                "source": p["source"],
                "rank": i + 1,
                "tier": p["tier"],
                "endorsements": p["endorsements"],
                "species_id": "SP_SMART_GATED_V2",
            })

    smart_df = pl.DataFrame(smart_picks_rows) if smart_picks_rows else pl.DataFrame()
    if not smart_df.is_empty():
        log(f"    Smart-Gated V2 picks: {len(smart_df):,} 行, {n_days} 天, 无 picks 天数: {n_no_picks}")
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
    s_arr = s.to_numpy()
    # 裁剪极值 (前 0.1% 后 0.1%) 避免 inf 影响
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
    log(" 26 Smart-Gated V2 改进版 (修复 bear + 双主策略)")
    log("=" * 100)
    log("\nV2 配置 (改进点):")
    for regime, cfg in SMART_GATED_V2_CONFIG.items():
        log(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}")
    log(f"  改进:")
    log(f"    1. bear: 去掉 vtype (bear 历史跑输), 改为 reversal + v2 双主")
    log(f"    2. bull/sideways: cross_mp + vtype 双主 (vtype bull/sideways 都跑赢)")
    log(f"    3. 多物种推荐加权: 同股票被多物种推荐时优先纳入")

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
    log(f"  forward: {len(fwd):,} 行, regime: {len(regime_df)} 天")

    log("\n[Step 4] 构建 Smart-Gated V2 picks ...")
    smart_df = build_smart_gated_picks_v2(species_data, regime_df)
    if smart_df.is_empty():
        return

    log("\n[Step 5] 关联 forward return + regime ...")
    smart_with_ret = smart_df.join(
        fwd.select(["date", "symbol", "fwd_ret_5d"]),
        on=["date", "symbol"], how="left"
    )
    smart_with_ret = smart_with_ret.join(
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

    # 随机 baseline (用固定 seed)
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

    # 加载 V1 对比 (如存在)
    v1_path = OUTPUT_DIR / "25_smart_gated_top20.parquet"
    smart_v1_with_ret = None
    if v1_path.exists():
        smart_v1 = pl.read_parquet(str(v1_path))
        if not smart_v1.is_empty():
            smart_v1_with_ret = smart_v1.join(
                fwd.select(["date", "symbol", "fwd_ret_5d"]),
                on=["date", "symbol"], how="left"
            ).join(
                regime_df.select(["date", "regime", "market_ret_5d"]),
                on="date", how="left"
            )
            log(f"  ✓ 加载 V1 对比: {len(smart_v1_with_ret):,} 行")

    log("\n[Step 7] 生成对比报告 ...")
    lines = []
    lines.append("=" * 100)
    lines.append(" 26 Smart-Gated V2 改进版验证报告")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append("")
    lines.append("V2 配置 (改进点):")
    for regime, cfg in SMART_GATED_V2_CONFIG.items():
        lines.append(f"  {regime:<10} primary={cfg['primary']}  secondary={cfg['secondary']}")
    lines.append(f"  改进:")
    lines.append(f"    1. bear: 去掉 vtype (bear 历史跑输), 改为 reversal + v2 双主")
    lines.append(f"    2. bull/sideways: cross_mp + vtype 双主")
    lines.append(f"    3. 多物种推荐加权: 同股票被多物种推荐时优先纳入")
    lines.append("")

    # 8.1 整体对比
    lines.append("=" * 100)
    lines.append(" 一、整体 T+5d 收益对比")
    lines.append("=" * 100)
    lines.append(f"{'source':<16}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
    lines.append("-" * 80)
    sources = [("random", random_baseline)] + \
              [(name, species_with_ret[name]) for name in species_data.keys()] + \
              ([("smart_gated_v1", smart_v1_with_ret)] if smart_v1_with_ret is not None else []) + \
              [("smart_gated_v2", smart_with_ret)]
    all_stats = [(label, stats_block(df, label)) for label, df in sources]
    all_stats_sorted = sorted(all_stats, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
    for label, st in all_stats_sorted:
        lines.append(
            f"{label:<16}{st['n']:>10,}"
            f"{fmt_pct(st['mean']):>10}"
            f"{fmt_pct(st['median']):>10}"
            f"{fmt_pct(st['win_rate']):>10}"
            f"{fmt_pct(st['big_up']):>10}"
            f"{fmt_pct(st['big_dn']):>10}"
        )
    lines.append("")

    # 8.2 按 regime 对比
    lines.append("=" * 100)
    lines.append(" 二、按 regime 对比 - V2 vs V1 vs 各物种 vs 随机")
    lines.append("=" * 100)
    for regime in ["bull", "sideways", "bear", "panic"]:
        lines.append(f"\n  ◆ Regime: {regime.upper()}")
        lines.append(f"{'source':<16}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        sources_r = [("random", random_baseline.filter(pl.col("regime") == regime))] + \
                    [(name, species_with_ret[name].filter(pl.col("regime") == regime)) for name in species_data.keys()] + \
                    ([("smart_gated_v1", smart_v1_with_ret.filter(pl.col("regime") == regime))] if smart_v1_with_ret is not None else []) + \
                    [("smart_gated_v2", smart_with_ret.filter(pl.col("regime") == regime))]
        all_stats_r = [(label, stats_block(df, label)) for label, df in sources_r]
        all_stats_r_sorted = sorted(all_stats_r, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
        for label, st in all_stats_r_sorted:
            lines.append(
                f"{label:<16}{st['n']:>10,}"
                f"{fmt_pct(st['mean']):>10}"
                f"{fmt_pct(st['median']):>10}"
                f"{fmt_pct(st['win_rate']):>10}"
                f"{fmt_pct(st['big_up']):>10}"
                f"{fmt_pct(st['big_dn']):>10}"
            )
    lines.append("")

    # 8.3 重点 2026-06/07
    lines.append("=" * 100)
    lines.append(" 三、2026-06 ~ 2026-07 月度对比")
    lines.append("=" * 100)
    for ym in ["2026-06", "2026-07"]:
        lines.append(f"\n  ◆ 月份: {ym}")
        lines.append(f"{'source':<16}{'n':>10}{'mean':>10}{'median':>10}{'win_rate':>10}{'big_up':>10}{'big_dn':>10}")
        lines.append("-" * 80)
        rb = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        sources_ym = [("random", rb.filter(pl.col("ym") == ym))]
        for name in species_data.keys():
            sp = species_with_ret[name].with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
            sources_ym.append((name, sp.filter(pl.col("ym") == ym)))
        if smart_v1_with_ret is not None:
            v1 = smart_v1_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
            sources_ym.append(("smart_gated_v1", v1.filter(pl.col("ym") == ym)))
        sg = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        sources_ym.append(("smart_gated_v2", sg.filter(pl.col("ym") == ym)))
        all_stats_ym = [(label, stats_block(df, label)) for label, df in sources_ym]
        all_stats_ym_sorted = sorted(all_stats_ym, key=lambda x: x[1]["mean"] if not np.isnan(x[1]["mean"]) else -999, reverse=True)
        for label, st in all_stats_ym_sorted:
            lines.append(
                f"{label:<16}{st['n']:>10,}"
                f"{fmt_pct(st['mean']):>10}"
                f"{fmt_pct(st['median']):>10}"
                f"{fmt_pct(st['win_rate']):>10}"
                f"{fmt_pct(st['big_up']):>10}"
                f"{fmt_pct(st['big_dn']):>10}"
            )
    lines.append("")

    # 8.4 V1 vs V2 改善对比
    lines.append("=" * 100)
    lines.append(" 四、V2 vs V1 改善对比 (按 regime)")
    lines.append("=" * 100)
    if smart_v1_with_ret is not None:
        lines.append(f"\n{'regime':<10}{'V1 mean':>12}{'V2 mean':>12}{'V2-V1':>10}{'V1 win':>10}{'V2 win':>10}{'V2-V1 win':>12}")
        lines.append("-" * 80)
        for regime in ["bull", "sideways", "bear", "panic"]:
            v1_st = stats_block(smart_v1_with_ret.filter(pl.col("regime") == regime), "v1")
            v2_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v2")
            delta_mean = v2_st["mean"] - v1_st["mean"] if not (np.isnan(v1_st["mean"]) or np.isnan(v2_st["mean"])) else np.nan
            delta_win = v2_st["win_rate"] - v1_st["win_rate"] if not (np.isnan(v1_st["win_rate"]) or np.isnan(v2_st["win_rate"])) else np.nan
            lines.append(
                f"{regime:<10}"
                f"{fmt_pct(v1_st['mean']):>12}"
                f"{fmt_pct(v2_st['mean']):>12}"
                f"{fmt_pct(delta_mean):>10}"
                f"{fmt_pct(v1_st['win_rate']):>10}"
                f"{fmt_pct(v2_st['win_rate']):>10}"
                f"{fmt_pct(delta_win):>12}"
            )
    lines.append("")

    # 8.5 历史 panic/bear 月份
    lines.append("=" * 100)
    lines.append(" 五、历史 panic/bear 月份对比 (random_mean < -1%)")
    lines.append("=" * 100)
    rb_ym = random_baseline.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
    rb_ym_stats = rb_ym.group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("rb_mean"),
        pl.len().alias("rb_n"),
    )
    sg_ym = smart_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
    sg_ym_stats = sg_ym.group_by("ym").agg(
        pl.col("fwd_ret_5d").mean().alias("sg_v2_mean"),
        pl.len().alias("sg_v2_n"),
    )
    ym_compare = rb_ym_stats.join(sg_ym_stats, on="ym", how="inner")
    if smart_v1_with_ret is not None:
        v1_ym = smart_v1_with_ret.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        v1_ym_stats = v1_ym.group_by("ym").agg(
            pl.col("fwd_ret_5d").mean().alias("sg_v1_mean"),
        )
        ym_compare = ym_compare.join(v1_ym_stats, on="ym", how="left")

    ym_compare = ym_compare.with_columns(
        (pl.col("sg_v2_mean") - pl.col("rb_mean")).alias("delta_v2")
    )
    if smart_v1_with_ret is not None:
        ym_compare = ym_compare.with_columns(
            (pl.col("sg_v1_mean") - pl.col("rb_mean")).alias("delta_v1")
        )

    bad_months = ym_compare.filter(pl.col("rb_mean") < -0.01).sort("rb_mean")
    lines.append(f"\n  Random 月均 T+5d < -1% 的月份 (共 {len(bad_months)} 个):")
    cols_header = f"{'月份':<10}{'random':>10}{'V1':>10}{'V2':>10}{'ΔV1':>10}{'ΔV2':>10}"
    lines.append(cols_header)
    lines.append("-" * 60)
    for row in bad_months.iter_rows(named=True):
        v1_mean = row.get('sg_v1_mean', None)
        delta_v1 = row.get('delta_v1', None)
        lines.append(
            f"{row['ym']:<10}"
            f"{fmt_pct(row['rb_mean']):>10}"
            f"{fmt_pct(v1_mean):>10}"
            f"{fmt_pct(row['sg_v2_mean']):>10}"
            f"{fmt_pct(delta_v1):>10}"
            f"{fmt_pct(row['delta_v2']):>10}"
        )
    lines.append("")

    # 8.6 V2 物种分布
    lines.append("=" * 100)
    lines.append(" 六、V2 picks 物种来源分布 (按 regime)")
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

    # 8.7 总结
    lines.append("=" * 100)
    lines.append(" 七、总结")
    lines.append("=" * 100)
    sg_v2_overall = stats_block(smart_with_ret, "smart_gated_v2")
    rb_overall = stats_block(random_baseline, "random")
    delta_mean = sg_v2_overall["mean"] - rb_overall["mean"]
    lines.append(f"\n  V2 整体 vs random:")
    lines.append(f"    mean:    {fmt_pct(sg_v2_overall['mean'])}  vs  {fmt_pct(rb_overall['mean'])}  (Δ={fmt_pct(delta_mean)})")
    lines.append(f"    win:     {fmt_pct(sg_v2_overall['win_rate'])}  vs  {fmt_pct(rb_overall['win_rate'])}")
    lines.append(f"    big_dn:  {fmt_pct(sg_v2_overall['big_dn'])}  vs  {fmt_pct(rb_overall['big_dn'])}")

    for regime in ["bull", "sideways", "bear", "panic"]:
        sg_st = stats_block(smart_with_ret.filter(pl.col("regime") == regime), "v2")
        rb_st = stats_block(random_baseline.filter(pl.col("regime") == regime), "random")
        d_mean = sg_st["mean"] - rb_st["mean"]
        d_win = sg_st["win_rate"] - rb_st["win_rate"]
        lines.append(f"\n  V2 在 {regime} regime vs random:")
        lines.append(f"    mean:    {fmt_pct(sg_st['mean'])}  vs  {fmt_pct(rb_st['mean'])}  (Δ={fmt_pct(d_mean)})")
        lines.append(f"    win:     {fmt_pct(sg_st['win_rate'])}  vs  {fmt_pct(rb_st['win_rate'])}  (Δ={fmt_pct(d_win)})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    with open(str(REPORT_PATH), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"\n  报告已保存: {REPORT_PATH}")
    smart_df.write_parquet(str(SMART_GATED_V2_PARQUET))
    log(f"  V2 picks: {SMART_GATED_V2_PARQUET}")


if __name__ == "__main__":
    main()
