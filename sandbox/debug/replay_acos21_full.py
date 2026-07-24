"""
ACOS 2.1 完整Replay 2022-2026 — 多物种动态分配 + 正确上榜天数 + 每股主导物种
=============================================================================

按年分批处理，避免内存溢出。每年独立加载CS+raw数据，计算事件，逐日评分。

物种设计：
1. SP_HUNTER (猎手因子): 因子加权排名，偏好强势突破
2. SP_BREAKOUT (突破先锋): 事件驱动，偏好突破启动
3. SP_REVERSAL (反转猎手): 事件驱动，偏好超卖反弹
4. SP_CITIZEN (量价公民): 因子+事件混合，量价共振

市场轨迹分配：
- strong: Hunter 50%, Breakout 25%, Citizen 15%, Reversal 10%
- neutral: Hunter 45%, Citizen 20%, Breakout 15%, Reversal 20%
- weak: Hunter 30%, Reversal 30%, Citizen 25%, Breakout 15%

每只股票的主导物种 = 该股票在哪个物种中归一化得分最高
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import gc
import polars as pl
import numpy as np
from pathlib import Path
from datetime import date
from core.path_guard import PathGuard

# ============================================================
# 物种定义
# ============================================================

HUNTER_WEIGHTS = {
    "ub": 1.5, "bb": 1.5, "band_width": 1.0,
    "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
}

BREAKOUT_EVENTS = {
    "bb_brk_0.5_up": 3.0, "bb_brk_0.8_up": 4.0,
    "rsi1_brk_70_up": 2.5, "k_brk_80_up": 2.5,
    "cci_brk_100_up": 2.5, "macd_brk_0_up": 2.0,
    "mavol5_x_mavol35_golden": 2.5, "vol_x_mavol5_golden": 2.0,
    "band_width_EXPANDING": 2.0, "band_width_SQUEEZE_to_EXPANDING": 3.0,
    "bb_ABOVE": 1.5, "pdi_TRENDING": 1.5,
    "dif_POSITIVE": 1.5, "macd_POSITIVE": 1.5,
}

REVERSAL_EVENTS = {
    "rsi1_brk_20_up": 2.5, "rsi1_brk_30_up": 2.0,
    "rsi2_brk_20_up": 2.0, "k_brk_20_up": 2.0,
    "cci_brk_-100_up": 2.5, "cci_brk_0_up": 1.5,
    "bb_BELOW": 1.5, "dif_NEGATIVE": 1.0, "dea_NEGATIVE": 1.0,
    "bb_BELOW_to_NEUTRAL": 2.0, "dif_NEGATIVE_to_NEUTRAL": 1.5,
    "macd_NEGATIVE_to_NEUTRAL": 1.5,
    "cci_OVERSOLD_to_NEUTRAL": 2.0, "d_OVERSOLD_to_NEUTRAL": 1.5,
    "mavol5_RISING": 1.0, "vol_x_mavol5_golden": 1.5,
}

CITIZEN_WEIGHTS = {
    "vol": 1.5, "mavol5": 1.4, "mavol35": 1.2,
    "dif": 1.2, "macd": 1.2, "rsi1": 1.0, "k": 1.1, "cci": 1.0,
    "qd": 1.5, "sd": 1.3, "zd": 1.3,
}

MARKET_SPECIES_WEIGHTS = {
    "strong":   {"SP_HUNTER": 0.50, "SP_BREAKOUT": 0.25, "SP_CITIZEN": 0.15, "SP_REVERSAL": 0.10},
    "neutral":  {"SP_HUNTER": 0.45, "SP_CITIZEN": 0.20, "SP_BREAKOUT": 0.15, "SP_REVERSAL": 0.20},
    "weak":     {"SP_HUNTER": 0.30, "SP_REVERSAL": 0.30, "SP_CITIZEN": 0.25, "SP_BREAKOUT": 0.15},
}

SPECIES_NAMES = {
    "SP_HUNTER": "猎手因子",
    "SP_BREAKOUT": "突破先锋",
    "SP_REVERSAL": "反转猎手",
    "SP_CITIZEN": "量价公民",
}

SCORE_COL_MAP = {
    "SP_HUNTER": "hunter_score",
    "SP_BREAKOUT": "breakout_score",
    "SP_REVERSAL": "reversal_score",
    "SP_CITIZEN": "citizen_score",
}

PRED_DIR = Path("/home/falltree/zt-lab/storage/predictions")
ACOS21_DIR = PRED_DIR / "acos21"

# 加载名称映射
name_map_path = PathGuard.get_meta_path() / "symbol_name_map.parquet"
name_map = {}
if name_map_path.exists():
    nm = pl.read_parquet(str(name_map_path))
    if "symbol" in nm.columns and "name" in nm.columns:
        name_map = dict(nm.select("symbol", "name").iter_rows())

print("=" * 80)
print("ACOS 2.1 完整Replay 2022-2026 — 多物种动态分配 + 每股主导物种")
print("=" * 80)


# ============================================================
# 物种评分函数
# ============================================================

def score_factor_rank(day_data, weights):
    avail = {f: w for f, w in weights.items() if f in day_data.columns}
    if not avail:
        return None
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        if w < 0:
            rank_exprs.append((1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w)
        else:
            rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    return pl.sum_horizontal(rank_exprs) / sum(w_list)


def score_event(day_events, event_weights, score_name):
    avail = {ev: w for ev, w in event_weights.items() if ev in day_events.columns}
    if not avail:
        return None
    score_exprs = [(pl.col(ev).fill_null(0.0) * w).alias(f"_s_{ev}") for ev, w in avail.items()]
    scored = day_events.with_columns(score_exprs)
    sc_cols = [c for c in scored.columns if c.startswith("_s_")]
    scored = scored.with_columns(pl.sum_horizontal(sc_cols).alias(score_name))
    return scored.select("symbol", pl.col(score_name))


# ============================================================
# 按年处理
# ============================================================

YEARS = [2022, 2023, 2024, 2025, 2026]

# 全局收集所有日期的top20结果
all_top20_syms = {}
all_top20_scores = {}
all_top20_sp_list = {}
all_top20_env = {}
all_trading_days = []  # 全部交易日列表

for year in YEARS:
    print(f"\n{'='*80}")
    print(f"处理 {year} 年")
    print(f"{'='*80}")

    # 加载CS数据
    print(f"  加载CS数据...")
    cs_base = PathGuard.get_cs_path("daily")
    cs_dfs = []
    for month_dir in sorted(cs_base.glob(f"year={year}/month=*")):
        for f in month_dir.glob("*.parquet"):
            try:
                cs_dfs.append(pl.read_parquet(str(f)))
            except:
                pass
    if not cs_dfs:
        print(f"  {year}年无CS数据，跳过")
        continue
    cs_all = pl.concat(cs_dfs).unique(subset=["date", "symbol"])
    del cs_dfs; gc.collect()

    # 加载raw close
    print(f"  加载raw close...")
    raw_base = PathGuard.get_raw_path("daily")
    raw_dfs = []
    for month_dir in sorted(raw_base.glob(f"year={year}/month=*")):
        for f in month_dir.glob("*.parquet"):
            try:
                raw_dfs.append(pl.read_parquet(str(f)).select(["symbol", "date", "close"]))
            except:
                pass
    if not raw_dfs:
        print(f"  {year}年无raw数据，跳过")
        del cs_all; gc.collect()
        continue
    raw_all = pl.concat(raw_dfs).unique(subset=["date", "symbol"])
    del raw_dfs; gc.collect()

    cs_with_price = cs_all.join(
        raw_all.rename({"close": "close_price"}),
        on=["symbol", "date"],
        how="left"
    ).filter(pl.col("close_price").is_not_null() & (pl.col("close_price") > 0))
    del cs_all, raw_all; gc.collect()

    trading_days = sorted(cs_with_price["date"].unique().to_list())
    print(f"  交易日: {trading_days[0]} ~ {trading_days[-1]}, 共{len(trading_days)}天")
    all_trading_days.extend(trading_days)

    # 计算增强事件宽表
    print(f"  计算增强事件宽表...")
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine

    # 用cs_with_price（有close_price）计算事件，但需要原始cs_all的因子列
    # 重新加载cs_all用于事件计算
    cs_base2 = PathGuard.get_cs_path("daily")
    cs_for_events_dfs = []
    for month_dir in sorted(cs_base2.glob(f"year={year}/month=*")):
        for f in month_dir.glob("*.parquet"):
            try:
                cs_for_events_dfs.append(pl.read_parquet(str(f)))
            except:
                pass
    cs_for_events = pl.concat(cs_for_events_dfs).unique(subset=["date", "symbol"])
    del cs_for_events_dfs; gc.collect()

    event_wide = EnhancedEventEngine.compute_events(cs_for_events)
    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})
    del cs_for_events; gc.collect()

    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
    print(f"  事件宽表: {len(event_wide)} rows, {len(ev_cols)} event columns")

    # 合并到CS
    cs_events = cs_with_price.join(event_wide, on=["date", "symbol"], how="left")
    del event_wide; gc.collect()
    for c in ev_cols:
        if c not in cs_events.columns:
            cs_events = cs_events.with_columns(pl.lit(0.0).cast(pl.Float32).alias(c))
        else:
            cs_events = cs_events.with_columns(pl.col(c).fill_null(0.0))

    # 计算市场环境
    print(f"  计算市场轨迹...")
    mkt_daily = (
        cs_with_price.sort(["symbol", "date"])
        .with_columns((pl.col("close_price").pct_change().over("symbol")).alias("daily_ret"))
        .filter(pl.col("daily_ret").is_not_null())
        .group_by("date")
        .agg([
            (pl.col("daily_ret") > 0).sum().alias("advancing"),
            pl.len().alias("total"),
        ])
        .with_columns(
            (pl.col("advancing") / pl.col("total") * 100).rolling_mean(5).alias("advance_pct_5d")
        )
        .sort("date")
        .with_columns(
            pl.when(pl.col("advance_pct_5d") > 60).then(pl.lit("strong"))
             .when(pl.col("advance_pct_5d") < 40).then(pl.lit("weak"))
             .otherwise(pl.lit("neutral")).alias("market_env")
        )
    )
    mkt_env_map = dict(zip(mkt_daily["date"].to_list(), mkt_daily["market_env"].to_list()))
    del mkt_daily; gc.collect()

    # 逐日多物种评分
    print(f"  逐日多物种动态选股...")
    for day_idx, day in enumerate(trading_days):
        day_data = cs_events.filter(pl.col("date") == day)
        if len(day_data) < 100:
            continue

        env = mkt_env_map.get(day, "neutral")
        species_weights = MARKET_SPECIES_WEIGHTS.get(env, MARKET_SPECIES_WEIGHTS["neutral"])

        day_events = day_data.select(["date", "symbol"] + [c for c in ev_cols if c in day_data.columns])

        species_scores = {}

        hunter_expr = score_factor_rank(day_data, HUNTER_WEIGHTS)
        if hunter_expr is not None:
            species_scores["SP_HUNTER"] = day_data.select(pl.col("symbol"), hunter_expr.alias("hunter_score"))

        breakout_scored = score_event(day_events, BREAKOUT_EVENTS, "breakout_score")
        if breakout_scored is not None:
            species_scores["SP_BREAKOUT"] = breakout_scored

        reversal_scored = score_event(day_events, REVERSAL_EVENTS, "reversal_score")
        if reversal_scored is not None:
            species_scores["SP_REVERSAL"] = reversal_scored

        citizen_expr = score_factor_rank(day_data, CITIZEN_WEIGHTS)
        if citizen_expr is not None:
            species_scores["SP_CITIZEN"] = day_data.select(pl.col("symbol"), citizen_expr.alias("citizen_score"))

        if not species_scores:
            continue

        merged = day_data.select("symbol")
        for sid, sdf in species_scores.items():
            merged = merged.join(sdf, on="symbol", how="left")

        # 归一化
        norm_cols = {}
        for sid in species_scores:
            col = SCORE_COL_MAP.get(sid, f"{sid.split('_')[1].lower()}_score")
            norm_col = f"{col}_norm"
            norm_cols[sid] = norm_col
            if col in merged.columns:
                min_val = merged.select(pl.col(col).min()).item() or 0
                max_val = merged.select(pl.col(col).max()).item() or 1
                if max_val > min_val:
                    merged = merged.with_columns(((pl.col(col) - min_val) / (max_val - min_val)).alias(norm_col))
                else:
                    merged = merged.with_columns(pl.lit(0.5).alias(norm_col))

        # 加权融合
        fusion_exprs = []
        for sid, weight in species_weights.items():
            norm_col = norm_cols.get(sid)
            if norm_col and norm_col in merged.columns:
                fusion_exprs.append(pl.col(norm_col).fill_null(0.0) * weight)
        if not fusion_exprs:
            continue

        merged = merged.with_columns(pl.sum_horizontal(fusion_exprs).alias("fusion_score"))

        top20 = merged.sort("fusion_score", descending=True).head(20)
        symbols = top20["symbol"].to_list()
        scores = top20["fusion_score"].to_list()

        # 每只股票的主导物种
        per_stock_species = []
        for sym in symbols:
            best_sid = None
            best_norm = -1.0
            for sid in species_scores:
                norm_col = norm_cols.get(sid)
                if norm_col and norm_col in top20.columns:
                    val = top20.filter(pl.col("symbol") == sym).select(pl.col(norm_col)).item()
                    if (val or 0.0) > best_norm:
                        best_norm = val or 0.0
                        best_sid = sid
            per_stock_species.append(best_sid or "SP_HUNTER")

        date_str = str(day).replace("-", "")
        all_top20_syms[date_str] = symbols
        all_top20_scores[date_str] = scores
        all_top20_sp_list[date_str] = per_stock_species
        all_top20_env[date_str] = env

        if day_idx % 20 == 0:
            sp_counts = {}
            for s in per_stock_species:
                sp_counts[s] = sp_counts.get(s, 0) + 1
            print(f"    {day}: env={env} species={sp_counts}")

    # 释放内存
    del cs_with_price, cs_events, mkt_env_map
    gc.collect()
    print(f"  {year}年处理完成")

# ============================================================
# 计算上榜天数并保存
# ============================================================
print(f"\n{'='*80}")
print(f"计算上榜天数并保存 ({len(all_top20_syms)} dates)")
print(f"{'='*80}")

# 构建日期→symbols映射
date_sym_map = {}
for date_str, syms in all_top20_syms.items():
    for sym in syms:
        if sym not in date_sym_map:
            date_sym_map[sym] = set()
        date_sym_map[sym].add(date_str)

# 交易日列表（字符串格式）
trading_day_strs = [str(d).replace("-", "") for d in all_trading_days]

all_top20_rows = []
saved_count = 0

for day_idx, day in enumerate(all_trading_days):
    date_str = str(day).replace("-", "")
    if date_str not in all_top20_syms:
        continue

    symbols = all_top20_syms[date_str]
    scores = all_top20_scores[date_str]
    per_stock_species = all_top20_sp_list[date_str]
    env = all_top20_env[date_str]

    # 计算上榜天数（最近20个交易日）
    recent_dates = trading_day_strs[max(0, day_idx - 19):day_idx + 1]

    is_new_list = []
    consecutive_list = []
    total_list = []

    for sym in symbols:
        hist_dates = date_sym_map.get(sym, set())
        total = sum(1 for d in recent_dates if d in hist_dates)
        consecutive = 0
        for d in reversed(recent_dates):
            if d in hist_dates:
                consecutive += 1
            else:
                break
        is_new_list.append(total == 1)
        consecutive_list.append(consecutive)
        total_list.append(total)

    top20_rows = pl.DataFrame({
        "symbol": symbols,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "regime": [env] * len(symbols),
        "species_id": per_stock_species,
        "species_name": [SPECIES_NAMES.get(s, s) for s in per_stock_species],
        "contributing_species": [str(list(MARKET_SPECIES_WEIGHTS.get(env, {}).keys()))] * len(symbols),
        "name": [name_map.get(s, "") for s in symbols],
        "is_new": is_new_list,
        "consecutive_days": consecutive_list,
        "total_days": total_list,
        "date": [str(day)] * len(symbols),
    })

    # 保存单日文件
    output_dir = ACOS21_DIR / date_str
    PathGuard.ensure_dir(output_dir)
    PathGuard.write_parquet(top20_rows.drop("date"), output_dir / "top20.parquet")

    all_top20_rows.append(top20_rows)
    saved_count += 1

    if saved_count % 100 == 0:
        print(f"  已保存 {saved_count}/{len(all_top20_syms)} 日期")

# 保存top20_all.parquet
if all_top20_rows:
    top20_all = pl.concat(all_top20_rows, how="diagonal_relaxed")
    PathGuard.write_parquet(top20_all, ACOS21_DIR / "top20_all.parquet")
    print(f"  top20_all.parquet: {len(top20_all)} rows")

# ============================================================
# 汇总统计
# ============================================================
print(f"\n{'='*80}")
print("Replay结果汇总")
print(f"{'='*80}")

# 物种分布统计
print(f"\n物种分布统计:")
sp_total = {}
for date_str, sp_list in all_top20_sp_list.items():
    for s in sp_list:
        sp_total[s] = sp_total.get(s, 0) + 1
total_entries = sum(sp_total.values())
for sid, cnt in sorted(sp_total.items(), key=lambda x: -x[1]):
    print(f"  {sid:14s}: {cnt:6d} ({cnt/total_entries*100:.1f}%)")

# 按年统计物种分布
print(f"\n按年物种分布:")
for year in YEARS:
    year_prefix = str(year)
    sp_year = {}
    for date_str, sp_list in all_top20_sp_list.items():
        if date_str.startswith(year_prefix):
            for s in sp_list:
                sp_year[s] = sp_year.get(s, 0) + 1
    if sp_year:
        total_y = sum(sp_year.values())
        parts = [f"{sid.split('_')[1][:4]}:{cnt/total_y*100:.0f}%" for sid, cnt in sorted(sp_year.items(), key=lambda x: -x[1])]
        print(f"  {year}: {' '.join(parts)}")

# 验证几个关键日期
for check_date in ["20260616", "20260610", "20250106", "20240102"]:
    print(f"\n验证上榜天数（{check_date}）:")
    fpath = ACOS21_DIR / check_date / "top20.parquet"
    if fpath.exists():
        df = pl.read_parquet(str(fpath))
        for row in list(df.iter_rows(named=True))[:5]:
            name = row.get("name", "")
            sym = row["symbol"]
            sp = row["species_id"]
            cd = row["consecutive_days"]
            td = row["total_days"]
            print(f"  {sym} {name:8s} {sp:14s} {cd}d/total{td}d")
    else:
        print(f"  {check_date} 不存在")

print("\nDone!")
