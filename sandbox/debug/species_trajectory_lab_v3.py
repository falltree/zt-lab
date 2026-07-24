"""
物种轨迹实验室 v3 — 评估每个物种与市场轨迹的关系
===================================================

对4个物种（SP_HUNTER, SP_BREAKOUT, SP_REVERSAL, SP_CITIZEN）分别：
1. 独立计算每日top20
2. 跟踪T+5实际收益
3. 与市场轨迹（strong/neutral/weak）关联
4. 输出每个物种在不同市场环境下的实际表现

目标：找出每个物种最适合的市场环境，用于动态物种选择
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
# 物种定义（与replay_acos21_full.py一致）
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

SPECIES_CONFIG = {
    "SP_HUNTER":   {"type": "factor", "weights": HUNTER_WEIGHTS, "name": "猎手因子"},
    "SP_BREAKOUT": {"type": "event",  "weights": BREAKOUT_EVENTS, "name": "突破先锋"},
    "SP_REVERSAL": {"type": "event",  "weights": REVERSAL_EVENTS, "name": "反转猎手"},
    "SP_CITIZEN":  {"type": "factor", "weights": CITIZEN_WEIGHTS, "name": "量价公民"},
}

# ============================================================
# 评分函数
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
# 主流程
# ============================================================

print("=" * 80)
print("物种轨迹实验室 v3 — 物种×市场轨迹 实际收益评估")
print("=" * 80)

# 加载名称映射
name_map_path = PathGuard.get_meta_path() / "symbol_name_map.parquet"
name_map = {}
if name_map_path.exists():
    nm = pl.read_parquet(str(name_map_path))
    if "symbol" in nm.columns and "name" in nm.columns:
        name_map = dict(nm.select("symbol", "name").iter_rows())

# 全局收集
all_species_daily = {}  # {species_id: [(date, symbols, scores)]}
all_market_env = {}     # {date: env}
all_trading_days = []

YEARS = [2022, 2023, 2024, 2025, 2026]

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
    all_market_env.update(mkt_env_map)
    del mkt_daily; gc.collect()

    # 逐日对每个物种独立评分
    print(f"  逐日物种独立评分...")
    for day_idx, day in enumerate(trading_days):
        day_data = cs_events.filter(pl.col("date") == day)
        if len(day_data) < 100:
            continue

        day_events = day_data.select(["date", "symbol"] + [c for c in ev_cols if c in day_data.columns])

        for sid, config in SPECIES_CONFIG.items():
            if config["type"] == "factor":
                expr = score_factor_rank(day_data, config["weights"])
                if expr is not None:
                    scored = day_data.select(pl.col("symbol"), expr.alias("score"))
                    top20 = scored.sort("score", descending=True).head(20)
                    if sid not in all_species_daily:
                        all_species_daily[sid] = []
                    all_species_daily[sid].append((day, top20["symbol"].to_list(), top20["score"].to_list()))
            else:  # event
                scored = score_event(day_events, config["weights"], "score")
                if scored is not None:
                    top20 = scored.sort("score", descending=True).head(20)
                    if sid not in all_species_daily:
                        all_species_daily[sid] = []
                    all_species_daily[sid].append((day, top20["symbol"].to_list(), top20["score"].to_list()))

        if day_idx % 50 == 0:
            print(f"    {day}: done ({day_idx+1}/{len(trading_days)})")

    # 释放内存
    del cs_with_price, cs_events, mkt_env_map
    gc.collect()
    print(f"  {year}年处理完成")

# ============================================================
# 计算T+5实际收益
# ============================================================
print(f"\n{'='*80}")
print("计算T+5实际收益")
print(f"{'='*80}")

# 加载全部raw close用于T+5计算
print("  加载全部raw close...")
raw_base = PathGuard.get_raw_path("daily")
raw_all_dfs = []
for year_dir in sorted(raw_base.glob("year=*")):
    for month_dir in sorted(year_dir.glob("month=*")):
        for f in month_dir.glob("*.parquet"):
            try:
                raw_all_dfs.append(pl.read_parquet(str(f)).select(["symbol", "date", "close"]))
            except:
                pass
raw_all = pl.concat(raw_all_dfs).unique(subset=["date", "symbol"])
del raw_all_dfs; gc.collect()

# 价格查找表
price_map = {}
for row in raw_all.iter_rows(named=True):
    key = (row["symbol"], row["date"])
    price_map[key] = row["close"]
del raw_all; gc.collect()

trading_days_sorted = sorted(all_trading_days)
td_index = {d: i for i, d in enumerate(trading_days_sorted)}

print(f"  价格表: {len(price_map)} entries, {len(trading_days_sorted)} trading days")

# 对每个物种计算T+5收益
species_results = {}

for sid, daily_list in all_species_daily.items():
    print(f"\n  计算 {sid} T+5收益...")
    results = []
    
    for day, symbols, scores in daily_list:
        day_idx = td_index.get(day)
        if day_idx is None or day_idx + 5 >= len(trading_days_sorted):
            continue
        
        future_day = trading_days_sorted[day_idx + 5]
        env = all_market_env.get(day, "neutral")
        
        returns = []
        for sym in symbols:
            cur = price_map.get((sym, day))
            fut = price_map.get((sym, future_day))
            if cur and fut and cur > 0:
                returns.append((fut - cur) / cur * 100)
        
        if returns:
            results.append({
                "date": str(day),
                "species": sid,
                "env": env,
                "mean_ret": float(np.mean(returns)),
                "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                "n": len(returns),
            })
    
    species_results[sid] = results
    if results:
        df = pl.DataFrame(results)
        print(f"    {sid}: {len(df)} days, 均收益={df['mean_ret'].mean():+.2f}%, 胜率={df['win_rate'].mean():.1f}%")

# ============================================================
# 物种×市场轨迹 分析
# ============================================================
print(f"\n{'='*80}")
print("物种×市场轨迹 实际收益分析")
print(f"{'='*80}")

all_rows = []
for sid, results in species_results.items():
    all_rows.extend(results)

if not all_rows:
    print("无结果")
    sys.exit(1)

all_df = pl.DataFrame(all_rows)

# 总体对比
print(f"\n--- 总体 ---")
print(f"{'物种':14s} {'均收益':>10s} {'胜率':>8s} {'样本':>8s}")
print("-" * 45)
for sid in SPECIES_CONFIG:
    s_df = all_df.filter(pl.col("species") == sid)
    if s_df.is_empty():
        continue
    print(f"  {sid:14s} {s_df['mean_ret'].mean():+9.2f}% {s_df['win_rate'].mean():6.1f}% {len(s_df):8d}")

# 按市场环境
print(f"\n--- 按市场环境 ---")
for env in ["strong", "neutral", "weak"]:
    print(f"\n  [{env}]")
    print(f"  {'物种':14s} {'均收益':>10s} {'胜率':>8s} {'样本':>8s}")
    print(f"  " + "-" * 43)
    for sid in SPECIES_CONFIG:
        s_df = all_df.filter((pl.col("species") == sid) & (pl.col("env") == env))
        if s_df.is_empty():
            continue
        print(f"  {sid:14s} {s_df['mean_ret'].mean():+9.2f}% {s_df['win_rate'].mean():6.1f}% {len(s_df):8d}")

# 按年
print(f"\n--- 按年 ---")
for year in YEARS:
    print(f"\n  [{year}]")
    print(f"  {'物种':14s} {'均收益':>10s} {'胜率':>8s} {'样本':>8s}")
    print(f"  " + "-" * 43)
    for sid in SPECIES_CONFIG:
        s_df = all_df.filter((pl.col("species") == sid) & (pl.col("date").str.starts_with(str(year))))
        if s_df.is_empty():
            continue
        print(f"  {sid:14s} {s_df['mean_ret'].mean():+9.2f}% {s_df['win_rate'].mean():6.1f}% {len(s_df):8d}")

# 按年×市场环境
print(f"\n--- 按年×市场环境 ---")
for year in YEARS:
    print(f"\n  [{year}]")
    for env in ["strong", "neutral", "weak"]:
        parts = []
        for sid in SPECIES_CONFIG:
            s_df = all_df.filter(
                (pl.col("species") == sid) & 
                (pl.col("date").str.starts_with(str(year))) &
                (pl.col("env") == env)
            )
            if s_df.is_empty():
                continue
            parts.append(f"{sid.split('_')[1][:4]}={s_df['mean_ret'].mean():+.1f}%/{s_df['win_rate'].mean():.0f}%")
        if parts:
            print(f"    {env:8s}: {', '.join(parts)}")

# ============================================================
# 关键发现：哪个物种在哪个市场环境下最好
# ============================================================
print(f"\n{'='*80}")
print("关键发现：最优物种选择")
print(f"{'='*80}")

for env in ["strong", "neutral", "weak"]:
    env_df = all_df.filter(pl.col("env") == env)
    if env_df.is_empty():
        continue
    
    best_sid = None
    best_ret = -999
    for sid in SPECIES_CONFIG:
        s_df = env_df.filter(pl.col("species") == sid)
        if s_df.is_empty():
            continue
        mean_ret = s_df["mean_ret"].mean()
        if mean_ret > best_ret:
            best_ret = mean_ret
            best_sid = sid
    
    print(f"\n  {env:8s}: 最优物种={best_sid} (均收益={best_ret:+.2f}%)")
    
    # 排序所有物种
    ranked = []
    for sid in SPECIES_CONFIG:
        s_df = env_df.filter(pl.col("species") == sid)
        if s_df.is_empty():
            continue
        ranked.append((sid, s_df["mean_ret"].mean(), s_df["win_rate"].mean(), len(s_df)))
    ranked.sort(key=lambda x: -x[1])
    for sid, ret, wr, n in ranked:
        marker = " ← 最优" if sid == best_sid else ""
        print(f"    {sid:14s}: {ret:+.2f}%, 胜率={wr:.1f}%, n={n}{marker}")

# ============================================================
# 保存结果
# ============================================================
output_path = Path("/home/falltree/zt-lab/sandbox/debug/species_trajectory_lab_v3.parquet")
PathGuard.ensure_dir(output_path.parent)
PathGuard.write_parquet(all_df, output_path)
print(f"\n结果已保存: {output_path}")
print("Done!")
