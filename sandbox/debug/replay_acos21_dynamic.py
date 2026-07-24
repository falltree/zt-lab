"""
ACOS 2.1 Replay v2 - 动态物种选择
==================================
强市→SP_MOMENTUM, 弱市→SP_REVERSAL, 中性→SP_MOMENTUM(降权)+SP_REVERSAL(升权)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from datetime import date, timedelta
from core.path_guard import PathGuard

# ============================================================
# 物种事件权重
# ============================================================
MOMENTUM_EVENTS = {
    "dif_POSITIVE": 2.0, "dea_POSITIVE": 1.5, "macd_POSITIVE": 2.0,
    "bb_ABOVE": 1.5, "pdi_TRENDING": 1.5, "adtm_BULLISH": 1.2, "qd_RISING": 1.0,
    "bb_brk_0.5_up": 2.5, "bb_brk_0.8_up": 3.0,
    "rsi1_brk_50_up": 1.5, "rsi1_brk_70_up": 2.0,
    "k_brk_50_up": 1.5, "k_brk_80_up": 2.0,
    "cci_brk_0_up": 1.5, "cci_brk_100_up": 2.0,
    "macd_brk_0_up": 2.0,
    "bb_NEUTRAL_to_ABOVE": 2.0, "dif_POSITIVE_to_NEUTRAL": -1.0,
    "macd_NEUTRAL_to_POSITIVE": 2.0,
    "mavol5_RISING": 1.0, "mavol5_x_mavol35_golden": 1.5,
    "band_width_EXPANDING": 1.5,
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

# 合并所有事件
ALL_EVENTS = {}
ALL_EVENTS.update(MOMENTUM_EVENTS)
for ev, w in REVERSAL_EVENTS.items():
    if ev in ALL_EVENTS:
        ALL_EVENTS[ev] = ALL_EVENTS[ev] + w  # 合并权重
    else:
        ALL_EVENTS[ev] = w

print("=" * 80)
print("ACOS 2.1 Replay v2 - 动态物种选择")
print("=" * 80)

# 加载数据
print("\n加载CS数据...")
cs_base = PathGuard.get_cs_path("daily")
cs_dfs = []
for month_dir in sorted(cs_base.glob("year=2026/month=*")):
    for f in month_dir.glob("*.parquet"):
        try:
            cs_dfs.append(pl.read_parquet(str(f)))
        except:
            pass

cs_all = pl.concat(cs_dfs).unique(subset=["date", "symbol"])

raw_base = PathGuard.get_raw_path("daily")
raw_dfs = []
for month_dir in sorted(raw_base.glob("year=2026/month=*")):
    for f in month_dir.glob("*.parquet"):
        try:
            raw_dfs.append(pl.read_parquet(str(f)).select(["symbol", "date", "close"]))
        except:
            pass

raw_all = pl.concat(raw_dfs).unique(subset=["date", "symbol"])

cs_with_price = cs_all.join(
    raw_all.rename({"close": "close_price"}),
    on=["symbol", "date"],
    how="left"
).filter(pl.col("close_price").is_not_null() & (pl.col("close_price") > 0))

trading_days = sorted(cs_with_price["date"].unique().to_list())
print(f"  交易日: {trading_days[0]} ~ {trading_days[-1]}, 共{len(trading_days)}天")

# 计算增强事件宽表
print("\n计算增强事件宽表...")
from trainer.genome.enhanced_event_engine import EnhancedEventEngine

event_wide = EnhancedEventEngine.compute_events(cs_all)
if "code" in event_wide.columns and "symbol" not in event_wide.columns:
    event_wide = event_wide.rename({"code": "symbol"})

ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
event_wide = event_wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
print(f"  事件宽表: {len(event_wide)} rows, {len(ev_cols)} event columns")

# 合并到CS
cs_events = cs_with_price.join(event_wide, on=["date", "symbol"], how="left")
for c in ev_cols:
    if c not in cs_events.columns:
        cs_events = cs_events.with_columns(pl.lit(0.0).cast(pl.Float32).alias(c))
    else:
        cs_events = cs_events.with_columns(pl.col(c).fill_null(0.0))

# 计算市场环境
print("\n计算市场环境...")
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
mkt_adv_map = dict(zip(mkt_daily["date"].to_list(), mkt_daily["advance_pct_5d"].to_list()))

# 加载名称映射
name_map_path = PathGuard.get_meta_path() / "symbol_name_map.parquet"
name_map = {}
if name_map_path.exists():
    nm = pl.read_parquet(str(name_map_path))
    if "symbol" in nm.columns and "name" in nm.columns:
        name_map = dict(nm.select("symbol", "name").iter_rows())

PRED_DIR = Path("/home/falltree/zt-lab/storage/predictions")
ACOS21_DIR = PRED_DIR / "acos21"

# ============================================================
# 动态选股
# ============================================================
print("\n" + "=" * 80)
print("逐日动态选股")
print("=" * 80)

# 可用事件
avail_momentum = {ev: w for ev, w in MOMENTUM_EVENTS.items() if ev in cs_events.columns}
avail_reversal = {ev: w for ev, w in REVERSAL_EVENTS.items() if ev in cs_events.columns}
print(f"  Momentum事件: {len(avail_momentum)}/{len(MOMENTUM_EVENTS)}")
print(f"  Reversal事件: {len(avail_reversal)}/{len(REVERSAL_EVENTS)}")

results = []
all_top20 = []

for day_idx, day in enumerate(trading_days):
    day_data = cs_events.filter(pl.col("date") == day)
    if len(day_data) < 100:
        continue
    
    env = mkt_env_map.get(day, "neutral")
    adv = mkt_adv_map.get(day, 50.0) or 50.0
    
    # 动态权重：根据市场环境调整Momentum和Reversal的权重
    if env == "strong":
        # 强市：纯Momentum
        active_events = avail_momentum
        strategy = "momentum"
    elif env == "weak":
        # 弱市：纯Reversal
        active_events = avail_reversal
        strategy = "reversal"
    else:
        # 中性：Momentum为主，Reversal为辅
        # adv越低，Reversal权重越高
        reversal_weight = max(0, (55 - adv) / 30)  # adv=40→0.5, adv=55→0
        momentum_weight = 1.0 - reversal_weight
        
        active_events = {}
        for ev, w in avail_momentum.items():
            active_events[ev] = w * momentum_weight
        for ev, w in avail_reversal.items():
            if ev in active_events:
                active_events[ev] += w * reversal_weight
            else:
                active_events[ev] = w * reversal_weight
        strategy = f"mixed_m{momentum_weight:.1f}r{reversal_weight:.1f}"
    
    # 计算alpha_score
    score_exprs = [
        (pl.col(ev).fill_null(0.0) * w).alias(f"_s_{ev}")
        for ev, w in active_events.items()
    ]
    
    scored = day_data.with_columns(score_exprs)
    sc_cols = [c for c in scored.columns if c.startswith("_s_")]
    scored = scored.with_columns(pl.sum_horizontal(sc_cols).alias("alpha_score"))
    
    # Top20
    top20 = scored.sort("alpha_score", descending=True).head(20)
    symbols = top20["symbol"].to_list()
    scores = top20["alpha_score"].to_list()
    
    # 当前价格
    cur_prices = dict(zip(day_data["symbol"].to_list(), day_data["close_price"].to_list()))
    
    # T+5收益
    if day_idx + 5 < len(trading_days):
        future_day = trading_days[day_idx + 5]
        future_cs = cs_with_price.filter(pl.col("date") == future_day)
        if not future_cs.is_empty():
            fut_prices = dict(zip(future_cs["symbol"].to_list(), future_cs["close_price"].to_list()))
            
            returns = []
            for sym in symbols:
                cur = cur_prices.get(sym)
                fut = fut_prices.get(sym)
                if cur and fut and cur > 0:
                    returns.append((fut - cur) / cur * 100)
            
            if returns:
                results.append({
                    "date": str(day),
                    "strategy": strategy,
                    "market_env": env,
                    "advance_pct": adv,
                    "mean_ret": float(np.mean(returns)),
                    "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                })
    
    # 保存top20
    date_str = str(day).replace("-", "")
    output_dir = ACOS21_DIR / date_str
    PathGuard.ensure_dir(output_dir)
    
    top20_rows = pl.DataFrame({
        "symbol": symbols,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "regime": [strategy] * len(symbols),
        "species_id": ["SP_DYNAMIC"] * len(symbols),
        "species_name": ["动态物种"] * len(symbols),
        "contributing_species": [f'["SP_MOMENTUM","SP_REVERSAL"]'] * len(symbols),
        "name": [name_map.get(s, "") for s in symbols],
    })
    
    PathGuard.write_parquet(top20_rows, output_dir / "top20.parquet")
    
    if day_idx % 10 == 0:
        print(f"  {day}: env={env} adv={adv:.0f}% strategy={strategy} top_score={scores[0]:.1f}")

# 更新top20_all.parquet
print("\n更新top20_all.parquet...")
all_top20_rows = []
for day in trading_days:
    date_str = str(day).replace("-", "")
    fpath = ACOS21_DIR / date_str / "top20.parquet"
    if fpath.exists():
        try:
            df = pl.read_parquet(str(fpath))
            df = df.with_columns(pl.lit(str(day)).alias("date"))
            all_top20_rows.append(df)
        except:
            pass

if all_top20_rows:
    top20_all = pl.concat(all_top20_rows, how="diagonal_relaxed")
    PathGuard.write_parquet(top20_all, ACOS21_DIR / "top20_all.parquet")
    print(f"  top20_all.parquet: {len(top20_all)} rows")

# ============================================================
# 汇总
# ============================================================
print("\n" + "=" * 80)
print("Replay v2 结果汇总")
print("=" * 80)

if results:
    res_df = pl.DataFrame(results)
    
    print(f"\n总体（2026年1-6月）:")
    print(f"  均收益: {res_df['mean_ret'].mean():+.2f}%")
    print(f"  胜率: {res_df['win_rate'].mean():.1f}%")
    
    # 分月
    print(f"\n分月统计:")
    for month in ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]:
        m_df = res_df.filter(pl.col("date").str.starts_with(month))
        if m_df.is_empty():
            continue
        print(f"  {month}: 均收益={m_df['mean_ret'].mean():+.2f}%, 胜率={m_df['win_rate'].mean():.1f}%, 样本={len(m_df)}")
    
    # 按市场环境
    print(f"\n按市场环境:")
    for env in ["strong", "neutral", "weak"]:
        e_df = res_df.filter(pl.col("market_env") == env)
        if e_df.is_empty():
            continue
        print(f"  {env:8s}: 均收益={e_df['mean_ret'].mean():+.2f}%, 胜率={e_df['win_rate'].mean():.1f}%, 样本={len(e_df)}")
    
    # 与ACOS v2对比
    print(f"\n与ACOS v2对比:")
    v2_results = []
    for day_idx, day in enumerate(trading_days):
        date_str = str(day).replace("-", "")
        fpath = PRED_DIR / "civilization" / date_str / "top20.parquet"
        if not fpath.exists():
            continue
        
        try:
            v2_top = pl.read_parquet(str(fpath))
            if "code" in v2_top.columns:
                v2_top = v2_top.rename({"code": "symbol"})
            v2_syms = v2_top["symbol"].to_list()
        except:
            continue
        
        cur_prices = dict(zip(
            cs_with_price.filter(pl.col("date") == day)["symbol"].to_list(),
            cs_with_price.filter(pl.col("date") == day)["close_price"].to_list()
        ))
        
        if day_idx + 5 >= len(trading_days):
            continue
        
        future_day = trading_days[day_idx + 5]
        future_cs = cs_with_price.filter(pl.col("date") == future_day)
        if future_cs.is_empty():
            continue
        fut_prices = dict(zip(future_cs["symbol"].to_list(), future_cs["close_price"].to_list()))
        
        returns = []
        for sym in v2_syms:
            cur = cur_prices.get(sym)
            fut = fut_prices.get(sym)
            if cur and fut and cur > 0:
                returns.append((fut - cur) / cur * 100)
        
        if returns:
            v2_results.append({
                "date": str(day),
                "mean_ret": float(np.mean(returns)),
                "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
            })
    
    if v2_results:
        v2_df = pl.DataFrame(v2_results)
        print(f"  ACOS v2 (Hunter): 均收益={v2_df['mean_ret'].mean():+.2f}%, 胜率={v2_df['win_rate'].mean():.1f}%")
    
    # 纯Momentum对比
    mom_only = res_df.filter(pl.col("strategy") == "momentum")
    rev_only = res_df.filter(pl.col("strategy") == "reversal")
    mixed = res_df.filter(pl.col("strategy").str.starts_with("mixed"))
    
    if not mom_only.is_empty():
        print(f"  纯Momentum (强市): 均收益={mom_only['mean_ret'].mean():+.2f}%, 胜率={mom_only['win_rate'].mean():.1f}%")
    if not rev_only.is_empty():
        print(f"  纯Reversal (弱市): 均收益={rev_only['mean_ret'].mean():+.2f}%, 胜率={rev_only['win_rate'].mean():.1f}%")
    if not mixed.is_empty():
        print(f"  混合 (中性市): 均收益={mixed['mean_ret'].mean():+.2f}%, 胜率={mixed['win_rate'].mean():.1f}%")
    
    print(f"  动态选择 (总体): 均收益={res_df['mean_ret'].mean():+.2f}%, 胜率={res_df['win_rate'].mean():.1f}%")

print("\nDone!")
