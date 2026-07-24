"""
ACOS 2.1 Replay 2026年1月-6月
==============================
用SP_MOMENTUM策略逐日生成top20，然后计算T+5实际收益
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from datetime import date, timedelta
from core.path_guard import PathGuard

# SP_MOMENTUM事件权重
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

print("=" * 80)
print("ACOS 2.1 Replay 2026年1月-6月 (SP_MOMENTUM)")
print("=" * 80)

# 加载CS数据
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

# 加载raw close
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

# 加载名称映射
name_map_path = PathGuard.get_meta_path() / "symbol_name_map.parquet"
name_map = {}
if name_map_path.exists():
    nm = pl.read_parquet(str(name_map_path))
    if "symbol" in nm.columns and "name" in nm.columns:
        name_map = dict(nm.select("symbol", "name").iter_rows())

# 加载已有top20历史
PRED_DIR = Path("/home/falltree/zt-lab/storage/predictions")
ACOS21_DIR = PRED_DIR / "acos21"

# 逐日选股
print("\n" + "=" * 80)
print("逐日生成top20")
print("=" * 80)

avail_events = {ev: w for ev, w in MOMENTUM_EVENTS.items() if ev in cs_events.columns}
print(f"可用事件: {len(avail_events)}/{len(MOMENTUM_EVENTS)}")

all_top20 = []
results = []

for day_idx, day in enumerate(trading_days):
    day_data = cs_events.filter(pl.col("date") == day)
    if len(day_data) < 100:
        continue
    
    # 计算alpha_score
    score_exprs = [
        (pl.col(ev).fill_null(0.0) * w).alias(f"_s_{ev}")
        for ev, w in avail_events.items()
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
    
    # 计算T+5收益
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
                    "mean_ret": float(np.mean(returns)),
                    "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                })
    
    # 保存top20
    date_str = str(day).replace("-", "")
    output_dir = ACOS21_DIR / date_str
    PathGuard.ensure_dir(output_dir)
    
    # 计算上榜天数（简化：只看连续天数）
    top20_rows = pl.DataFrame({
        "symbol": symbols,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "regime": ["momentum"] * len(symbols),
        "species_id": ["SP_MOMENTUM"] * len(symbols),
        "species_name": ["动量猎手"] * len(symbols),
        "contributing_species": ['["SP_MOMENTUM"]'] * len(symbols),
        "name": [name_map.get(s, "") for s in symbols],
    })
    
    PathGuard.write_parquet(top20_rows, output_dir / "top20.parquet")
    
    if day_idx % 10 == 0:
        print(f"  {day}: {len(symbols)} stocks, score range [{scores[-1]:.1f}, {scores[0]:.1f}]")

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
# 汇总统计
# ============================================================
print("\n" + "=" * 80)
print("Replay结果汇总")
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
    
    print(f"  ACOS 2.1 (Momentum): 均收益={res_df['mean_ret'].mean():+.2f}%, 胜率={res_df['win_rate'].mean():.1f}%")

print("\nDone!")
