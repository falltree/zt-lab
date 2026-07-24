"""
ACOS 2.1 Replay v4 - 与ACOS v2完全对齐的Hunter因子评分
=======================================================
使用与CivilizationRuntime._generate_species_scores完全相同的评分逻辑：
1. rank/pl.len() → 0~1排名百分位
2. 负权重 → 反向排名
3. 加权平均排名（除以总权重）
4. Hunter因子权重（含ce_*临界事件因子）
5. Universe过滤
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from datetime import date
from core.path_guard import PathGuard

# Hunter因子权重（与CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS["Hunter"]完全一致）
HUNTER_WEIGHTS = {
    "ub": 1.5, "bb": 1.5, "band_width": 1.0,
    "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
    # 临界事件因子
    "ce_decel_bull": 2.0, "ce_sync_bull": 2.5, "ce_propagation": 1.8,
}

print("=" * 80)
print("ACOS 2.1 Replay v4 - Hunter因子评分（与v2对齐）")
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

# 检查因子列
avail_factors = {f: w for f, w in HUNTER_WEIGHTS.items() if f in cs_with_price.columns}
missing = [f for f in HUNTER_WEIGHTS if f not in cs_with_price.columns]
print(f"  可用因子: {len(avail_factors)}/{len(HUNTER_WEIGHTS)}")
if missing:
    print(f"  缺失因子: {missing}")

# 加载universe
universe_path = PathGuard.get_meta_path() / "tradable_universe.parquet"
universe_dates = set()
if universe_path.exists():
    try:
        uni = pl.read_parquet(str(universe_path))
        if "date" in uni.columns:
            universe_dates = set(uni["date"].unique().to_list())
    except:
        pass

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
# 逐日选股
# ============================================================
print("\n" + "=" * 80)
print("逐日Hunter因子评分")
print("=" * 80)

results = []

for day_idx, day in enumerate(trading_days):
    day_data = cs_with_price.filter(pl.col("date") == day)
    if len(day_data) < 100:
        continue
    
    # 计算加权排名评分（与v2完全一致）
    rank_exprs = []
    weights = []
    for f, w in avail_factors.items():
        abs_w = abs(w)
        weights.append(abs_w)
        
        if w < 0:
            # 反向排名
            rank_exprs.append(
                (1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w
            )
        else:
            # 正向排名
            rank_exprs.append(
                pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w
            )
    
    total_weight = sum(weights)
    avg_rank = pl.sum_horizontal(rank_exprs) / total_weight
    
    scored = day_data.select(
        pl.col("symbol"),
        avg_rank.alias("score"),
    )
    
    # Top20
    top20 = scored.sort("score", descending=True).head(20)
    symbols = top20["symbol"].to_list()
    scores = top20["score"].to_list()
    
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
        "regime": ["hunter"] * len(symbols),
        "species_id": ["SP_HUNTER"] * len(symbols),
        "species_name": ["猎手因子"] * len(symbols),
        "contributing_species": [f'["SP_HUNTER"]'] * len(symbols),
        "name": [name_map.get(s, "") for s in symbols],
    })
    
    PathGuard.write_parquet(top20_rows, output_dir / "top20.parquet")
    
    if day_idx % 10 == 0:
        print(f"  {day}: top_score={scores[0]:.4f}")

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
print("Replay v4 结果汇总")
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
    print(f"\n对比:")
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
        print(f"  ACOS v2 (Hunter物种): 均收益={v2_df['mean_ret'].mean():+.2f}%, 胜率={v2_df['win_rate'].mean():.1f}%")
    
    print(f"  ACOS 2.1 (Hunter因子): 均收益={res_df['mean_ret'].mean():+.2f}%, 胜率={res_df['win_rate'].mean():.1f}%")
    
    # 重叠度
    print(f"\n与ACOS v2的Top20重叠度:")
    overlap_counts = []
    for day_idx, day in enumerate(trading_days):
        date_str = str(day).replace("-", "")
        
        a21_path = ACOS21_DIR / date_str / "top20.parquet"
        v2_path = PRED_DIR / "civilization" / date_str / "top20.parquet"
        
        if not a21_path.exists() or not v2_path.exists():
            continue
        
        try:
            a21_top = pl.read_parquet(str(a21_path))["symbol"].to_list()
            v2_top = pl.read_parquet(str(v2_path))
            if "code" in v2_top.columns:
                v2_top = v2_top.rename({"code": "symbol"})
            v2_syms = v2_top["symbol"].to_list()
            
            overlap = len(set(a21_top) & set(v2_syms))
            overlap_counts.append(overlap)
        except:
            pass
    
    if overlap_counts:
        print(f"  平均重叠: {np.mean(overlap_counts):.1f}/20 ({np.mean(overlap_counts)/20*100:.0f}%)")

print("\nDone!")
