"""
新物种 Alpha 验证回测 v3
====================
深渊反转者 (Abyss Reversal Hunter) vs Hunter vs 纯超卖 vs 随机

优化：只加载最近2年数据，用raw数据获取close价格
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from datetime import date
from core.path_guard import PathGuard

# ============================================================
# 1. 加载数据
# ============================================================

print("加载数据...")

# 加载raw数据（有close价格）
raw_base = PathGuard.get_raw_path("daily")
raw_dfs = []
for month_dir in sorted(raw_base.glob("year=202*/month=*")):
    for f in month_dir.glob("*.parquet"):
        try:
            df = pl.read_parquet(str(f))
            raw_dfs.append(df.select(["symbol", "date", "close"]))
        except:
            pass

# 只取2024年后的数据
raw_all = pl.concat(raw_dfs).unique(subset=["date", "symbol"])
raw_all = raw_all.filter(pl.col("date") >= date(2024, 1, 1))
print(f"  Raw: {len(raw_all)} rows")

# 加载CS数据
cs_base = PathGuard.get_cs_path("daily")
cs_dfs = []
for month_dir in sorted(cs_base.glob("year=202*/month=*")):
    for f in month_dir.glob("*.parquet"):
        try:
            df = pl.read_parquet(str(f))
            cs_dfs.append(df)
        except:
            pass

cs_all = pl.concat(cs_dfs).unique(subset=["date", "symbol"])
cs_all = cs_all.filter(pl.col("date") >= date(2024, 1, 1))
print(f"  CS: {len(cs_all)} rows")

# 合并close价格到CS
cs_with_price = cs_all.join(
    raw_all.select(["symbol", "date", "close"]).rename({"close": "close_price"}),
    on=["symbol", "date"],
    how="left"
)
cs_with_price = cs_with_price.filter(pl.col("close_price").is_not_null() & (pl.col("close_price") > 0))
print(f"  CS+Price: {len(cs_with_price)} rows")

# 交易日列表
trading_days = sorted(cs_with_price["date"].unique().to_list())
print(f"  交易日: {trading_days[0]} ~ {trading_days[-1]}, 共{len(trading_days)}天")

# ============================================================
# 2. 评分函数
# ============================================================

HUNTER_WEIGHTS = {
    "ub": 1.5, "dif": 1.3, "macd": 1.5, "j": 1.5,
    "bb": 0.93, "band_width": 1.0, "pdi": 0.49, "adx": 1.1, "cci": -1.39, "k": 1.3,
}

def score_abyss(day_cs):
    """深渊反转者评分"""
    scored = day_cs.with_columns([
        pl.when(pl.col("rsi1") < 15).then(3.0).when(pl.col("rsi1") < 20).then(2.5)
         .when(pl.col("rsi1") < 25).then(2.0).when(pl.col("rsi1") < 30).then(1.5)
         .when(pl.col("rsi1") < 35).then(1.0).otherwise(0.0).alias("oversold_rsi"),
        
        pl.when(pl.col("k") < 5).then(3.0).when(pl.col("k") < 10).then(2.5)
         .when(pl.col("k") < 15).then(2.0).when(pl.col("k") < 20).then(1.5)
         .when(pl.col("k") < 30).then(1.0).otherwise(0.0).alias("oversold_k"),
        
        pl.when(pl.col("j") < -10).then(3.0).when(pl.col("j") < -5).then(2.5)
         .when(pl.col("j") < 0).then(2.0).when(pl.col("j") < 10).then(1.0)
         .otherwise(0.0).alias("oversold_j"),
        
        pl.when(pl.col("cci") < -250).then(3.0).when(pl.col("cci") < -200).then(2.5)
         .when(pl.col("cci") < -150).then(2.0).when(pl.col("cci") < -100).then(1.5)
         .when(pl.col("cci") < -50).then(1.0).otherwise(0.0).alias("oversold_cci"),
        
        pl.when(pl.col("bb") < -0.1).then(3.0).when(pl.col("bb") < -0.05).then(2.5)
         .when(pl.col("bb") < 0).then(2.0).when(pl.col("bb") < 0.05).then(1.5)
         .when(pl.col("bb") < 0.1).then(1.0).otherwise(0.0).alias("oversold_bb"),
    ])
    
    scored = scored.with_columns(
        (pl.col("oversold_rsi") + pl.col("oversold_k") + pl.col("oversold_j") + 
         pl.col("oversold_cci") + pl.col("oversold_bb")).alias("oversold_depth")
    )
    
    # MACD减速
    scored = scored.with_columns(
        pl.when((pl.col("dif") < 0) & (pl.col("macd") > pl.col("dif"))).then(1.0).otherwise(0.0).alias("macd_decel")
    )
    
    # 量能枯竭
    scored = scored.with_columns(
        pl.when(pl.col("vol") < pl.col("mavol5") * 0.8).then(1.5)
         .when(pl.col("vol") < pl.col("mavol5")).then(1.0)
         .otherwise(0.0).alias("vol_exhaust")
    )
    
    # ADX趋势衰竭
    scored = scored.with_columns(
        pl.when(pl.col("adx") < 20).then(1.5).when(pl.col("adx") < 25).then(1.0).otherwise(0.0).alias("adx_exhaust")
    )
    
    # 综合评分
    scored = scored.with_columns(
        (pl.col("oversold_depth") * 0.5 + 
         pl.col("macd_decel") * 2.0 * (1.0 + pl.col("oversold_depth") / 5.0) + 
         pl.col("vol_exhaust") * 1.5 * (1.0 + pl.col("oversold_depth") / 5.0) + 
         pl.col("adx_exhaust") * 1.0 * (1.0 + pl.col("oversold_depth") / 5.0)
        ).alias("abyss_score")
    )
    
    return scored


def score_hunter(day_cs):
    """Hunter评分"""
    rank_exprs = []
    total_w = sum(abs(w) for w in HUNTER_WEIGHTS.values())
    for factor, weight in HUNTER_WEIGHTS.items():
        if factor not in day_cs.columns:
            continue
        abs_w = abs(weight) / total_w
        if weight > 0:
            rank_exprs.append((pl.col(factor).rank() / pl.len() * abs_w).alias(f"rank_{factor}"))
        else:
            rank_exprs.append(((1.0 - pl.col(factor).rank() / pl.len()) * abs_w).alias(f"rank_{factor}"))
    
    scored = day_cs.with_columns(rank_exprs)
    rank_cols = [c for c in scored.columns if c.startswith("rank_")]
    scored = scored.with_columns(pl.sum_horizontal(rank_cols).alias("hunter_score"))
    return scored


def score_oversold_only(day_cs):
    """纯超卖评分"""
    scored = day_cs.with_columns([
        pl.when(pl.col("rsi1") < 15).then(3.0).when(pl.col("rsi1") < 20).then(2.5)
         .when(pl.col("rsi1") < 25).then(2.0).when(pl.col("rsi1") < 30).then(1.5)
         .when(pl.col("rsi1") < 35).then(1.0).otherwise(0.0).alias("os_rsi"),
        pl.when(pl.col("k") < 10).then(2.5).when(pl.col("k") < 20).then(2.0)
         .when(pl.col("k") < 30).then(1.0).otherwise(0.0).alias("os_k"),
        pl.when(pl.col("cci") < -150).then(2.5).when(pl.col("cci") < -100).then(2.0)
         .when(pl.col("cci") < -50).then(1.0).otherwise(0.0).alias("os_cci"),
        pl.when(pl.col("bb") < 0).then(2.5).when(pl.col("bb") < 0.1).then(1.5).otherwise(0.0).alias("os_bb"),
    ])
    scored = scored.with_columns(
        (pl.col("os_rsi") + pl.col("os_k") + pl.col("os_cci") + pl.col("os_bb")).alias("oversold_score")
    )
    return scored


# ============================================================
# 3. 回测
# ============================================================

print("\n" + "=" * 80)
print("回测开始")
print("=" * 80)

TOP_N = 20
results = []

# 定义时段
periods = [
    (date(2024, 1, 2), date(2024, 6, 28), "2024H1"),
    (date(2024, 7, 1), date(2024, 12, 31), "2024H2"),
    (date(2025, 1, 2), date(2025, 6, 30), "2025H1"),
    (date(2025, 7, 1), date(2025, 12, 31), "2025H2"),
    (date(2026, 1, 2), date(2026, 3, 31), "2026Q1"),
    (date(2026, 4, 1), date(2026, 6, 15), "2026Q2"),
]

for period_start, period_end, period_label in periods:
    period_days = [d for d in trading_days if period_start <= d <= period_end]
    if not period_days:
        continue
    
    # 每5个交易日采样
    sample_days = period_days[::5]
    print(f"\n--- {period_label}: {len(sample_days)} 采样日 ---")
    
    for sample_idx, day in enumerate(sample_days):
        # 当日截面
        day_cs = cs_with_price.filter(pl.col("date") == day)
        if len(day_cs) < 200:
            continue
        
        # 计算评分
        abyss = score_abyss(day_cs)
        hunter = score_hunter(day_cs)
        oversold = score_oversold_only(day_cs)
        
        # 选TopN
        abyss_top = abyss.sort("abyss_score", descending=True).head(TOP_N)
        hunter_top = hunter.sort("hunter_score", descending=True).head(TOP_N)
        oversold_top = oversold.sort("oversold_score", descending=True).head(TOP_N)
        random_top = day_cs.sample(n=TOP_N, seed=sample_idx)
        
        # 当前价格
        cur_prices = dict(zip(day_cs["symbol"].to_list(), day_cs["close_price"].to_list()))
        
        day_pos = trading_days.index(day)
        
        for horizon in [3, 5, 10]:
            future_idx = day_pos + horizon
            if future_idx >= len(trading_days):
                continue
            
            future_day = trading_days[future_idx]
            future_cs = cs_with_price.filter(pl.col("date") == future_day)
            if future_cs.is_empty():
                continue
            
            fut_prices = dict(zip(future_cs["symbol"].to_list(), future_cs["close_price"].to_list()))
            
            for strategy, top_df in [("abyss", abyss_top), ("hunter", hunter_top), 
                                      ("oversold", oversold_top), ("random", random_top)]:
                symbols = top_df["symbol"].to_list()
                returns = []
                for sym in symbols:
                    cur = cur_prices.get(sym)
                    fut = fut_prices.get(sym)
                    if cur and fut and cur > 0:
                        returns.append((fut - cur) / cur * 100)
                
                if returns:
                    results.append({
                        "date": str(day),
                        "period": period_label,
                        "strategy": strategy,
                        "horizon": f"T+{horizon}",
                        "mean_ret": float(np.mean(returns)),
                        "median_ret": float(np.median(returns)),
                        "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                        "n_stocks": len(returns),
                    })
        
        if sample_idx % 10 == 0:
            print(f"  {day}: {sample_idx}/{len(sample_days)}")

if not results:
    print("无回测结果！")
    sys.exit(1)

all_df = pl.DataFrame(results)
print(f"\n总回测记录: {len(all_df)}")

# ============================================================
# 4. 总体统计
# ============================================================

print("\n" + "=" * 80)
print("总体统计")
print("=" * 80)

for strategy in ["abyss", "hunter", "oversold", "random"]:
    strat_df = all_df.filter(pl.col("strategy") == strategy)
    print(f"\n--- {strategy.upper()} ---")
    for horizon in ["T+3", "T+5", "T+10"]:
        h_df = strat_df.filter(pl.col("horizon") == horizon)
        if h_df.is_empty():
            continue
        print(f"  {horizon}: 均收益={h_df['mean_ret'].mean():+.2f}%, 中位={h_df['median_ret'].mean():+.2f}%, 胜率={h_df['win_rate'].mean():.1f}%")

# ============================================================
# 5. 分时段统计
# ============================================================

print("\n" + "=" * 80)
print("分时段统计（T+5）")
print("=" * 80)

for period in sorted(all_df["period"].unique().to_list()):
    p_df = all_df.filter((pl.col("period") == period) & (pl.col("horizon") == "T+5"))
    if p_df.is_empty():
        continue
    print(f"\n--- {period} ---")
    for strategy in ["abyss", "hunter", "oversold", "random"]:
        s_df = p_df.filter(pl.col("strategy") == strategy)
        if s_df.is_empty():
            continue
        print(f"  {strategy:10s}: 均收益={s_df['mean_ret'].mean():+.2f}%, 胜率={s_df['win_rate'].mean():.1f}%")

# ============================================================
# 6. Alpha对比
# ============================================================

print("\n" + "=" * 80)
print("Alpha对比")
print("=" * 80)

for horizon in ["T+3", "T+5", "T+10"]:
    print(f"\n--- {horizon} ---")
    
    abyss = all_df.filter((pl.col("strategy") == "abyss") & (pl.col("horizon") == horizon))
    hunter = all_df.filter((pl.col("strategy") == "hunter") & (pl.col("horizon") == horizon))
    oversold = all_df.filter((pl.col("strategy") == "oversold") & (pl.col("horizon") == horizon))
    random = all_df.filter((pl.col("strategy") == "random") & (pl.col("horizon") == horizon))
    
    a = abyss["mean_ret"].to_list() if not abyss.is_empty() else []
    h = hunter["mean_ret"].to_list() if not hunter.is_empty() else []
    o = oversold["mean_ret"].to_list() if not oversold.is_empty() else []
    r = random["mean_ret"].to_list() if not random.is_empty() else []
    
    a_m, h_m, o_m, r_m = np.mean(a), np.mean(h), np.mean(o), np.mean(r)
    a_w = np.mean([x for row in abyss.iter_rows(named=True) for x in [row["win_rate"]]]) if not abyss.is_empty() else 0
    h_w = np.mean([x for row in hunter.iter_rows(named=True) for x in [row["win_rate"]]]) if not hunter.is_empty() else 0
    o_w = np.mean([x for row in oversold.iter_rows(named=True) for x in [row["win_rate"]]]) if not oversold.is_empty() else 0
    r_w = np.mean([x for row in random.iter_rows(named=True) for x in [row["win_rate"]]]) if not random.is_empty() else 0
    
    print(f"  Abyss(超卖+减速+量枯):  均收益={a_m:+.2f}%, 胜率={a_w:.1f}%")
    print(f"  Oversold(纯超卖):       均收益={o_m:+.2f}%, 胜率={o_w:.1f}%")
    print(f"  Hunter(动量突破):       均收益={h_m:+.2f}%, 胜率={h_w:.1f}%")
    print(f"  Random(随机):           均收益={r_m:+.2f}%, 胜率={r_w:.1f}%")
    print(f"  Alpha(Abyss-Random) = {a_m - r_m:+.2f}%")
    print(f"  Alpha(Abyss-Hunter) = {a_m - h_m:+.2f}%")
    print(f"  Alpha(Abyss-Oversold) = {a_m - o_m:+.2f}%")
    
    try:
        from scipy import stats
        if len(a) > 5 and len(r) > 5:
            t, p = stats.ttest_ind(a, r)
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            print(f"  t-test vs Random: t={t:.3f}, p={p:.4f} {sig}")
        if len(a) > 5 and len(h) > 5:
            t, p = stats.ttest_ind(a, h)
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            print(f"  t-test vs Hunter: t={t:.3f}, p={p:.4f} {sig}")
        if len(a) > 5 and len(o) > 5:
            t, p = stats.ttest_ind(a, o)
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            print(f"  t-test vs Oversold: t={t:.3f}, p={p:.4f} {sig}")
    except:
        pass

# ============================================================
# 7. 超卖深度分层
# ============================================================

print("\n" + "=" * 80)
print("超卖深度分层分析（Abyss策略内部）")
print("=" * 80)

layer_results = []

for sample_idx, day in enumerate(trading_days[::5]):
    if day < date(2024, 1, 1):
        continue
    
    day_cs = cs_with_price.filter(pl.col("date") == day)
    if len(day_cs) < 200:
        continue
    
    scored = score_abyss(day_cs)
    cur_prices = dict(zip(day_cs["symbol"].to_list(), day_cs["close_price"].to_list()))
    
    day_pos = trading_days.index(day)
    
    for layer_name, min_d, max_d in [
        ("深度超卖(>=8)", 8, 99),
        ("中度超卖(5-8)", 5, 8),
        ("轻度超卖(3-5)", 3, 5),
        ("无超卖(<3)", 0, 3),
    ]:
        layer = scored.filter(
            (pl.col("oversold_depth") >= min_d) & (pl.col("oversold_depth") < max_d)
        )
        if len(layer) < 5:
            continue
        
        layer_top = layer.sort("abyss_score", descending=True).head(10)
        symbols = layer_top["symbol"].to_list()
        
        future_idx = day_pos + 5
        if future_idx >= len(trading_days):
            continue
        
        future_day = trading_days[future_idx]
        future_cs = cs_with_price.filter(pl.col("date") == future_day)
        if future_cs.is_empty():
            continue
        
        fut_prices = dict(zip(future_cs["symbol"].to_list(), future_cs["close_price"].to_list()))
        
        returns = []
        for sym in symbols:
            cur = cur_prices.get(sym)
            fut = fut_prices.get(sym)
            if cur and fut and cur > 0:
                returns.append((fut - cur) / cur * 100)
        
        if returns:
            layer_results.append({
                "date": str(day),
                "layer": layer_name,
                "mean_ret": float(np.mean(returns)),
                "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                "n": len(returns),
            })

if layer_results:
    layer_df = pl.DataFrame(layer_results)
    print(f"\n{'层级':20s} {'均收益':>10s} {'胜率':>8s} {'样本数':>8s}")
    print("-" * 50)
    for layer_name in ["深度超卖(>=8)", "中度超卖(5-8)", "轻度超卖(3-5)", "无超卖(<3)"]:
        l_df = layer_df.filter(pl.col("layer") == layer_name)
        if l_df.is_empty():
            continue
        print(f"  {layer_name:20s} {l_df['mean_ret'].mean():+9.2f}% {l_df['win_rate'].mean():7.1f}% {len(l_df):8d}")

# ============================================================
# 8. Abyss vs Oversold 分层对比
# ============================================================

print("\n" + "=" * 80)
print("Abyss vs 纯超卖：深度超卖层内的对比")
print("=" * 80)

# 在深度超卖(>=8)层内，Abyss的评分（含减速+量枯）vs 纯超卖评分
# 看Abyss的额外信号是否在超卖股中进一步筛选出更好的标的

abyss_vs_oversold = []

for sample_idx, day in enumerate(trading_days[::5]):
    if day < date(2024, 1, 1):
        continue
    
    day_cs = cs_with_price.filter(pl.col("date") == day)
    if len(day_cs) < 200:
        continue
    
    scored = score_abyss(day_cs)
    
    # 只看深度超卖
    deep_oversold = scored.filter(pl.col("oversold_depth") >= 6)
    if len(deep_oversold) < 10:
        continue
    
    # Abyss排序 vs 纯超卖深度排序
    abyss_top10 = deep_oversold.sort("abyss_score", descending=True).head(10)["symbol"].to_list()
    oversold_top10 = deep_oversold.sort("oversold_depth", descending=True).head(10)["symbol"].to_list()
    
    cur_prices = dict(zip(day_cs["symbol"].to_list(), day_cs["close_price"].to_list()))
    
    day_pos = trading_days.index(day)
    future_idx = day_pos + 5
    if future_idx >= len(trading_days):
        continue
    
    future_day = trading_days[future_idx]
    future_cs = cs_with_price.filter(pl.col("date") == future_day)
    if future_cs.is_empty():
        continue
    
    fut_prices = dict(zip(future_cs["symbol"].to_list(), future_cs["close_price"].to_list()))
    
    for strategy, symbols in [("abyss_in_deep", abyss_top10), ("oversold_in_deep", oversold_top10)]:
        returns = []
        for sym in symbols:
            cur = cur_prices.get(sym)
            fut = fut_prices.get(sym)
            if cur and fut and cur > 0:
                returns.append((fut - cur) / cur * 100)
        
        if returns:
            abyss_vs_oversold.append({
                "date": str(day),
                "strategy": strategy,
                "mean_ret": float(np.mean(returns)),
                "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
            })

if abyss_vs_oversold:
    avo_df = pl.DataFrame(abyss_vs_oversold)
    abyss_ret = avo_df.filter(pl.col("strategy") == "abyss_in_deep")["mean_ret"].mean()
    oversold_ret = avo_df.filter(pl.col("strategy") == "oversold_in_deep")["mean_ret"].mean()
    abyss_wr = avo_df.filter(pl.col("strategy") == "abyss_in_deep")["win_rate"].mean()
    oversold_wr = avo_df.filter(pl.col("strategy") == "oversold_in_deep")["win_rate"].mean()
    
    print(f"\n  在深度超卖(>=6)股中:")
    print(f"  Abyss Top10:  均收益={abyss_ret:+.2f}%, 胜率={abyss_wr:.1f}%")
    print(f"  纯超卖 Top10: 均收益={oversold_ret:+.2f}%, 胜率={oversold_wr:.1f}%")
    print(f"  差异: {abyss_ret - oversold_ret:+.2f}%, 胜率差: {abyss_wr - oversold_wr:+.1f}%")
    
    try:
        from scipy import stats
        a_list = avo_df.filter(pl.col("strategy") == "abyss_in_deep")["mean_ret"].to_list()
        o_list = avo_df.filter(pl.col("strategy") == "oversold_in_deep")["mean_ret"].to_list()
        if len(a_list) > 5 and len(o_list) > 5:
            t, p = stats.ttest_ind(a_list, o_list)
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
            print(f"  t-test: t={t:.3f}, p={p:.4f} {sig}")
    except:
        pass

print("\nDone!")
