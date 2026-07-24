"""
新物种 Alpha 验证回测 v2
====================
3个新信号 → "深渊反转者" (Abyss Reversal Hunter)
- 信号1: 同步减速共振 (Synchronized Deceleration Resonance)
- 信号2: 超卖深度×减速强度 (Oversold Depth × Deceleration Amplification)  
- 信号3: 量能枯竭确认 (Volume Exhaustion Confirmation)

回测方法：
- 全市场截面选股，每日选出Top20
- 计算 T+3, T+5, T+10 收益率
- 分时段、分市场环境统计
- 与Hunter物种、随机选股对比
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from datetime import date, timedelta
from core.path_guard import PathGuard

# ============================================================
# 1. 加载CS数据
# ============================================================

def load_all_cs():
    """加载全部CS数据"""
    cs_base = PathGuard.get_cs_path("daily")
    dfs = []
    for month_dir in sorted(cs_base.glob("year=*/month=*")):
        for f in month_dir.glob("*.parquet"):
            try:
                df = pl.read_parquet(str(f))
                dfs.append(df)
            except:
                pass
    if not dfs:
        return pl.DataFrame()
    result = pl.concat(dfs).unique(subset=["date", "symbol"])
    return result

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
        # 超卖深度评分
        pl.when(pl.col("rsi1") < 15).then(3.0)
         .when(pl.col("rsi1") < 20).then(2.5)
         .when(pl.col("rsi1") < 25).then(2.0)
         .when(pl.col("rsi1") < 30).then(1.5)
         .when(pl.col("rsi1") < 35).then(1.0)
         .otherwise(0.0).alias("oversold_rsi"),
        
        pl.when(pl.col("k") < 5).then(3.0)
         .when(pl.col("k") < 10).then(2.5)
         .when(pl.col("k") < 15).then(2.0)
         .when(pl.col("k") < 20).then(1.5)
         .when(pl.col("k") < 30).then(1.0)
         .otherwise(0.0).alias("oversold_k"),
        
        pl.when(pl.col("j") < -10).then(3.0)
         .when(pl.col("j") < -5).then(2.5)
         .when(pl.col("j") < 0).then(2.0)
         .when(pl.col("j") < 10).then(1.0)
         .otherwise(0.0).alias("oversold_j"),
        
        pl.when(pl.col("cci") < -250).then(3.0)
         .when(pl.col("cci") < -200).then(2.5)
         .when(pl.col("cci") < -150).then(2.0)
         .when(pl.col("cci") < -100).then(1.5)
         .when(pl.col("cci") < -50).then(1.0)
         .otherwise(0.0).alias("oversold_cci"),
        
        pl.when(pl.col("bb") < -0.1).then(3.0)
         .when(pl.col("bb") < -0.05).then(2.5)
         .when(pl.col("bb") < 0).then(2.0)
         .when(pl.col("bb") < 0.05).then(1.5)
         .when(pl.col("bb") < 0.1).then(1.0)
         .otherwise(0.0).alias("oversold_bb"),
    ])
    
    # 总超卖深度
    scored = scored.with_columns(
        (pl.col("oversold_rsi") + pl.col("oversold_k") + pl.col("oversold_j") + 
         pl.col("oversold_cci") + pl.col("oversold_bb")).alias("oversold_depth")
    )
    
    # MACD减速信号
    scored = scored.with_columns(
        pl.when(
            (pl.col("dif") < 0) & (pl.col("macd") > pl.col("dif"))
        ).then(1.0).otherwise(0.0).alias("macd_decel")
    )
    
    # 量能枯竭
    scored = scored.with_columns(
        pl.when(pl.col("vol") < pl.col("mavol5") * 0.8).then(1.5)
         .when(pl.col("vol") < pl.col("mavol5")).then(1.0)
         .otherwise(0.0).alias("vol_exhaust")
    )
    
    # ADX趋势衰竭
    scored = scored.with_columns(
        pl.when(pl.col("adx") < 20).then(1.5)
         .when(pl.col("adx") < 25).then(1.0)
         .otherwise(0.0).alias("adx_exhaust")
    )
    
    # 综合评分
    scored = scored.with_columns(
        (pl.col("oversold_depth") * 0.5 +                                      # 超卖基底 (40%)
         pl.col("macd_decel") * 2.0 * (1.0 + pl.col("oversold_depth") / 5.0) + # 超卖×减速 (25%)
         pl.col("vol_exhaust") * 1.5 * (1.0 + pl.col("oversold_depth") / 5.0) + # 量能枯竭 (20%)
         pl.col("adx_exhaust") * 1.0 * (1.0 + pl.col("oversold_depth") / 5.0)   # 趋势衰竭 (15%)
        ).alias("abyss_score")
    )
    
    return scored


def score_hunter(day_cs):
    """Hunter物种评分（对照组）"""
    rank_exprs = []
    total_w = sum(abs(w) for w in HUNTER_WEIGHTS.values())
    
    for factor, weight in HUNTER_WEIGHTS.items():
        if factor not in day_cs.columns:
            continue
        abs_w = abs(weight) / total_w
        if weight > 0:
            rank_expr = (pl.col(factor).rank() / pl.len() * abs_w).alias(f"rank_{factor}")
        else:
            rank_expr = ((1.0 - pl.col(factor).rank() / pl.len()) * abs_w).alias(f"rank_{factor}")
        rank_exprs.append(rank_expr)
    
    scored = day_cs.with_columns(rank_exprs)
    rank_cols = [c for c in scored.columns if c.startswith("rank_")]
    scored = scored.with_columns(
        pl.sum_horizontal(rank_cols).alias("hunter_score")
    )
    return scored


def score_oversold_simple(day_cs):
    """纯超卖评分（对照组2：只看超卖不看其他）"""
    scored = day_cs.with_columns([
        pl.when(pl.col("rsi1") < 15).then(3.0)
         .when(pl.col("rsi1") < 20).then(2.5)
         .when(pl.col("rsi1") < 25).then(2.0)
         .when(pl.col("rsi1") < 30).then(1.5)
         .when(pl.col("rsi1") < 35).then(1.0)
         .otherwise(0.0).alias("os_rsi"),
        
        pl.when(pl.col("k") < 10).then(2.5)
         .when(pl.col("k") < 20).then(2.0)
         .when(pl.col("k") < 30).then(1.0)
         .otherwise(0.0).alias("os_k"),
        
        pl.when(pl.col("cci") < -150).then(2.5)
         .when(pl.col("cci") < -100).then(2.0)
         .when(pl.col("cci") < -50).then(1.0)
         .otherwise(0.0).alias("os_cci"),
        
        pl.when(pl.col("bb") < 0).then(2.5)
         .when(pl.col("bb") < 0.1).then(1.5)
         .otherwise(0.0).alias("os_bb"),
    ])
    
    scored = scored.with_columns(
        (pl.col("os_rsi") + pl.col("os_k") + pl.col("os_cci") + pl.col("os_bb")).alias("simple_oversold_score")
    )
    return scored


# ============================================================
# 3. 回测引擎
# ============================================================

print("=" * 80)
print("深渊反转者 (Abyss Reversal Hunter) Alpha回测")
print("=" * 80)

print("\n加载CS数据...")
cs_all = load_all_cs()
print(f"  总行数: {len(cs_all)}")

# 获取交易日列表
trading_days = sorted(cs_all["date"].unique().to_list())
print(f"  交易日: {trading_days[0]} ~ {trading_days[-1]}")
print(f"  交易日数: {len(trading_days)}")

# 定义回测时段
periods = [
    (date(2024, 1, 2), date(2024, 6, 28), "2024H1"),
    (date(2024, 7, 1), date(2024, 12, 31), "2024H2"),
    (date(2025, 1, 2), date(2025, 6, 30), "2025H1"),
    (date(2025, 7, 1), date(2025, 12, 31), "2025H2"),
    (date(2026, 1, 2), date(2026, 3, 31), "2026Q1"),
    (date(2026, 4, 1), date(2026, 6, 15), "2026Q2"),
]

TOP_N = 20
results = []

for period_start, period_end, period_label in periods:
    # 过滤该时段的交易日
    period_days = [d for d in trading_days if period_start <= d <= period_end]
    if not period_days:
        continue
    
    print(f"\n--- {period_label}: {len(period_days)} 交易日 ---")
    
    # 每3个交易日采样
    sample_days = period_days[::3]
    
    for day_idx, day in enumerate(sample_days):
        # 当日截面
        day_cs = cs_all.filter(pl.col("date") == day)
        if len(day_cs) < 100:
            continue
        
        # 过滤有效数据
        day_cs = day_cs.filter(pl.col("close") > 0)
        
        # 计算三种评分
        abyss = score_abyss(day_cs)
        hunter = score_hunter(day_cs)
        oversold = score_oversold_simple(day_cs)
        
        # 选TopN
        abyss_top = abyss.sort("abyss_score", descending=True).head(TOP_N)["symbol"].to_list()
        hunter_top = hunter.sort("hunter_score", descending=True).head(TOP_N)["symbol"].to_list()
        oversold_top = oversold.sort("simple_oversold_score", descending=True).head(TOP_N)["symbol"].to_list()
        
        # 随机TopN
        random_top = day_cs.sample(n=min(TOP_N, len(day_cs)), seed=day_idx)["symbol"].to_list()
        
        # 当前价格
        cur_prices = dict(zip(day_cs["symbol"].to_list(), day_cs["close"].to_list()))
        
        # 计算T+N收益
        day_pos = trading_days.index(day)
        
        for horizon in [3, 5, 10]:
            future_idx = day_pos + horizon
            if future_idx >= len(trading_days):
                continue
            
            future_day = trading_days[future_idx]
            future_cs = cs_all.filter(pl.col("date") == future_day)
            if future_cs.is_empty():
                continue
            
            fut_prices = dict(zip(future_cs["symbol"].to_list(), future_cs["close"].to_list()))
            
            for strategy, symbols in [("abyss", abyss_top), ("hunter", hunter_top), 
                                       ("oversold", oversold_top), ("random", random_top)]:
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
                        "mean_ret": np.mean(returns),
                        "median_ret": np.median(returns),
                        "win_rate": sum(1 for r in returns if r > 0) / len(returns) * 100,
                        "max_ret": max(returns),
                        "min_ret": min(returns),
                        "n_stocks": len(returns),
                    })
        
        if day_idx % 20 == 0:
            print(f"  {day}: {day_idx}/{len(sample_days)}")

if not results:
    print("无回测结果！")
    sys.exit(1)

all_df = pl.DataFrame(results)
print(f"\n总回测记录: {len(all_df)}")

# ============================================================
# 4. 汇总统计
# ============================================================

print("\n" + "=" * 80)
print("总体统计")
print("=" * 80)

for strategy in ["abyss", "hunter", "oversold", "random"]:
    print(f"\n--- {strategy.upper()} ---")
    strat_df = all_df.filter(pl.col("strategy") == strategy)
    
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
    
    a_mean = abyss["mean_ret"].mean() if not abyss.is_empty() else 0
    h_mean = hunter["mean_ret"].mean() if not hunter.is_empty() else 0
    o_mean = oversold["mean_ret"].mean() if not oversold.is_empty() else 0
    r_mean = random["mean_ret"].mean() if not random.is_empty() else 0
    
    a_win = abyss["win_rate"].mean() if not abyss.is_empty() else 0
    h_win = hunter["win_rate"].mean() if not hunter.is_empty() else 0
    o_win = oversold["win_rate"].mean() if not oversold.is_empty() else 0
    r_win = random["win_rate"].mean() if not random.is_empty() else 0
    
    print(f"  Abyss(超卖+减速+量枯):  均收益={a_mean:+.2f}%, 胜率={a_win:.1f}%")
    print(f"  Oversold(纯超卖):       均收益={o_mean:+.2f}%, 胜率={o_win:.1f}%")
    print(f"  Hunter(动量突破):       均收益={h_mean:+.2f}%, 胜率={h_win:.1f}%")
    print(f"  Random(随机):           均收益={r_mean:+.2f}%, 胜率={r_win:.1f}%")
    print(f"  Alpha(Abyss-Random) = {a_mean - r_mean:+.2f}%")
    print(f"  Alpha(Abyss-Hunter) = {a_mean - h_mean:+.2f}%")
    print(f"  Alpha(Abyss-Oversold) = {a_mean - o_mean:+.2f}%")
    
    # t检验
    try:
        from scipy import stats
        if len(abyss) > 5 and len(random) > 5:
            t_stat, p_val = stats.ttest_ind(abyss["mean_ret"].to_list(), random["mean_ret"].to_list())
            sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else ""
            print(f"  t-test vs Random: t={t_stat:.3f}, p={p_val:.4f} {sig}")
        
        if len(abyss) > 5 and len(hunter) > 5:
            t_stat, p_val = stats.ttest_ind(abyss["mean_ret"].to_list(), hunter["mean_ret"].to_list())
            sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else ""
            print(f"  t-test vs Hunter: t={t_stat:.3f}, p={p_val:.4f} {sig}")
        
        if len(abyss) > 5 and len(oversold) > 5:
            t_stat, p_val = stats.ttest_ind(abyss["mean_ret"].to_list(), oversold["mean_ret"].to_list())
            sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else ""
            print(f"  t-test vs Oversold: t={t_stat:.3f}, p={p_val:.4f} {sig}")
    except:
        pass

# ============================================================
# 7. 超卖深度分层
# ============================================================

print("\n" + "=" * 80)
print("超卖深度分层分析")
print("=" * 80)

# 重新计算，分层统计
layer_results = []

for day_idx, day in enumerate(trading_days[::5]):
    day_cs = cs_all.filter(pl.col("date") == day)
    if len(day_cs) < 100:
        continue
    
    day_cs = day_cs.filter(pl.col("close") > 0)
    
    # 计算超卖深度
    scored = score_abyss(day_cs)
    
    # 分层
    for layer_name, min_depth, max_depth in [
        ("深度超卖(>=8)", 8, 99),
        ("中度超卖(5-8)", 5, 8),
        ("轻度超卖(3-5)", 3, 5),
        ("无超卖(<3)", 0, 3),
    ]:
        layer = scored.filter(
            (pl.col("oversold_depth") >= min_depth) & (pl.col("oversold_depth") < max_depth)
        )
        if len(layer) < 5:
            continue
        
        # 取前10只
        layer_top = layer.sort("abyss_score", descending=True).head(10)
        symbols = layer_top["symbol"].to_list()
        cur_prices = dict(zip(day_cs["symbol"].to_list(), day_cs["close"].to_list()))
        
        day_pos = trading_days.index(day)
        
        for horizon in [5]:
            future_idx = day_pos + horizon
            if future_idx >= len(trading_days):
                continue
            
            future_day = trading_days[future_idx]
            future_cs = cs_all.filter(pl.col("date") == future_day)
            if future_cs.is_empty():
                continue
            
            fut_prices = dict(zip(future_cs["symbol"].to_list(), future_cs["close"].to_list()))
            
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
                    "mean_ret": np.mean(returns),
                    "win_rate": sum(1 for r in returns if r > 0) / len(returns) * 100,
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

print("\nDone!")
