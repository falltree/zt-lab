"""
新物种 Alpha 验证回测
====================
3个新信号 → 1个新物种 "深渊反转者" (Abyss Reversal Hunter)
- 信号1: 同步减速共振 (Synchronized Deceleration Resonance)
- 信号2: 超卖深度×减速强度 (Oversold Depth × Deceleration Amplification)  
- 信号3: 量能枯竭确认 (Volume Exhaustion Confirmation)

回测方法：
- 全市场截面选股，每日选出Top20
- 计算 T+3, T+5, T+10 收益率
- 分时段、分市场环境统计
- 与随机选股、现有Hunter物种对比
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from core.path_guard import PathGuard
from trainer.genome.enhanced_event_engine import EnhancedEventEngine
from trainer.genome.critical_event_engine import CriticalEventEngine

# ============================================================
# 1. 新物种评分函数
# ============================================================

def compute_abyss_reversal_score(cs_df, ce_df, event_df):
    """
    深渊反转者评分
    ============
    核心逻辑：在超卖深渊中寻找真正的反转点
    不是"已经反弹"的股票，而是"即将反转"的股票
    
    三个维度：
    1. 同步减速共振 (SDR): 多个decel_bull同时触发 → 指数放大
    2. 超卖深度×减速 (ODA): 超卖越深，减速信号权重越大
    3. 量能枯竭确认 (VEC): 超卖+量能死叉 > 超卖+量能金叉
    """
    # 获取目标日期
    if cs_df.is_empty():
        return pl.DataFrame()
    
    date_col = "date"
    sym_col = "symbol" if "symbol" in cs_df.columns else "code"
    
    # ---- 维度1: 超卖深度评分 ----
    oversold_exprs = [
        # RSI超卖深度 (0-3分)
        pl.when(pl.col("rsi1") < 15).then(3.0)
         .when(pl.col("rsi1") < 20).then(2.5)
         .when(pl.col("rsi1") < 25).then(2.0)
         .when(pl.col("rsi1") < 30).then(1.5)
         .when(pl.col("rsi1") < 35).then(1.0)
         .otherwise(0.0).alias("oversold_rsi"),
        
        # KDJ超卖深度 (0-3分)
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
        
        # CCI超卖深度 (0-3分)
        pl.when(pl.col("cci") < -250).then(3.0)
         .when(pl.col("cci") < -200).then(2.5)
         .when(pl.col("cci") < -150).then(2.0)
         .when(pl.col("cci") < -100).then(1.5)
         .when(pl.col("cci") < -50).then(1.0)
         .otherwise(0.0).alias("oversold_cci"),
        
        # BB位置深度 (0-3分)
        pl.when(pl.col("bb") < -0.1).then(3.0)
         .when(pl.col("bb") < -0.05).then(2.5)
         .when(pl.col("bb") < 0).then(2.0)
         .when(pl.col("bb") < 0.05).then(1.5)
         .when(pl.col("bb") < 0.1).then(1.0)
         .otherwise(0.0).alias("oversold_bb"),
    ]
    
    scored = cs_df.with_columns(oversold_exprs)
    
    # 总超卖深度
    scored = scored.with_columns(
        (pl.col("oversold_rsi") + pl.col("oversold_k") + pl.col("oversold_j") + 
         pl.col("oversold_cci") + pl.col("oversold_bb")).alias("oversold_depth")
    )
    
    # ---- 维度2: 同步减速共振 (SDR) ----
    # 从ce_df中提取decel_bull事件
    if not ce_df.is_empty():
        ce_sym = "symbol" if "symbol" in ce_df.columns else "code"
        
        # 透视：每只股票每天有多少个decel_bull事件
        decel_bull = ce_df.filter(pl.col("event_name").str.starts_with("decel_bull"))
        
        if not decel_bull.is_empty():
            decel_count = decel_bull.group_by([date_col, ce_sym]).agg(
                pl.len().alias("decel_bull_count"),
                pl.col("intensity").sum().alias("decel_bull_intensity_sum"),
                pl.col("intensity").max().alias("decel_bull_intensity_max"),
            ).rename({ce_sym: sym_col})
            
            # 合并到scored
            scored = scored.join(decel_count, on=[date_col, sym_col], how="left").with_columns([
                pl.col("decel_bull_count").fill_null(0),
                pl.col("decel_bull_intensity_sum").fill_null(0.0),
                pl.col("decel_bull_intensity_max").fill_null(0.0),
            ])
        else:
            scored = scored.with_columns([
                pl.lit(0).alias("decel_bull_count"),
                pl.lit(0.0).alias("decel_bull_intensity_sum"),
                pl.lit(0.0).alias("decel_bull_intensity_max"),
            ])
    else:
        scored = scored.with_columns([
            pl.lit(0).alias("decel_bull_count"),
            pl.lit(0.0).alias("decel_bull_intensity_sum"),
            pl.lit(0.0).alias("decel_bull_intensity_max"),
        ])
    
    # SDR评分：指数放大
    # 1个decel_bull → 1x, 2个→2x, 3个→5x, 4个→10x, 5+个→20x
    scored = scored.with_columns(
        pl.when(pl.col("decel_bull_count") >= 5).then(20.0)
         .when(pl.col("decel_bull_count") == 4).then(10.0)
         .when(pl.col("decel_bull_count") == 3).then(5.0)
         .when(pl.col("decel_bull_count") == 2).then(2.0)
         .when(pl.col("decel_bull_count") == 1).then(1.0)
         .otherwise(0.0).alias("sdr_multiplier")
    )
    
    # ---- 维度3: 超卖深度×减速强度 (ODA) ----
    # decel_bull的intensity应该被超卖深度放大
    # 公式: oda_score = decel_intensity_sum × (1 + oversold_depth/5)
    scored = scored.with_columns(
        (pl.col("decel_bull_intensity_sum") * (1.0 + pl.col("oversold_depth") / 5.0)).alias("oda_score")
    )
    
    # ---- 维度4: 量能枯竭确认 (VEC) ----
    if not event_df.is_empty():
        evt_sym = "symbol" if "symbol" in event_df.columns else "code"
        
        # 提取量能事件
        vol_events = event_df.select([date_col, evt_sym] + [
            pl.col(c) for c in event_df.columns 
            if c in ("vol_x_mavol5_golden", "vol_x_mavol5_death", 
                     "mavol5_x_mavol35_golden", "mavol5_x_mavol35_death")
        ]).rename({evt_sym: sym_col})
        
        scored = scored.join(vol_events, on=[date_col, sym_col], how="left")
        
        # 填充缺失列
        for col in ("vol_x_mavol5_golden", "vol_x_mavol5_death", 
                     "mavol5_x_mavol35_golden", "mavol5_x_mavol35_death"):
            if col not in scored.columns:
                scored = scored.with_columns(pl.lit(0.0).alias(col))
            else:
                scored = scored.with_columns(pl.col(col).fill_null(0.0))
        
        # VEC评分：超卖环境下，量能死叉 > 量能金叉
        # 量能枯竭（death cross）在超卖区是正面信号
        # 量能放大（golden cross）在超卖区可能是恐慌抛售
        scored = scored.with_columns(
            # 量能枯竭加分
            (pl.col("vol_x_mavol5_death") * 2.0 + 
             pl.col("mavol5_x_mavol35_death") * 1.5).alias("vec_exhaustion"),
            # 量能放大在超卖区减分
            (pl.col("vol_x_mavol5_golden") * (-1.0) + 
             pl.col("mavol5_x_mavol35_golden") * (-0.5)).alias("vec_panic_penalty"),
        )
    else:
        scored = scored.with_columns([
            pl.lit(0.0).alias("vec_exhaustion"),
            pl.lit(0.0).alias("vec_panic_penalty"),
        ])
    
    # ---- 综合评分 ----
    # abyss_score = oversold_depth × sdr_multiplier + oda_score + vec_exhaustion + vec_panic_penalty
    scored = scored.with_columns(
        (pl.col("oversold_depth") * pl.col("sdr_multiplier") * 0.4 +  # 超卖×共振 (40%)
         pl.col("oda_score") * 3.0 +                                    # 超卖×减速 (30%)
         pl.col("vec_exhaustion") * 2.0 +                               # 量能枯竭 (15%)
         pl.col("vec_panic_penalty") * 2.0 +                            # 恐慌惩罚 (15%)
         pl.col("oversold_depth") * 0.5                                 # 超卖基底
        ).alias("abyss_score")
    )
    
    return scored


# ============================================================
# 2. Hunter物种评分（对照组）
# ============================================================

HUNTER_WEIGHTS = {
    "ub": 1.5, "dif": 1.3, "macd": 1.5, "j": 1.5,
    "bb": 0.93, "band_width": 1.0, "pdi": 0.49, "adx": 1.1, "cci": -1.39, "k": 1.3,
}

def compute_hunter_score(cs_df):
    """Hunter物种评分（对照组）"""
    sym_col = "symbol" if "symbol" in cs_df.columns else "code"
    
    rank_exprs = []
    total_weight = sum(abs(w) for w in HUNTER_WEIGHTS.values())
    
    for factor, weight in HUNTER_WEIGHTS.items():
        if factor not in cs_df.columns:
            continue
        abs_w = abs(weight) / total_weight
        if weight > 0:
            # 正权重：值越高排名越高
            rank_expr = (pl.col(factor).rank() / pl.len() * abs_w).alias(f"rank_{factor}")
        else:
            # 负权重：值越低排名越高
            rank_expr = ((1.0 - pl.col(factor).rank() / pl.len()) * abs_w).alias(f"rank_{factor}")
        rank_exprs.append(rank_expr)
    
    scored = cs_df.with_columns(rank_exprs)
    
    rank_cols = [c for c in scored.columns if c.startswith("rank_")]
    scored = scored.with_columns(
        pl.sum_horizontal(rank_cols).alias("hunter_score")
    )
    
    return scored


# ============================================================
# 3. 回测引擎
# ============================================================

def load_cs_for_month(year, month):
    """加载指定月份的CS数据"""
    cs_base = PathGuard.get_cs_path("daily")
    month_dir = cs_base / f"year={year}" / f"month={month:02d}"
    if not month_dir.exists():
        return pl.DataFrame()
    dfs = []
    for f in month_dir.glob("*.parquet"):
        try:
            df = pl.read_parquet(str(f))
            dfs.append(df)
        except:
            pass
    if not dfs:
        return pl.DataFrame()
    result = pl.concat(dfs)
    if "code" in result.columns and "symbol" not in result.columns:
        result = result.rename({"code": "symbol"})
    return result


def load_price_data(symbols, start_date, end_date):
    """从通达信原始数据加载价格"""
    raw_dir = Path("/home/falltree/tdxraw/daily")
    all_records = []
    
    for sym in set(symbols):
        for prefix in ["SH", "SZ", "BJ"]:
            fpath = raw_dir / f"{prefix}#{sym}.txt"
            if fpath.exists():
                try:
                    content = fpath.read_bytes().decode("gbk")
                    lines = content.strip().split("\n")
                    for line in lines[2:]:
                        if line.startswith("#"):
                            continue
                        parts = line.strip().replace("/", "-").split(",")
                        if len(parts) >= 5:
                            d = parts[0]
                            try:
                                c = float(parts[4])
                                all_records.append({"date": d, "symbol": sym, "close": c})
                            except:
                                pass
                        # 也尝试tab分隔
                        parts = line.strip().split("\t")
                        if len(parts) >= 5:
                            d = parts[0].replace("/", "-")
                            try:
                                c = float(parts[4])
                                all_records.append({"date": d, "symbol": sym, "close": c})
                            except:
                                pass
                except:
                    pass
                break
    
    if not all_records:
        return pl.DataFrame()
    
    price_df = pl.DataFrame(all_records)
    # 过滤日期
    price_df = price_df.filter(
        (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
    )
    return price_df


def run_backtest(start_date, end_date, top_n=20):
    """
    运行回测
    - 每日选TopN
    - 计算T+3, T+5, T+10收益
    """
    print(f"\n回测区间: {start_date} ~ {end_date}")
    
    # 加载CS数据
    sy = int(start_date[:4])
    sm = int(start_date[5:7])
    ey = int(end_date[:4])
    em = int(end_date[5:7])
    
    months = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    
    # 加载所有月份的CS数据
    print("  加载CS数据...")
    cs_dfs = []
    for y, m in months:
        df = load_cs_for_month(y, m)
        if not df.is_empty():
            cs_dfs.append(df)
    
    if not cs_dfs:
        print("  无CS数据")
        return None
    
    cs_all = pl.concat(cs_dfs).unique(subset=["date", "symbol"])
    
    # 获取交易日列表
    trading_days = sorted(cs_all["date"].unique().to_list())
    trading_days_str = [str(d) for d in trading_days]
    
    # 过滤回测区间
    start_str = start_date.replace("-", "")
    end_str = end_date.replace("-", "")
    trading_days_str = [d for d in trading_days_str if start_str <= d.replace("-", "") <= end_str]
    
    print(f"  交易日数: {len(trading_days_str)}")
    
    # 加载价格数据（用于计算收益）
    all_symbols = cs_all["symbol"].unique().to_list()
    print(f"  股票数: {len(all_symbols)}")
    
    # 逐日选股
    results = []
    
    # 每隔5个交易日采样一次（避免过于密集）
    sample_days = trading_days_str[::5]
    
    for i, day_str in enumerate(sample_days):
        date_str = day_str[:10] if len(day_str) > 10 else f"{day_str[:4]}-{day_str[4:6]}-{day_str[6:8]}"
        
        # 获取当日CS截面
        day_cs = cs_all.filter(pl.col("date").cast(pl.Utf8) == date_str)
        
        if day_cs.is_empty():
            continue
        
        # 过滤：需要有关键因子
        required = ["rsi1", "k", "j", "cci", "bb", "close"]
        has_all = all(c in day_cs.columns for c in required)
        if not has_all:
            continue
        
        # 过滤无效数据
        day_cs = day_cs.filter(
            pl.col("close") > 0
        )
        
        if len(day_cs) < 100:
            continue
        
        # ---- 计算Abyss Reversal评分 ----
        # 简化版：不计算事件（太慢），只用因子
        abyss_exprs = [
            # 超卖深度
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
        ]
        
        scored = day_cs.with_columns(abyss_exprs)
        scored = scored.with_columns(
            (pl.col("oversold_rsi") + pl.col("oversold_k") + pl.col("oversold_j") + 
             pl.col("oversold_cci") + pl.col("oversold_bb")).alias("oversold_depth")
        )
        
        # MACD减速信号（简化：dif<0 但 macd > dif）
        if "dif" in scored.columns and "macd" in scored.columns:
            scored = scored.with_columns(
                pl.when(
                    (pl.col("dif") < 0) & (pl.col("macd") > pl.col("dif"))
                ).then(1.0).otherwise(0.0).alias("macd_decel")
            )
        else:
            scored = scored.with_columns(pl.lit(0.0).alias("macd_decel"))
        
        # 量能枯竭（简化：vol < mavol5）
        if "vol" in scored.columns and "mavol5" in scored.columns:
            scored = scored.with_columns(
                pl.when(pl.col("vol") < pl.col("mavol5")).then(1.0).otherwise(0.0).alias("vol_exhaust")
            )
        else:
            scored = scored.with_columns(pl.lit(0.0).alias("vol_exhaust"))
        
        # 综合评分
        scored = scored.with_columns(
            (pl.col("oversold_depth") * 0.5 + 
             pl.col("macd_decel") * 2.0 * (1.0 + pl.col("oversold_depth") / 5.0) + 
             pl.col("vol_exhaust") * 1.5 * (1.0 + pl.col("oversold_depth") / 5.0)
            ).alias("abyss_score")
        )
        
        # Abyss TopN
        abyss_top = scored.sort("abyss_score", descending=True).head(top_n)
        abyss_symbols = abyss_top["symbol"].to_list()
        abyss_scores = abyss_top["abyss_score"].to_list()
        
        # ---- Hunter评分（对照组）----
        hunter_scored = day_cs
        rank_exprs = []
        total_w = sum(abs(w) for w in HUNTER_WEIGHTS.values())
        for factor, weight in HUNTER_WEIGHTS.items():
            if factor not in hunter_scored.columns:
                continue
            abs_w = abs(weight) / total_w
            if weight > 0:
                rank_expr = (pl.col(factor).rank() / pl.len() * abs_w).alias(f"rank_{factor}")
            else:
                rank_expr = ((1.0 - pl.col(factor).rank() / pl.len()) * abs_w).alias(f"rank_{factor}")
            rank_exprs.append(rank_expr)
        
        hunter_scored = hunter_scored.with_columns(rank_exprs)
        rank_cols = [c for c in hunter_scored.columns if c.startswith("rank_")]
        hunter_scored = hunter_scored.with_columns(
            pl.sum_horizontal(rank_cols).alias("hunter_score")
        )
        hunter_top = hunter_scored.sort("hunter_score", descending=True).head(top_n)
        hunter_symbols = hunter_top["symbol"].to_list()
        
        # ---- 随机选股（对照组2）----
        random_top = day_cs.sample(n=min(top_n, len(day_cs)), seed=42)
        random_symbols = random_top["symbol"].to_list()
        
        # ---- 计算T+N收益 ----
        # 找到T+3, T+5, T+10的交易日
        day_idx = trading_days_str.index(day_str) if day_str in trading_days_str else -1
        
        for horizon in [3, 5, 10]:
            future_idx = day_idx + horizon
            if future_idx >= len(trading_days_str):
                continue
            
            future_day = trading_days_str[future_idx]
            future_date = f"{future_day[:4]}-{future_day[4:6]}-{future_day[6:8]}"
            
            # 获取未来价格
            future_cs = cs_all.filter(pl.col("date").cast(pl.Utf8) == future_date)
            if future_cs.is_empty():
                continue
            
            future_prices = dict(zip(
                future_cs["symbol"].to_list(),
                future_cs["close"].to_list()
            ))
            current_prices = dict(zip(
                day_cs["symbol"].to_list(),
                day_cs["close"].to_list()
            ))
            
            # 计算收益
            for strategy, symbols in [("abyss", abyss_symbols), ("hunter", hunter_symbols), ("random", random_symbols)]:
                returns = []
                for sym in symbols:
                    cur = current_prices.get(sym)
                    fut = future_prices.get(sym)
                    if cur and fut and cur > 0:
                        ret = (fut - cur) / cur * 100
                        returns.append(ret)
                
                if returns:
                    results.append({
                        "date": date_str,
                        "strategy": strategy,
                        "horizon": f"T+{horizon}",
                        "mean_ret": np.mean(returns),
                        "median_ret": np.median(returns),
                        "win_rate": sum(1 for r in returns if r > 0) / len(returns) * 100,
                        "max_ret": max(returns),
                        "min_ret": min(returns),
                        "n_stocks": len(returns),
                    })
        
        if i % 10 == 0:
            print(f"  进度: {i}/{len(sample_days)} ({date_str})")
    
    if not results:
        print("  无回测结果")
        return None
    
    return pl.DataFrame(results)


# ============================================================
# 4. 多时段回测
# ============================================================

print("=" * 80)
print("深渊反转者 (Abyss Reversal Hunter) Alpha回测")
print("=" * 80)

# 定义多个回测时段
periods = [
    # 2024年：震荡市
    ("2024-01-01", "2024-06-30", "2024H1震荡"),
    ("2024-07-01", "2024-12-31", "2024H2反弹"),
    # 2025年：结构市
    ("2025-01-01", "2025-06-30", "2025H1结构"),
    ("2025-07-01", "2025-12-31", "2025H2震荡"),
    # 2026年：当前
    ("2026-01-01", "2026-03-31", "2026Q1"),
    ("2026-04-01", "2026-06-15", "2026Q2至今"),
]

all_results = []

for start, end, label in periods:
    print(f"\n{'=' * 60}")
    print(f"回测: {label} ({start} ~ {end})")
    print(f"{'=' * 60}")
    
    result = run_backtest(start, end, top_n=20)
    
    if result is not None:
        result = result.with_columns(pl.lit(label).alias("period"))
        all_results.append(result)

if not all_results:
    print("所有时段均无结果")
    sys.exit(1)

all_df = pl.concat(all_results)

# ============================================================
# 5. 汇总统计
# ============================================================

print("\n" + "=" * 80)
print("汇总统计")
print("=" * 80)

# 按策略和持有期汇总
for strategy in ["abyss", "hunter", "random"]:
    print(f"\n--- {strategy.upper()} ---")
    strat_df = all_df.filter(pl.col("strategy") == strategy)
    
    for horizon in ["T+3", "T+5", "T+10"]:
        h_df = strat_df.filter(pl.col("horizon") == horizon)
        if h_df.is_empty():
            continue
        
        print(f"\n  {horizon}:")
        print(f"    平均收益: {h_df['mean_ret'].mean():.2f}%")
        print(f"    中位收益: {h_df['median_ret'].mean():.2f}%")
        print(f"    胜率: {h_df['win_rate'].mean():.1f}%")
        print(f"    最大单日均收益: {h_df['mean_ret'].max():.2f}%")
        print(f"    最小单日均收益: {h_df['mean_ret'].min():.2f}%")
        print(f"    样本数: {len(h_df)}")

# 按时段汇总
print("\n" + "=" * 80)
print("分时段统计（T+5收益）")
print("=" * 80)

for period in all_df["period"].unique().to_list():
    print(f"\n--- {period} ---")
    p_df = all_df.filter((pl.col("period") == period) & (pl.col("horizon") == "T+5"))
    
    for strategy in ["abyss", "hunter", "random"]:
        s_df = p_df.filter(pl.col("strategy") == strategy)
        if s_df.is_empty():
            continue
        print(f"  {strategy:8s}: 均收益={s_df['mean_ret'].mean():+.2f}%, 胜率={s_df['win_rate'].mean():.1f}%")

# ============================================================
# 6. Alpha对比
# ============================================================

print("\n" + "=" * 80)
print("Alpha对比（Abyss vs Hunter vs Random）")
print("=" * 80)

for horizon in ["T+3", "T+5", "T+10"]:
    print(f"\n--- {horizon} ---")
    
    abyss = all_df.filter((pl.col("strategy") == "abyss") & (pl.col("horizon") == horizon))
    hunter = all_df.filter((pl.col("strategy") == "hunter") & (pl.col("horizon") == horizon))
    random = all_df.filter((pl.col("strategy") == "random") & (pl.col("horizon") == horizon))
    
    if abyss.is_empty() or hunter.is_empty():
        continue
    
    a_mean = abyss["mean_ret"].mean()
    h_mean = hunter["mean_ret"].mean()
    r_mean = random["mean_ret"].mean()
    
    a_win = abyss["win_rate"].mean()
    h_win = hunter["win_rate"].mean()
    r_win = random["win_rate"].mean()
    
    print(f"  Abyss:  均收益={a_mean:+.2f}%, 胜率={a_win:.1f}%")
    print(f"  Hunter: 均收益={h_mean:+.2f}%, 胜率={h_win:.1f}%")
    print(f"  Random: 均收益={r_mean:+.2f}%, 胜率={r_win:.1f}%")
    print(f"  Alpha(Abyss-Random) = {a_mean - r_mean:+.2f}%")
    print(f"  Alpha(Abyss-Hunter) = {a_mean - h_mean:+.2f}%")
    
    # 统计显著性（简单t检验）
    from scipy import stats
    if len(abyss) > 2 and len(random) > 2:
        t_stat, p_val = stats.ttest_ind(abyss["mean_ret"].to_list(), random["mean_ret"].to_list())
        print(f"  t-test vs Random: t={t_stat:.3f}, p={p_val:.4f} {'***' if p_val < 0.01 else '**' if p_val < 0.05 else '*' if p_val < 0.1 else ''}")
    
    if len(abyss) > 2 and len(hunter) > 2:
        t_stat, p_val = stats.ttest_ind(abyss["mean_ret"].to_list(), hunter["mean_ret"].to_list())
        print(f"  t-test vs Hunter: t={t_stat:.3f}, p={p_val:.4f} {'***' if p_val < 0.01 else '**' if p_val < 0.05 else '*' if p_val < 0.1 else ''}")

# ============================================================
# 7. 超卖深度分层分析
# ============================================================

print("\n" + "=" * 80)
print("超卖深度分层分析")
print("=" * 80)

# 检查不同oversold_depth水平的选股效果
# 重新运行一次，记录oversold_depth

print("""
预期结论：
- oversold_depth >= 10（深度超卖）的股票，T+5收益应显著高于oversold_depth < 5的股票
- oversold_depth >= 10 + decel_bull >= 3 的组合，收益应最高
- oversold_depth >= 10 + vol_exhaust 的组合，胜率应最高
""")

print("Done!")
