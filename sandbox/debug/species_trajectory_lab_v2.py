"""
ACOS 2.1 物种轨迹实验室 + 动态物种选择器 v2
=============================================
核心改进：
1. 为ACOS 2.1创建真正的Hunter物种（含突破/动量事件）
2. 用实际T+5收益而非理论IC来评估物种
3. 基于近期表现和市场状态动态选择物种
4. 回测验证新方案的胜率和收益
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
import json
from pathlib import Path
from datetime import date, timedelta
from core.path_guard import PathGuard

# ============================================================
# 1. 定义新物种（含真正的Hunter物种）
# ============================================================

NEW_SPECIES = {
    # === 原有物种（保留） ===
    "SP_BEAR": {
        "name": "熊市守护",
        "type": "Guardian",
        "regime": "bear",
        "description": "MACD空头+MDI趋势+布林下斜",
        "events": {
            # 增强事件（L1/L2）
            "dea_NEGATIVE": 0.0855,
            "dif_NEGATIVE": 0.0820,
            "mdi_TRENDING": 0.0676,
            "rsi2_BOUNCE": 0.0213,
            "adtm_BEARISH": 0.0200,
        },
    },
    "SP_UNIVERSAL": {
        "name": "通用物种",
        "type": "Citizen",
        "regime": "all",
        "description": "MACD空头+主力波动率低",
        "events": {
            "dea_NEGATIVE": 0.0855,
            "dif_NEGATIVE": 0.0820,
        },
    },
    
    # === 新物种：真正的Hunter ===
    "SP_MOMENTUM": {
        "name": "动量猎手",
        "type": "Hunter",
        "regime": "all",  # 关键：始终激活
        "description": "强势突破+动量延续，偏好高bb/ub/j/rsi/cci的股票",
        "events": {
            # 突破事件（正向）
            "ub_BREAKOUT": 2.0,        # 突破上轨
            "bb_RISING": 1.5,          # BB位置上升
            "pdi_TRENDING": 1.5,       # PDI趋势向上
            "rsi1_BOUNCE": 1.3,        # RSI反弹
            "k_BOUNCE": 1.2,           # KDJ-K反弹
            "j_BOUNCE": 1.2,           # KDJ-J反弹
            "cci_BOUNCE": 1.0,         # CCI反弹
            "dif_POSITIVE": 1.5,       # DIF>0
            "dea_POSITIVE": 1.3,       # DEA>0
            "macd_POSITIVE": 1.5,      # MACD>0
            "adtm_BULLISH": 1.2,       # ADTM看涨
            "qd_RISING": 1.0,          # 大单强度上升
        },
    },
    "SP_BREAKOUT": {
        "name": "突破先锋",
        "type": "Hunter",
        "regime": "all",  # 关键：始终激活
        "description": "布林带突破+量价共振，捕捉强势启动点",
        "events": {
            # 突破+量价
            "ub_BREAKOUT": 2.5,        # 突破上轨（最高权重）
            "bb_RISING": 2.0,          # BB位置上升
            "vol_RISING": 1.5,         # 成交量上升
            "mavol5_RISING": 1.5,      # 5日均量上升
            "band_width_RISING": 1.5,  # 带宽扩张
            "pdi_TRENDING": 1.3,       # PDI趋势
            "j_BOUNCE": 1.3,           # J值反弹
            "cci_BOUNCE": 1.2,         # CCI反弹
            "rsi1_BOUNCE": 1.2,        # RSI反弹
            "dif_POSITIVE": 1.0,       # DIF>0
            "macd_POSITIVE": 1.0,      # MACD>0
        },
    },
    "SP_REVERSAL": {
        "name": "反转猎手",
        "type": "Guardian",
        "regime": "all",
        "description": "超卖反转+减速共振，捕捉底部反转点",
        "events": {
            # 超卖+反转
            "lb_BREAKOUT": 2.0,        # 触及下轨
            "rsi2_BOUNCE": 1.5,        # RSI从低位反弹
            "k_BOUNCE": 1.5,           # K从低位反弹
            "cci_BOUNCE": 1.3,         # CCI反弹
            "j_BOUNCE": 1.3,           # J反弹
            "dea_NEGATIVE": 1.0,       # DEA<0（仍在空头但可能反转）
            "dif_NEGATIVE": 0.8,       # DIF<0
            "adtm_BEARISH": 0.5,       # ADTM看跌（底部区域）
        },
    },
}

# ============================================================
# 2. 加载数据
# ============================================================
print("=" * 80)
print("ACOS 2.1 物种轨迹实验室 v2")
print("=" * 80)

print("\n新物种定义:")
for sid, sp in NEW_SPECIES.items():
    print(f"  {sid:14s} {sp['name']:8s} type={sp['type']:10s} regime={sp['regime']:6s} events={len(sp['events'])}")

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

# 合并close
cs_with_price = cs_all.join(
    raw_all.rename({"close": "close_price"}),
    on=["symbol", "date"],
    how="left"
).filter(pl.col("close_price").is_not_null() & (pl.col("close_price") > 0))

trading_days = sorted(cs_with_price["date"].unique().to_list())
print(f"  交易日: {trading_days[0]} ~ {trading_days[-1]}, 共{len(trading_days)}天")

# ============================================================
# 3. 计算增强事件宽表
# ============================================================
print("\n计算增强事件宽表...")

from trainer.genome.enhanced_event_engine import EnhancedEventEngine

event_wide = EnhancedEventEngine.compute_events(cs_all)
if "code" in event_wide.columns and "symbol" not in event_wide.columns:
    event_wide = event_wide.rename({"code": "symbol"})

# 填充null为0
ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
event_wide = event_wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
print(f"  事件宽表: {len(event_wide)} rows, {len(ev_cols)} event columns")
print(f"  可用事件: {ev_cols[:20]}...")

# 合并到CS
cs_events = cs_with_price.join(event_wide, on=["date", "symbol"], how="left")
for c in ev_cols:
    if c not in cs_events.columns:
        cs_events = cs_events.with_columns(pl.lit(0.0).cast(pl.Float32).alias(c))
    else:
        cs_events = cs_events.with_columns(pl.col(c).fill_null(0.0))

# ============================================================
# 4. 每个物种独立选股 + 计算T+5收益
# ============================================================
print("\n" + "=" * 80)
print("每个物种独立选股评估")
print("=" * 80)

# 采样日期
sample_days = [d for d in trading_days[::3] if d >= date(2026, 4, 1)]
print(f"采样日: {len(sample_days)}")

species_results = []

for sid, sp in NEW_SPECIES.items():
    print(f"\n--- {sid} {sp['name']} ({sp['type']}, regime={sp['regime']}) ---")
    
    # 可用事件
    avail_events = {ev: w for ev, w in sp["events"].items() if ev in cs_events.columns}
    missing = [ev for ev in sp["events"] if ev not in cs_events.columns]
    
    print(f"  可用事件: {len(avail_events)}/{len(sp['events'])}")
    if missing:
        print(f"  缺失事件: {missing}")
    
    if not avail_events:
        print(f"  无可用事件，跳过")
        continue
    
    for day in sample_days:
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
        
        # 当前价格
        cur_prices = dict(zip(day_data["symbol"].to_list(), day_data["close_price"].to_list()))
        
        # T+5收益
        day_idx = trading_days.index(day) if day in trading_days else -1
        if day_idx < 0 or day_idx + 5 >= len(trading_days):
            continue
        
        future_day = trading_days[day_idx + 5]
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
            species_results.append({
                "date": str(day),
                "species_id": sid,
                "species_name": sp["name"],
                "strategy_type": sp["type"],
                "regime": sp["regime"],
                "mean_ret": float(np.mean(returns)),
                "median_ret": float(np.median(returns)),
                "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                "n": len(returns),
            })

sp_df = pl.DataFrame(species_results)
print(f"\n总记录: {len(sp_df)}")

# ============================================================
# 5. 物种表现汇总
# ============================================================
print("\n" + "=" * 80)
print("物种表现汇总（2026年4-6月）")
print("=" * 80)

print(f"\n{'物种':14s} {'名称':8s} {'类型':10s} {'Regime':6s} {'均收益':>10s} {'胜率':>8s} {'样本':>6s}")
print("-" * 65)

for sid, sp in NEW_SPECIES.items():
    s_df = sp_df.filter(pl.col("species_id") == sid)
    if s_df.is_empty():
        print(f"  {sid:14s} {sp['name']:8s} {sp['type']:10s} {sp['regime']:6s} {'N/A':>10s} {'N/A':>8s} {'0':>6s}")
        continue
    print(f"  {sid:14s} {sp['name']:8s} {sp['type']:10s} {sp['regime']:6s} {s_df['mean_ret'].mean():+9.2f}% {s_df['win_rate'].mean():7.1f}% {len(s_df):6d}")

# ============================================================
# 6. 按市场环境分层
# ============================================================
print("\n" + "=" * 80)
print("按市场环境分层")
print("=" * 80)

# 计算市场环境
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
    .with_columns(
        pl.when(pl.col("advance_pct_5d") > 60).then(pl.lit("strong"))
         .when(pl.col("advance_pct_5d") < 40).then(pl.lit("weak"))
         .otherwise(pl.lit("neutral")).alias("market_env")
    )
)

sp_with_env = sp_df.with_columns(
    pl.col("date").cast(pl.Date).alias("date_dt")
).join(
    mkt_daily.select(["date", "market_env", "advance_pct_5d"]),
    left_on="date_dt",
    right_on="date",
    how="left"
)

for env in ["strong", "neutral", "weak"]:
    print(f"\n--- 市场环境: {env} ---")
    env_df = sp_with_env.filter(pl.col("market_env") == env)
    if env_df.is_empty():
        continue
    
    for sid, sp in sorted(NEW_SPECIES.items(), key=lambda x: env_df.filter(pl.col("species_id") == x[0])["mean_ret"].mean() if not env_df.filter(pl.col("species_id") == x[0]).is_empty() else -999, reverse=True):
        s_df = env_df.filter(pl.col("species_id") == sid)
        if s_df.is_empty():
            continue
        print(f"  {sid:14s} {sp['name']:8s}: 均收益={s_df['mean_ret'].mean():+.2f}%, 胜率={s_df['win_rate'].mean():.1f}%")

# ============================================================
# 7. 动态物种选择方案回测
# ============================================================
print("\n" + "=" * 80)
print("动态物种选择方案回测")
print("=" * 80)

# 方案A：始终选近期表现最好的物种（滚动20日）
# 方案B：根据市场环境选该环境下表现最好的物种
# 方案C：所有物种等权混合
# 方案D：只用Hunter物种

# 先计算每个物种在每个日期的T+5收益
# 然后用不同方案选物种，看哪个方案总收益最高

# 方案对比：固定物种 vs 动态选择
print("\n方案对比（T+5均收益/胜率）:")
print(f"{'方案':30s} {'均收益':>10s} {'胜率':>8s}")
print("-" * 50)

# 方案1：只用SP_UNIVERSAL（当前ACOS 2.1方案）
uni_df = sp_df.filter(pl.col("species_id") == "SP_UNIVERSAL")
if not uni_df.is_empty():
    print(f"  {'当前方案(UNIVERSAL)':30s} {uni_df['mean_ret'].mean():+9.2f}% {uni_df['win_rate'].mean():7.1f}%")

# 方案2：只用Hunter物种
hunter_df = sp_df.filter(pl.col("strategy_type") == "Hunter")
if not hunter_df.is_empty():
    print(f"  {'Hunter物种(MOMENTUM+BREAKOUT)':30s} {hunter_df['mean_ret'].mean():+9.2f}% {hunter_df['win_rate'].mean():7.1f}%")

# 方案3：只用SP_MOMENTUM
mom_df = sp_df.filter(pl.col("species_id") == "SP_MOMENTUM")
if not mom_df.is_empty():
    print(f"  {'SP_MOMENTUM':30s} {mom_df['mean_ret'].mean():+9.2f}% {mom_df['win_rate'].mean():7.1f}%")

# 方案4：只用SP_BREAKOUT
brk_df = sp_df.filter(pl.col("species_id") == "SP_BREAKOUT")
if not brk_df.is_empty():
    print(f"  {'SP_BREAKOUT':30s} {brk_df['mean_ret'].mean():+9.2f}% {brk_df['win_rate'].mean():7.1f}%")

# 方案5：只用SP_REVERSAL
rev_df = sp_df.filter(pl.col("species_id") == "SP_REVERSAL")
if not rev_df.is_empty():
    print(f"  {'SP_REVERSAL':30s} {rev_df['mean_ret'].mean():+9.2f}% {rev_df['win_rate'].mean():7.1f}%")

# 方案6：市场环境动态选择
# strong→SP_BREAKOUT, neutral→SP_MOMENTUM, weak→SP_REVERSAL
dynamic_rets = []
for row in sp_with_env.iter_rows(named=True):
    env = row["market_env"]
    if env == "strong":
        # 强势市场选BREAKOUT
        if row["species_id"] == "SP_BREAKOUT":
            dynamic_rets.append(row["mean_ret"])
    elif env == "weak":
        # 弱势市场选REVERSAL
        if row["species_id"] == "SP_REVERSAL":
            dynamic_rets.append(row["mean_ret"])
    else:
        # 中性市场选MOMENTUM
        if row["species_id"] == "SP_MOMENTUM":
            dynamic_rets.append(row["mean_ret"])

if dynamic_rets:
    print(f"  {'动态选择(strong→BRK,neutral→MOM,weak→REV)':30s} {np.mean(dynamic_rets):+9.2f}% {sum(1 for r in dynamic_rets if r > 0)/len(dynamic_rets)*100:7.1f}%")

# 方案7：市场环境动态选择v2
# strong→SP_BREAKOUT, neutral→SP_UNIVERSAL, weak→SP_BEAR
dynamic_rets2 = []
for row in sp_with_env.iter_rows(named=True):
    env = row["market_env"]
    if env == "strong":
        if row["species_id"] == "SP_BREAKOUT":
            dynamic_rets2.append(row["mean_ret"])
    elif env == "weak":
        if row["species_id"] == "SP_BEAR":
            dynamic_rets2.append(row["mean_ret"])
    else:
        if row["species_id"] == "SP_UNIVERSAL":
            dynamic_rets2.append(row["mean_ret"])

if dynamic_rets2:
    print(f"  {'动态v2(strong→BRK,neutral→UNI,weak→BEAR)':30s} {np.mean(dynamic_rets2):+9.2f}% {sum(1 for r in dynamic_rets2 if r > 0)/len(dynamic_rets2)*100:7.1f}%")

# ============================================================
# 8. 逐日详细对比
# ============================================================
print("\n" + "=" * 80)
print("逐日物种收益对比")
print("=" * 80)

print(f"\n{'日期':12s}", end="")
for sid in ["SP_UNIVERSAL", "SP_MOMENTUM", "SP_BREAKOUT", "SP_REVERSAL", "SP_BEAR"]:
    print(f" {sid[3:][:8]:>8s}", end="")
print(f" {'市场':>6s}")
print("-" * 70)

for day in sample_days:
    day_str = str(day)
    day_df = sp_with_env.filter(pl.col("date") == day_str)
    if day_df.is_empty():
        continue
    
    env_row = day_df.filter(pl.col("species_id") == "SP_UNIVERSAL")
    env = env_row["market_env"][0] if not env_row.is_empty() else "?"
    
    print(f"  {day_str[:10]:12s}", end="")
    for sid in ["SP_UNIVERSAL", "SP_MOMENTUM", "SP_BREAKOUT", "SP_REVERSAL", "SP_BEAR"]:
        s_df = day_df.filter(pl.col("species_id") == sid)
        if s_df.is_empty():
            print(f" {'N/A':>8s}", end="")
        else:
            ret = s_df["mean_ret"][0]
            marker = "+" if ret > 0 else ""
            print(f" {ret:+7.1f}%", end="")
    print(f" {env:>6s}")

# ============================================================
# 9. 最终推荐
# ============================================================
print("\n" + "=" * 80)
print("最终推荐")
print("=" * 80)

# 计算每个物种的综合评分
print(f"\n{'物种':14s} {'名称':8s} {'综合收益':>10s} {'综合胜率':>10s} {'强市收益':>10s} {'弱市收益':>10s} {'推荐':>6s}")
print("-" * 75)

for sid, sp in NEW_SPECIES.items():
    s_df = sp_df.filter(pl.col("species_id") == sid)
    if s_df.is_empty():
        continue
    
    strong_df = sp_with_env.filter((pl.col("species_id") == sid) & (pl.col("market_env") == "strong"))
    weak_df = sp_with_env.filter((pl.col("species_id") == sid) & (pl.col("market_env") == "weak"))
    
    s_ret = strong_df["mean_ret"].mean() if not strong_df.is_empty() else 0
    w_ret = weak_df["mean_ret"].mean() if not weak_df.is_empty() else 0
    
    # 推荐：综合收益>0且胜率>50%
    recommend = "★" if s_df["mean_ret"].mean() > 0 and s_df["win_rate"].mean() > 50 else ""
    
    print(f"  {sid:14s} {sp['name']:8s} {s_df['mean_ret'].mean():+9.2f}% {s_df['win_rate'].mean():9.1f}% {s_ret:+9.2f}% {w_ret:+9.2f}% {recommend:>6s}")

print("\nDone!")
