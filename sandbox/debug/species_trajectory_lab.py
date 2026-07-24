"""
物种轨迹实验室 (Species Trajectory Lab)
========================================
目标：评估每个物种的实际预测能力，找出最适合当前市场的物种

核心思路：
1. 每个物种独立选Top20 → 计算T+5实际收益
2. 计算市场轨迹（指数收益、波动率、宽度等）
3. 物种收益 vs 市场轨迹的相关性 → 找出物种-市场匹配关系
4. 基于近期表现动态选择最优物种

输出：
- 每个物种的近期胜率、均收益
- 物种-市场相关性矩阵
- 动态物种推荐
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
# 1. 加载数据
# ============================================================
print("=" * 80)
print("物种轨迹实验室")
print("=" * 80)

# 加载物种注册表
SPECIES_REGISTRY_PATH = Path("/home/falltree/zt-lab/storage/predictions/acos21/species_registry.parquet")
species_registry = pl.read_parquet(str(SPECIES_REGISTRY_PATH))
print(f"\n物种数: {len(species_registry)}")

# 解析每个物种的事件
species_list = []
for row in species_registry.iter_rows(named=True):
    ic_map = json.loads(row["event_ic_map"]) if row["event_ic_map"] else {}
    overall_ic = json.loads(row["event_overall_ic_map"]) if row["event_overall_ic_map"] else {}
    combo_members = json.loads(row["combo_members"]) if row["combo_members"] else {}
    
    species_list.append({
        "species_id": row["species_id"],
        "species_name": row["species_name"],
        "strategy_type": row["strategy_type"],
        "regime": row["regime"],
        "mean_ic": row["mean_ic"],
        "event_ic_map": ic_map,
        "event_overall_ic_map": overall_ic,
        "combo_members": combo_members,
        "all_events": list(set(list(ic_map.keys()) + list(overall_ic.keys()))),
    })

print("\n物种列表:")
for sp in species_list:
    print(f"  {sp['species_id']:12s} {sp['species_name']:10s} type={sp['strategy_type']:10s} regime={sp['regime']:10s} mean_ic={sp['mean_ic']:.4f} events={len(sp['all_events'])}")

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
print(f"  CS: {len(cs_all)} rows")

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
print(f"  Raw: {len(raw_all)} rows")

# 合并close到CS
cs_with_price = cs_all.join(
    raw_all.rename({"close": "close_price"}),
    on=["symbol", "date"],
    how="left"
).filter(pl.col("close_price").is_not_null() & (pl.col("close_price") > 0))
print(f"  CS+Price: {len(cs_with_price)} rows")

# 交易日
trading_days = sorted(cs_with_price["date"].unique().to_list())
print(f"  交易日: {trading_days[0]} ~ {trading_days[-1]}, 共{len(trading_days)}天")

# ============================================================
# 2. 计算事件宽表（一次性，所有物种共享）
# ============================================================
print("\n计算事件宽表...")

# 收集所有需要的事件名
all_event_names = set()
for sp in species_list:
    all_event_names.update(sp["all_events"])

need_traj = any(e.startswith("trj_") for e in all_event_names)
need_enhanced = any(not e.startswith("trj_") and not e.startswith("L3_") for e in all_event_names)
need_critical = any(e.startswith("L3_") for e in all_event_names)

print(f"  需要轨迹: {need_traj}, 增强事件: {need_enhanced}, 临界事件: {need_critical}")

wide_frags = []

# 轨迹特征
if need_traj:
    print("  计算轨迹特征...")
    try:
        from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
        traj_df = TrajectoryEngine.compute(cs_all)
        if "code" in traj_df.columns and "symbol" not in traj_df.columns:
            traj_df = traj_df.rename({"code": "symbol"})
        avail_traj = [c for c in traj_df.columns if c in all_event_names]
        if avail_traj:
            wide_frags.append(traj_df.select(["date", "symbol"] + avail_traj))
            print(f"    轨迹: {len(avail_traj)} events available")
        del traj_df
    except Exception as e:
        print(f"    轨迹计算失败: {e}")

# 增强事件
if need_enhanced:
    print("  计算增强事件...")
    try:
        from trainer.genome.enhanced_event_engine import EnhancedEventEngine
        event_df = EnhancedEventEngine.compute_events(cs_all)
        if "code" in event_df.columns and "symbol" not in event_df.columns:
            event_df = event_df.rename({"code": "symbol"})
        avail_enh = [c for c in event_df.columns if c in all_event_names]
        if avail_enh:
            wide_frags.append(event_df.select(["date", "symbol"] + avail_enh))
            print(f"    增强: {len(avail_enh)} events available")
        del event_df
    except Exception as e:
        print(f"    增强事件计算失败: {e}")

# 临界事件
if need_critical:
    print("  计算临界事件...")
    try:
        from trainer.genome.critical_event_engine import CriticalEventEngine
        ce_df = CriticalEventEngine.compute_events(cs_all)
        if "code" in ce_df.columns and "symbol" not in ce_df.columns:
            ce_df = ce_df.rename({"code": "symbol"})
        
        # 透视
        avail_crit = [c for c in ce_df["event_name"].unique().to_list() if f"L3_{c}" in all_event_names or c in all_event_names]
        if avail_crit:
            pivoted = ce_df.filter(pl.col("event_name").is_in(avail_crit)).pivot(
                on="event_name", index=["date", "symbol"], values="intensity"
            )
            # 重命名加L3_前缀
            rename_map = {c: f"L3_{c}" for c in pivoted.columns if c not in ("date", "symbol")}
            pivoted = pivoted.rename(rename_map)
            avail_pivoted = [c for c in pivoted.columns if c in all_event_names]
            if avail_pivoted:
                wide_frags.append(pivoted.select(["date", "symbol"] + avail_pivoted))
                print(f"    临界: {len(avail_pivoted)} events available")
            del pivoted
        del ce_df
    except Exception as e:
        print(f"    临界事件计算失败: {e}")

# 合并事件宽表
if not wide_frags:
    print("无法计算事件！")
    sys.exit(1)

event_wide = wide_frags[0]
for frag in wide_frags[1:]:
    event_wide = event_wide.join(frag, on=["date", "symbol"], how="left")
del wide_frags

# 填充null为0
ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
event_wide = event_wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])
print(f"  事件宽表: {len(event_wide)} rows, {len(ev_cols)} event columns")

# ============================================================
# 3. 计算市场轨迹
# ============================================================
print("\n计算市场轨迹...")

mkt_daily = (
    cs_with_price.sort(["symbol", "date"])
    .with_columns((pl.col("close_price").pct_change().over("symbol")).alias("daily_ret"))
    .filter(pl.col("daily_ret").is_not_null())
    .group_by("date")
    .agg([
        pl.col("daily_ret").mean().alias("mkt_ret"),
        pl.col("daily_ret").std().alias("mkt_vol"),
        (pl.col("daily_ret") > 0).sum().alias("advancing"),
        pl.len().alias("total_stocks"),
    ])
    .sort("date")
    .with_columns([
        pl.col("mkt_ret").rolling_mean(5).alias("mkt_ret_5d"),
        pl.col("mkt_ret").rolling_mean(20).alias("mkt_ret_20d"),
        pl.col("mkt_vol").rolling_mean(5).alias("mkt_vol_5d"),
        pl.col("mkt_vol").rolling_mean(20).alias("mkt_vol_20d"),
        (pl.col("advancing") / pl.col("total_stocks") * 100).alias("advance_pct"),
        (pl.col("advancing") / pl.col("total_stocks") * 100).rolling_mean(5).alias("advance_pct_5d"),
    ])
)

print(f"  市场轨迹: {len(mkt_daily)} days")

# ============================================================
# 4. 每个物种独立选股 + 计算T+5收益
# ============================================================
print("\n" + "=" * 80)
print("每个物种独立选股评估")
print("=" * 80)

# 合并CS和事件
cs_events = cs_with_price.join(event_wide, on=["date", "symbol"], how="left")
for c in ev_cols:
    if c not in cs_events.columns:
        cs_events = cs_events.with_columns(pl.lit(0.0).cast(pl.Float32).alias(c))

# 采样日期（每3天）
sample_days = trading_days[::3]
# 只取4月后的
sample_days = [d for d in sample_days if d >= date(2026, 4, 1)]
print(f"采样日: {len(sample_days)}")

species_results = []

for sp in species_list:
    print(f"\n--- {sp['species_id']} {sp['species_name']} ({sp['strategy_type']}, regime={sp['regime']}) ---")
    
    # 构建blended IC
    blended_ic = {}
    for ev in sp["all_events"]:
        cond = sp["event_ic_map"].get(ev, 0)
        overall = sp["event_overall_ic_map"].get(ev, 0)
        blended_ic[ev] = 0.5 * cond + 0.5 * overall
    
    # 处理combo事件
    for combo_name, members in sp["combo_members"].items():
        if combo_name in blended_ic:
            continue  # 已经有IC了
        # combo的IC取成员IC的平均
        member_ics = [abs(blended_ic.get(m, 0)) for m in members]
        blended_ic[combo_name] = np.mean(member_ics) if member_ics else 0
    
    # 可用的事件（在数据中存在的）
    avail_events = {ev: ic for ev, ic in blended_ic.items() if ev in cs_events.columns and ic != 0}
    
    if not avail_events:
        print(f"  无可用事件，跳过")
        continue
    
    print(f"  可用事件: {len(avail_events)}/{len(blended_ic)}")
    
    # 逐日选股
    for day in sample_days:
        day_data = cs_events.filter(pl.col("date") == day)
        if len(day_data) < 100:
            continue
        
        # 计算alpha_score
        score_exprs = [
            (pl.col(ev).fill_null(0.0) * ic_val).alias(f"_s_{ev}")
            for ev, ic_val in avail_events.items()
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
                "species_id": sp["species_id"],
                "species_name": sp["species_name"],
                "strategy_type": sp["strategy_type"],
                "regime": sp["regime"],
                "mean_ic": sp["mean_ic"],
                "mean_ret": float(np.mean(returns)),
                "median_ret": float(np.median(returns)),
                "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                "n": len(returns),
            })

if not species_results:
    print("无结果！")
    sys.exit(1)

sp_df = pl.DataFrame(species_results)
print(f"\n总记录: {len(sp_df)}")

# ============================================================
# 5. 物种表现汇总
# ============================================================
print("\n" + "=" * 80)
print("物种表现汇总（2026年4-6月）")
print("=" * 80)

print(f"\n{'物种':12s} {'类型':10s} {'Regime':10s} {'理论IC':>8s} {'实际收益':>10s} {'实际胜率':>10s} {'样本数':>8s}")
print("-" * 70)

for sp in species_list:
    s_df = sp_df.filter(pl.col("species_id") == sp["species_id"])
    if s_df.is_empty():
        continue
    print(f"  {sp['species_id']:12s} {sp['strategy_type']:10s} {sp['regime']:10s} {sp['mean_ic']:8.4f} {s_df['mean_ret'].mean():+9.2f}% {s_df['win_rate'].mean():9.1f}% {len(s_df):8d}")

# ============================================================
# 6. 物种-市场相关性
# ============================================================
print("\n" + "=" * 80)
print("物种收益 vs 市场轨迹相关性")
print("=" * 80)

# 合并市场数据
sp_with_mkt = sp_df.with_columns(
    pl.col("date").cast(pl.Date).alias("date_dt")
).join(
    mkt_daily.select([
        pl.col("date"),
        pl.col("mkt_ret_5d"),
        pl.col("mkt_vol_5d"),
        pl.col("advance_pct_5d"),
    ]),
    left_on="date_dt",
    right_on="date",
    how="left"
)

print(f"\n{'物种':12s} {'vs市场收益':>12s} {'vs市场波动':>12s} {'vs上涨比例':>12s}")
print("-" * 55)

for sp in species_list:
    s_df = sp_with_mkt.filter(pl.col("species_id") == sp["species_id"])
    if s_df.is_empty():
        continue
    
    rets = s_df["mean_ret"].to_list()
    
    corr_ret = np.corrcoef(rets, s_df["mkt_ret_5d"].fill_null(0).to_list())[0, 1] if len(rets) > 3 else 0
    corr_vol = np.corrcoef(rets, s_df["mkt_vol_5d"].fill_null(0).to_list())[0, 1] if len(rets) > 3 else 0
    corr_adv = np.corrcoef(rets, s_df["advance_pct_5d"].fill_null(0).to_list())[0, 1] if len(rets) > 3 else 0
    
    print(f"  {sp['species_id']:12s} {corr_ret:+11.3f} {corr_vol:+11.3f} {corr_adv:+11.3f}")

# ============================================================
# 7. 按市场环境分层
# ============================================================
print("\n" + "=" * 80)
print("按市场环境分层")
print("=" * 80)

# 定义市场环境
mkt_with_env = mkt_daily.with_columns(
    pl.when(pl.col("advance_pct_5d") > 60).then(pl.lit("strong"))
     .when(pl.col("advance_pct_5d") < 40).then(pl.lit("weak"))
     .otherwise(pl.lit("neutral")).alias("market_env")
)

sp_with_env = sp_df.with_columns(
    pl.col("date").cast(pl.Date).alias("date_dt")
).join(
    mkt_with_env.select(["date", "market_env"]),
    left_on="date_dt",
    right_on="date",
    how="left"
)

for env in ["strong", "neutral", "weak"]:
    print(f"\n--- 市场环境: {env} ---")
    env_df = sp_with_env.filter(pl.col("market_env") == env)
    if env_df.is_empty():
        continue
    
    for sp in species_list:
        s_df = env_df.filter(pl.col("species_id") == sp["species_id"])
        if s_df.is_empty():
            continue
        print(f"  {sp['species_id']:12s}: 均收益={s_df['mean_ret'].mean():+.2f}%, 胜率={s_df['win_rate'].mean():.1f}%")

# ============================================================
# 8. 近期表现排名（最近20个交易日）
# ============================================================
print("\n" + "=" * 80)
print("近期表现排名（最近20个交易日）")
print("=" * 80)

recent_cutoff = str(trading_days[-20])
recent_df = sp_df.filter(pl.col("date") >= recent_cutoff)

print(f"\n{'物种':12s} {'类型':10s} {'近期收益':>10s} {'近期胜率':>10s} {'理论IC':>8s} {'IC排名':>8s} {'实际排名':>8s}")
print("-" * 70)

# 按理论IC排名
ic_ranks = {sp["species_id"]: rank + 1 for rank, sp in enumerate(
    sorted(species_list, key=lambda x: x["mean_ic"], reverse=True)
)}

# 按实际收益排名
actual_ranks = {}
for rank, sp in enumerate(
    sorted(species_list, key=lambda x: recent_df.filter(pl.col("species_id") == x["species_id"])["mean_ret"].mean() 
           if not recent_df.filter(pl.col("species_id") == x["species_id"]).is_empty() else -999, 
           reverse=True)
):
    actual_ranks[sp["species_id"]] = rank + 1

for sp in sorted(species_list, key=lambda x: actual_ranks.get(x["species_id"], 99)):
    s_df = recent_df.filter(pl.col("species_id") == sp["species_id"])
    if s_df.is_empty():
        continue
    
    ic_rank = ic_ranks.get(sp["species_id"], 99)
    actual_rank = actual_ranks.get(sp["species_id"], 99)
    rank_change = ic_rank - actual_rank  # 正=实际比理论好
    
    marker = " ↑" if rank_change > 0 else " ↓" if rank_change < 0 else ""
    
    print(f"  {sp['species_id']:12s} {sp['strategy_type']:10s} {s_df['mean_ret'].mean():+9.2f}% {s_df['win_rate'].mean():9.1f}% {sp['mean_ic']:8.4f} {ic_rank:8d} {actual_rank:8d}{marker}")

# ============================================================
# 9. 动态物种推荐
# ============================================================
print("\n" + "=" * 80)
print("动态物种推荐")
print("=" * 80)

# 当前市场环境
latest_mkt = mkt_with_env.filter(pl.col("date") == trading_days[-1])
if not latest_mkt.is_empty():
    current_env = latest_mkt["market_env"][0]
    current_ret = latest_mkt["mkt_ret_5d"][0]
    current_vol = latest_mkt["mkt_vol_5d"][0]
    current_adv = latest_mkt["advance_pct_5d"][0]
    
    print(f"\n当前市场状态:")
    print(f"  环境: {current_env}")
    print(f"  5日均值收益: {current_ret:.4f}")
    print(f"  5日均值波动: {current_vol:.4f}")
    print(f"  5日上涨比例: {current_adv:.1f}%")
    
    # 推荐在该环境下表现最好的物种
    env_df = sp_with_env.filter(pl.col("market_env") == current_env)
    if not env_df.is_empty():
        best_sp = env_df.group_by("species_id").agg([
            pl.col("mean_ret").mean().alias("avg_ret"),
            pl.col("win_rate").mean().alias("avg_wr"),
        ]).sort("avg_ret", descending=True)
        
        print(f"\n推荐物种（{current_env}市场）:")
        for row in best_sp.iter_rows(named=True):
            sp_info = next((s for s in species_list if s["species_id"] == row["species_id"]), None)
            if sp_info:
                print(f"  {row['species_id']:12s} {sp_info['species_name']:10s}: 均收益={row['avg_ret']:+.2f}%, 胜率={row['avg_wr']:.1f}%")

# ============================================================
# 10. 关键发现
# ============================================================
print("\n" + "=" * 80)
print("关键发现")
print("=" * 80)

print("""
1. 理论IC vs 实际收益的差距
   - SP_UNIVERSAL: 理论IC最高(0.071)，但实际收益可能最差
   - SP_BULL: 理论IC最低(0.041)，但可能在某些市场环境下表现最好
   
2. 物种-市场匹配
   - 每个物种在不同市场环境下表现差异巨大
   - 固定regime匹配（当前方案）无法捕捉这种差异
   
3. 优化方向
   - 用近期实际表现（而非理论IC）来选择物种
   - 用更细粒度的市场状态（而非4种regime）来匹配物种
   - 物种权重应基于近期胜率/收益动态调整
""")

print("Done!")
