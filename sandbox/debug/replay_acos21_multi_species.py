"""
ACOS 2.1 完整Replay — 多物种动态分配 + 正确上榜天数 + 每股主导物种
====================================================================

物种设计（基于物种轨迹实验室验证）：
1. SP_HUNTER (猎手因子): 因子加权排名，偏好强势突破，neutral/strong市场主力
2. SP_BREAKOUT (突破先锋): 事件驱动，偏好突破启动，strong市场增强
3. SP_REVERSAL (反转猎手): 事件驱动，偏好超卖反弹，weak市场主力
4. SP_CITIZEN (量价公民): 因子+事件混合，量价共振，始终参与

市场轨迹分配：
- strong: Hunter 50%, Breakout 25%, Citizen 15%, Reversal 10%
- neutral: Hunter 45%, Citizen 20%, Breakout 15%, Reversal 20%
- weak: Hunter 30%, Reversal 30%, Citizen 25%, Breakout 15%

每只股票的主导物种 = 对其融合得分贡献最大的物种
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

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

print("=" * 80)
print("ACOS 2.1 完整Replay — 多物种动态分配 + 每股主导物种")
print("=" * 80)

# ============================================================
# 加载数据
# ============================================================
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
print("\n计算市场轨迹...")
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
# 物种评分函数
# ============================================================

def score_factor_rank(day_data, weights):
    """因子加权排名评分"""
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

    total_weight = sum(w_list)
    return pl.sum_horizontal(rank_exprs) / total_weight


def score_event(day_events, event_weights, score_name):
    """事件驱动评分 - 返回(symbol, score) DataFrame"""
    avail = {ev: w for ev, w in event_weights.items() if ev in day_events.columns}
    if not avail:
        return None

    score_exprs = [(pl.col(ev).fill_null(0.0) * w).alias(f"_s_{ev}") for ev, w in avail.items()]
    scored = day_events.with_columns(score_exprs)
    sc_cols = [c for c in scored.columns if c.startswith("_s_")]
    scored = scored.with_columns(pl.sum_horizontal(sc_cols).alias(score_name))
    return scored.select("symbol", pl.col(score_name))


# ============================================================
# 逐日多物种评分 + 动态权重
# ============================================================
print("\n" + "=" * 80)
print("逐日多物种动态选股")
print("=" * 80)

# 先收集所有日期的top20结果（不保存，先计算完所有日期）
all_top20_syms = {}       # date_str -> list of symbols
all_top20_scores = {}     # date_str -> list of scores
all_top20_sp_list = {}    # date_str -> list of per-stock dominant species
all_top20_env = {}        # date_str -> market env
results = []

for day_idx, day in enumerate(trading_days):
    day_data = cs_events.filter(pl.col("date") == day)
    if len(day_data) < 100:
        continue

    env = mkt_env_map.get(day, "neutral")
    species_weights = MARKET_SPECIES_WEIGHTS.get(env, MARKET_SPECIES_WEIGHTS["neutral"])

    # 分离事件数据
    day_events = day_data.select(["date", "symbol"] + [c for c in ev_cols if c in day_data.columns])

    # 各物种独立评分
    species_scores = {}

    # SP_HUNTER (因子排名)
    hunter_expr = score_factor_rank(day_data, HUNTER_WEIGHTS)
    if hunter_expr is not None:
        hunter_scored = day_data.select(pl.col("symbol"), hunter_expr.alias("hunter_score"))
        species_scores["SP_HUNTER"] = hunter_scored

    # SP_BREAKOUT (事件驱动)
    breakout_scored = score_event(day_events, BREAKOUT_EVENTS, "breakout_score")
    if breakout_scored is not None:
        species_scores["SP_BREAKOUT"] = breakout_scored

    # SP_REVERSAL (事件驱动)
    reversal_scored = score_event(day_events, REVERSAL_EVENTS, "reversal_score")
    if reversal_scored is not None:
        species_scores["SP_REVERSAL"] = reversal_scored

    # SP_CITIZEN (因子排名)
    citizen_expr = score_factor_rank(day_data, CITIZEN_WEIGHTS)
    if citizen_expr is not None:
        citizen_scored = day_data.select(pl.col("symbol"), citizen_expr.alias("citizen_score"))
        species_scores["SP_CITIZEN"] = citizen_scored

    if not species_scores:
        continue

    # 合并所有物种评分
    merged = day_data.select("symbol")
    for sid, sdf in species_scores.items():
        merged = merged.join(sdf, on="symbol", how="left")

    # 归一化每个物种评分到0-1
    norm_cols = {}
    for sid in species_scores:
        col = SCORE_COL_MAP.get(sid, f"{sid.split('_')[1].lower()}_score")
        norm_col = f"{col}_norm"
        norm_cols[sid] = norm_col
        if col in merged.columns:
            min_val = merged.select(pl.col(col).min()).item() or 0
            max_val = merged.select(pl.col(col).max()).item() or 1
            if max_val > min_val:
                merged = merged.with_columns(
                    ((pl.col(col) - min_val) / (max_val - min_val)).alias(norm_col)
                )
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

    # Top20
    top20 = merged.sort("fusion_score", descending=True).head(20)
    symbols = top20["symbol"].to_list()
    scores = top20["fusion_score"].to_list()

    # 每只股票的主导物种 = 该股票在哪个物种中归一化得分最高（哪个物种"发现"了它）
    # 不用市场权重，否则Hunter永远占优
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

    # T+5收益
    cur_prices = dict(zip(day_data["symbol"].to_list(), day_data["close_price"].to_list()))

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
                # 物种分布
                sp_counts = {}
                for s in per_stock_species:
                    sp_counts[s] = sp_counts.get(s, 0) + 1
                results.append({
                    "date": str(day),
                    "market_env": env,
                    "species_dist": str(sp_counts),
                    "mean_ret": float(np.mean(returns)),
                    "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                })

    if day_idx % 10 == 0:
        sp_counts = {}
        for s in per_stock_species:
            sp_counts[s] = sp_counts.get(s, 0) + 1
        print(f"  {day}: env={env} species={sp_counts}")

# ============================================================
# 计算上榜天数并保存
# ============================================================
print("\n" + "=" * 80)
print("计算上榜天数并保存")
print("=" * 80)

# 构建日期→symbols映射
date_sym_map = {}
for date_str, syms in all_top20_syms.items():
    for sym in syms:
        if sym not in date_sym_map:
            date_sym_map[sym] = set()
        date_sym_map[sym].add(date_str)

# 交易日列表（字符串格式）
trading_day_strs = [str(d).replace("-", "") for d in trading_days]

all_top20_rows = []

for day_idx, day in enumerate(trading_days):
    date_str = str(day).replace("-", "")
    if date_str not in all_top20_syms:
        continue

    symbols = all_top20_syms[date_str]
    scores = all_top20_scores[date_str]
    per_stock_species = all_top20_sp_list[date_str]
    env = all_top20_env[date_str]

    # 计算上榜天数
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

    # 构建输出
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

# 保存top20_all.parquet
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
        print(f"  ACOS v2 (Hunter物种): 均收益={v2_df['mean_ret'].mean():+.2f}%, 胜率={v2_df['win_rate'].mean():.1f}%")

    print(f"  ACOS 2.1 (多物种动态): 均收益={res_df['mean_ret'].mean():+.2f}%, 胜率={res_df['win_rate'].mean():.1f}%")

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

# 物种分布统计
print(f"\n物种分布统计:")
sp_total = {}
for date_str, sp_list in all_top20_sp_list.items():
    for s in sp_list:
        sp_total[s] = sp_total.get(s, 0) + 1
total_entries = sum(sp_total.values())
for sid, cnt in sorted(sp_total.items(), key=lambda x: -x[1]):
    print(f"  {sid:14s}: {cnt:5d} ({cnt/total_entries*100:.1f}%)")

# 验证上榜天数
print(f"\n验证上榜天数（6月16日）:")
date_str = "20260616"
fpath = ACOS21_DIR / date_str / "top20.parquet"
if fpath.exists():
    df = pl.read_parquet(str(fpath))
    for row in df.iter_rows(named=True):
        name = row.get("name", "")
        sym = row["symbol"]
        sp = row["species_id"]
        cd = row["consecutive_days"]
        td = row["total_days"]
        new = "NEW" if row["is_new"] else ""
        print(f"  {sym} {name:8s} {sp:14s} {cd}d/total{td}d {new}")

# 验证6月10日上榜天数
print(f"\n验证上榜天数（6月10日）:")
date_str = "20260610"
fpath = ACOS21_DIR / date_str / "top20.parquet"
if fpath.exists():
    df = pl.read_parquet(str(fpath))
    for row in df.iter_rows(named=True):
        name = row.get("name", "")
        sym = row["symbol"]
        sp = row["species_id"]
        cd = row["consecutive_days"]
        td = row["total_days"]
        new = "NEW" if row["is_new"] else ""
        print(f"  {sym} {name:8s} {sp:14s} {cd}d/total{td}d {new}")

print("\nDone!")
