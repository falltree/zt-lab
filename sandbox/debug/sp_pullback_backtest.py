"""
SP_PULLBACK 新物种回测（轨迹事件版）
======================================

核心逻辑：用因子轨迹在回调过程中寻找精确低点

轨迹事件定义：
1. JQD零轴穿越：当日JQD>0 且 1日前JQD<0（加速度反转，最精确信号）
2. QD底背离：QD 3日趋势下降 + JQD 3日趋势上升（驱动力减速+加速度转正）
3. 价格底背离：近5日价格创新低 但 QD近5日未创新低（经典底背离）
4. RSI底背离：近5日价格创新低 但 RSI近5日未创新低
5. JQD连续上升3日：加速度连续3天上升（趋势确认）
6. QD触底回升：QD从<30回升到>30（极低值反弹）

前置条件：
- 当前收盘价 < 上榜日收盘价（已回调）
- 上榜后>=3个交易日（避免刚上榜就触发）

买入条件：任一L2事件触发 即买入
L2事件：JQD零轴穿越、QD底背离、价格底背离
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import gc
import polars as pl
import numpy as np
from pathlib import Path
from datetime import date
from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")

# ============================================================
# Step 1: 构建上榜股票池
# ============================================================
print("=" * 80)
print("Step 1: 构建上榜股票池")
print("=" * 80)

acos21_all = pl.read_parquet(str(PROJECT_ROOT / "storage/predictions/acos21/top20_all.parquet"))
print(f"  ACOS 2.1: {len(acos21_all)} records, {acos21_all['date'].n_unique()} dates")

civ_dir = PROJECT_ROOT / "storage/predictions/civilization"
v2_records = []
for d in sorted(civ_dir.iterdir()):
    if not d.is_dir() or not d.name.startswith("20") or len(d.name) != 8:
        continue
    top20_path = d / "top20.parquet"
    if not top20_path.exists():
        continue
    try:
        df = pl.read_parquet(str(top20_path), columns=["symbol"])
        date_str = f"{d.name[:4]}-{d.name[4:6]}-{d.name[6:8]}"
        for sym in df["symbol"].to_list():
            v2_records.append({"symbol": sym, "date": date_str, "source": "v2"})
    except:
        pass

v2_df = pl.DataFrame(v2_records) if v2_records else pl.DataFrame(schema={"symbol": pl.Utf8, "date": pl.Utf8, "source": pl.Utf8})
if len(v2_df) > 0 and v2_df["date"].dtype == pl.Utf8:
    v2_df = v2_df.with_columns(pl.col("date").str.to_date().alias("date"))
print(f"  ACOS v2: {len(v2_df)} records")

acos21_listed = acos21_all.select(["symbol", "date"]).with_columns([
    pl.lit("v21").alias("source"),
    pl.col("date").str.to_date().alias("date"),
])
all_listed = pl.concat([acos21_listed, v2_df.select(["symbol", "date", "source"])], how="diagonal_relaxed")
all_listed = all_listed.unique(subset=["symbol", "date"])
print(f"  合并后: {len(all_listed)} 条上榜记录, {all_listed['symbol'].n_unique()} 只股票")

listed_symbols = set(all_listed["symbol"].to_list())

# ============================================================
# Step 2: 加载价格+CS因子数据
# ============================================================
print(f"\n{'='*80}")
print("Step 2: 加载价格+CS因子数据")
print(f"{'='*80}")

raw_base = PathGuard.get_raw_path("daily")
raw_dfs = []
for year_dir in sorted(raw_base.glob("year=*")):
    for month_dir in sorted(year_dir.glob("month=*")):
        for f in month_dir.glob("*.parquet"):
            try:
                raw_dfs.append(pl.read_parquet(str(f)).select(["symbol", "date", "close"]))
            except:
                pass
raw_all = pl.concat(raw_dfs).unique(subset=["symbol", "date"])
del raw_dfs; gc.collect()
raw_all = raw_all.filter(pl.col("symbol").is_in(listed_symbols))
print(f"  价格数据: {len(raw_all)} records")

all_dates = sorted(raw_all["date"].unique().to_list())
date_idx_map = {d: i for i, d in enumerate(all_dates)}
print(f"  交易日: {all_dates[0]} ~ {all_dates[-1]}, 共{len(all_dates)}天")

# CS因子
FACTOR_COLS = ["qd", "jqd", "sd", "jsd", "rsi1", "cci", "bb", "dif", "macd", "k", "j", "vol", "mavol5"]
cs_base = Path(str(PathGuard.get_cs_path("daily")))
cs_dfs = []
for month_dir in sorted(cs_base.glob("year=*/month=*")):
    for f in sorted(month_dir.glob("*.parquet")):
        try:
            df = pl.read_parquet(str(f))
            avail_cols = [c for c in FACTOR_COLS if c in df.columns]
            if not avail_cols:
                continue
            df = df.filter(pl.col("symbol").is_in(listed_symbols))
            if len(df) > 0:
                cs_dfs.append(df.select(["symbol", "date"] + avail_cols))
        except:
            pass

cs_all = pl.concat(cs_dfs, how="diagonal_relaxed").unique(subset=["symbol", "date"])
del cs_dfs; gc.collect()
print(f"  CS数据: {len(cs_all)} records")

# ============================================================
# Step 3: 计算轨迹因子（向量化）
# ============================================================
print(f"\n{'='*80}")
print("Step 3: 计算轨迹因子")
print(f"{'='*80}")

cs_all = cs_all.sort(["symbol", "date"])

# 先join价格数据（用于底背离计算）
cs_all = cs_all.join(raw_all, on=["symbol", "date"], how="left")

# 1日/2日/3日/5日前的因子值和价格（用于趋势判断）
for col in ["qd", "jqd", "rsi1", "close"]:
    if col not in cs_all.columns:
        continue
    cs_all = cs_all.with_columns([
        pl.col(col).shift(1).over("symbol").alias(f"{col}_prev1"),
        pl.col(col).shift(2).over("symbol").alias(f"{col}_prev2"),
        pl.col(col).shift(3).over("symbol").alias(f"{col}_prev3"),
        pl.col(col).shift(5).over("symbol").alias(f"{col}_prev5"),
    ])

# 5日内最低价
cs_all = cs_all.with_columns([
    pl.min_horizontal(["close", "close_prev1", "close_prev2", "close_prev3", "close_prev5"]).alias("close_min5"),
])

# 轨迹事件计算
trajectory_exprs = []

# 事件1: JQD零轴穿越（当日JQD>0 且 1日前JQD<0）
if "jqd" in cs_all.columns and "jqd_prev1" in cs_all.columns:
    trajectory_exprs.append(
        ((pl.col("jqd") > 0) & (pl.col("jqd_prev1") < 0)).alias("evt_jqd_cross_zero")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_jqd_cross_zero"))

# 事件2: QD底背离（QD 3日趋势下降 + JQD 3日趋势上升）
# QD 3日趋势下降：qd < qd_prev3
# JQD 3日趋势上升：jqd > jqd_prev3
if all(c in cs_all.columns for c in ["qd", "qd_prev3", "jqd", "jqd_prev3"]):
    trajectory_exprs.append(
        ((pl.col("qd") < pl.col("qd_prev3")) & (pl.col("jqd") > pl.col("jqd_prev3"))).alias("evt_qd_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_qd_divergence"))

# 事件3: 价格底背离（近5日价格创新低 但 QD近5日未创新低）
# 当日close = 5日最低 → 价格创新低
# 但qd > 5日前qd → QD未创新低
if all(c in cs_all.columns for c in ["close", "close_min5", "qd", "qd_prev5"]):
    trajectory_exprs.append(
        ((pl.col("close") == pl.col("close_min5")) & (pl.col("close") < pl.col("close_prev5")) & (pl.col("qd") > pl.col("qd_prev5"))).alias("evt_price_qd_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_price_qd_divergence"))

# 事件4: RSI底背离（近5日价格创新低 但 RSI近5日未创新低）
if all(c in cs_all.columns for c in ["close", "close_min5", "rsi1", "rsi1_prev5"]):
    trajectory_exprs.append(
        ((pl.col("close") == pl.col("close_min5")) & (pl.col("close") < pl.col("close_prev5")) & (pl.col("rsi1") > pl.col("rsi1_prev5"))).alias("evt_price_rsi_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_price_rsi_divergence"))

# 事件5: JQD连续上升3日（jqd > jqd_prev1 > jqd_prev2 > jqd_prev3 且 jqd_prev3 < 0）
if all(c in cs_all.columns for c in ["jqd", "jqd_prev1", "jqd_prev2", "jqd_prev3"]):
    trajectory_exprs.append(
        ((pl.col("jqd") > pl.col("jqd_prev1")) & (pl.col("jqd_prev1") > pl.col("jqd_prev2")) & (pl.col("jqd_prev3") < 0)).alias("evt_jqd_3day_rise")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_jqd_3day_rise"))

# 事件6: QD触底回升（1日前QD<30 且 当日QD>30）
if "qd" in cs_all.columns and "qd_prev1" in cs_all.columns:
    trajectory_exprs.append(
        ((pl.col("qd_prev1") < 30) & (pl.col("qd") > 30) & (pl.col("qd") > pl.col("qd_prev1"))).alias("evt_qd_bounce")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_qd_bounce"))

# 事件7: SD底背离（SD 3日趋势下降 + JSD 3日趋势上升）
if all(c in cs_all.columns for c in ["sd", "jsd"]):
    cs_all = cs_all.with_columns([
        pl.col("sd").shift(3).over("symbol").alias("sd_prev3"),
        pl.col("jsd").shift(3).over("symbol").alias("jsd_prev3"),
    ])
if all(c in cs_all.columns for c in ["sd", "sd_prev3", "jsd", "jsd_prev3"]):
    trajectory_exprs.append(
        ((pl.col("sd") < pl.col("sd_prev3")) & (pl.col("jsd") > pl.col("jsd_prev3"))).alias("evt_sd_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_sd_divergence"))

cs_all = cs_all.with_columns(trajectory_exprs)
print(f"  轨迹事件计算完成")

# ============================================================
# Step 4: 向量化生成候选买入日 + 轨迹事件筛选
# ============================================================
print(f"\n{'='*80}")
print("Step 4: 向量化候选买入日 + 轨迹事件筛选")
print(f"{'='*80}")

dates_df = pl.DataFrame({"date": all_dates}).with_row_index("date_row_idx")

# 上榜记录join行号
listed_idx = all_listed.join(dates_df, on="date", how="inner").rename(
    {"date_row_idx": "list_row_idx", "date": "list_date"}
)

# 生成3-30天偏移
offsets = pl.DataFrame({"offset": list(range(3, 31))})
candidates = listed_idx.join(offsets, how="cross")
candidates = candidates.with_columns(
    (pl.col("list_row_idx") + pl.col("offset")).alias("buy_row_idx")
)
max_idx = len(all_dates) - 1
candidates = candidates.filter(pl.col("buy_row_idx") <= max_idx)

# join回交易日得到buy_date
candidates = candidates.join(
    dates_df.rename({"date": "buy_date", "date_row_idx": "buy_row_idx"}),
    on="buy_row_idx", how="inner"
)
print(f"  候选日期: {len(candidates)} 条")

# join价格
candidates = candidates.join(
    raw_all.rename({"date": "buy_date", "close": "buy_close"}),
    on=["symbol", "buy_date"], how="inner"
).join(
    raw_all.rename({"date": "list_date", "close": "list_close"}),
    on=["symbol", "list_date"], how="inner"
)
print(f"  join价格后: {len(candidates)} 条")

# join轨迹事件
evt_cols = ["evt_jqd_cross_zero", "evt_qd_divergence", "evt_price_qd_divergence",
            "evt_price_rsi_divergence", "evt_jqd_3day_rise", "evt_qd_bounce", "evt_sd_divergence",
            "qd", "jqd", "rsi1"]
evt_and_factor_cols = [c for c in evt_cols if c in cs_all.columns]
cs_select = cs_all.select(["symbol", "date"] + evt_and_factor_cols)

candidates = candidates.join(
    cs_select,
    left_on=["symbol", "buy_date"],
    right_on=["symbol", "date"],
    how="left"
)
del cs_all; gc.collect()
print(f"  join轨迹事件后: {len(candidates)} 条")

# 前置条件：
# 1. 当前收盘价 < 上榜日收盘价（已回调）
# 2. 回调幅度 >= 5%（深度回调）
# 3. 上榜后 >= 7个交易日（避免回调早期误触发）
candidates = candidates.filter(
    (pl.col("buy_close") < pl.col("list_close")) &
    (pl.col("offset") >= 7)
)
print(f"  深度回调候选(offset>=7): {len(candidates)} 条")

# 计算回调幅度
candidates = candidates.with_columns(
    ((pl.col("list_close") - pl.col("buy_close")) / pl.col("list_close") * 100).alias("pullback_pct")
)

# 回调深度分层：>=5%额外加分
candidates = candidates.with_columns(
    pl.when(pl.col("pullback_pct") >= 10).then(3)
    .when(pl.col("pullback_pct") >= 5).then(2)
    .otherwise(0).alias("s_deep_pullback")
)

# 轨迹事件评分
score_exprs = []

# L2 核心轨迹事件（各+3分）
if "evt_jqd_cross_zero" in candidates.columns:
    score_exprs.append(pl.when(pl.col("evt_jqd_cross_zero")).then(3).otherwise(0).alias("s_jqd_cross"))
else:
    score_exprs.append(pl.lit(0).alias("s_jqd_cross"))

if "evt_qd_divergence" in candidates.columns:
    score_exprs.append(pl.when(pl.col("evt_qd_divergence")).then(3).otherwise(0).alias("s_qd_div"))
else:
    score_exprs.append(pl.lit(0).alias("s_qd_div"))

if "evt_price_qd_divergence" in candidates.columns:
    score_exprs.append(pl.when(pl.col("evt_price_qd_divergence")).then(3).otherwise(0).alias("s_price_qd_div"))
else:
    score_exprs.append(pl.lit(0).alias("s_price_qd_div"))

# L3 确认事件（各+1分）
if "evt_jqd_3day_rise" in candidates.columns:
    score_exprs.append(pl.when(pl.col("evt_jqd_3day_rise")).then(1).otherwise(0).alias("s_jqd_3rise"))
else:
    score_exprs.append(pl.lit(0).alias("s_jqd_3rise"))

if "evt_qd_bounce" in candidates.columns:
    score_exprs.append(pl.when(pl.col("evt_qd_bounce")).then(1).otherwise(0).alias("s_qd_bounce"))
else:
    score_exprs.append(pl.lit(0).alias("s_qd_bounce"))

if "evt_sd_divergence" in candidates.columns:
    score_exprs.append(pl.when(pl.col("evt_sd_divergence")).then(1).otherwise(0).alias("s_sd_div"))
else:
    score_exprs.append(pl.lit(0).alias("s_sd_div"))

if "evt_price_rsi_divergence" in candidates.columns:
    score_exprs.append(pl.when(pl.col("evt_price_rsi_divergence")).then(1).otherwise(0).alias("s_rsi_div"))
else:
    score_exprs.append(pl.lit(0).alias("s_rsi_div"))

candidates = candidates.with_columns(score_exprs)

# 总分
score_cols = [c for c in candidates.columns if c.startswith("s_")]
candidates = candidates.with_columns(
    sum(pl.col(c) for c in score_cols).alias("score")
)

print(f"  评分完成")

# 买入条件：score >= 5（至少1个L2事件 + 回调深度>=5%，或2个L2事件）
buy_candidates = candidates.filter(pl.col("score") >= 5)
print(f"  score>=5候选: {len(buy_candidates)} 条")

# 统计各轨迹事件触发次数
l2_events = ["evt_jqd_cross_zero", "evt_qd_divergence", "evt_price_qd_divergence"]
l3_events = ["evt_price_rsi_divergence", "evt_jqd_3day_rise", "evt_qd_bounce", "evt_sd_divergence"]
all_events = l2_events + l3_events

for evt in all_events:
    if evt in buy_candidates.columns:
        cnt = buy_candidates.filter(pl.col(evt)).height
        print(f"    {evt}: {cnt}")

# 每条上榜记录只保留首次买入
first_buys = (
    buy_candidates.sort(["symbol", "list_date", "offset"])
    .group_by(["symbol", "list_date"])
    .agg([
        pl.first("buy_date").alias("buy_date"),
        pl.first("buy_close").alias("buy_close"),
        pl.first("list_close").alias("list_close"),
        pl.first("offset").alias("buy_offset"),
        pl.first("buy_row_idx").alias("buy_row_idx"),
        pl.first("score").alias("score"),
        pl.first("pullback_pct").alias("pullback_pct"),
    ] + [
        pl.first(evt).alias(evt) for evt in all_events if evt in buy_candidates.columns
    ] + ([
        pl.first("qd").alias("qd_at_buy"),
        pl.first("jqd").alias("jqd_at_buy"),
        pl.first("rsi1").alias("rsi1_at_buy"),
    ] if all(c in buy_candidates.columns for c in ["qd", "jqd", "rsi1"]) else [])
    )
)
del buy_candidates, candidates; gc.collect()
print(f"  首次买入记录: {len(first_buys)} 条")

# ============================================================
# Step 5: 计算T+N收益
# ============================================================
print(f"\n{'='*80}")
print("Step 5: 计算T+N收益")
print(f"{'='*80}")

for t in [3, 5, 10, 15]:
    t_df = dates_df.with_columns([
        (pl.col("date_row_idx") - t).alias("src_row_idx"),
        pl.col("date").alias(f"t{t}_date"),
    ]).select(["src_row_idx", f"t{t}_date"])

    first_buys = first_buys.join(t_df, left_on="buy_row_idx", right_on="src_row_idx", how="left")

    first_buys = first_buys.join(
        raw_all.rename({"date": f"t{t}_date", "close": f"t{t}_close"}),
        on=["symbol", f"t{t}_date"], how="left"
    )

    first_buys = first_buys.with_columns(
        ((pl.col(f"t{t}_close") - pl.col("buy_close")) / pl.col("buy_close") * 100).alias(f"t{t}_ret")
    )

del dates_df; gc.collect()
print(f"  收益计算完成: {len(first_buys)} 条")

buy_df = first_buys

# 回调幅度
buy_df = buy_df.with_columns(
    ((pl.col("list_close") - pl.col("buy_close")) / pl.col("list_close") * 100).alias("pullback_pct")
)

# ============================================================
# Step 6: 整体统计
# ============================================================
print(f"\n{'='*80}")
print("Step 6: 整体统计")
print(f"{'='*80}")

for t in [3, 5, 10, 15]:
    col = f"t{t}_ret"
    vals = buy_df[col].drop_nulls()
    if len(vals) > 0:
        ret = vals.mean()
        wr = (vals > 0).mean() * 100
        med = vals.median()
        print(f"  T+{t}: 均收益={ret:+.2f}%, 中位数={med:+.2f}%, 胜率={wr:.1f}%, n={len(vals)}")

# 按score分层
print(f"\n  --- 按score分层 ---")
for score_val in sorted(buy_df["score"].unique().to_list()):
    sub = buy_df.filter(pl.col("score") == score_val)
    if len(sub) < 5:
        continue
    info = f"  score={score_val}: n={len(sub)}"
    for t in [3, 5, 10, 15]:
        col = f"t{t}_ret"
        vals = sub[col].drop_nulls()
        if len(vals) > 0:
            info += f"  T+{t}={vals.mean():+.2f}%/{(vals>0).mean()*100:.0f}%"
    print(info)

# ============================================================
# Step 7: 按轨迹事件分层
# ============================================================
print(f"\n{'='*80}")
print("Step 7: 按轨迹事件分层统计")
print(f"{'='*80}")

all_events = l2_events + l3_events
for evt in all_events:
    if evt not in buy_df.columns:
        continue
    sub = buy_df.filter(pl.col(evt))
    if len(sub) < 5:
        continue
    info = f"  {evt:30s}: n={len(sub)}"
    for t in [3, 5, 10, 15]:
        col = f"t{t}_ret"
        vals = sub[col].drop_nulls()
        if len(vals) > 0:
            info += f"  T+{t}={vals.mean():+.2f}%/{(vals>0).mean()*100:.0f}%"
    print(info)

# ============================================================
# Step 8: 按年份统计
# ============================================================
print(f"\n{'='*80}")
print("Step 8: 按年份统计")
print(f"{'='*80}")

buy_df = buy_df.with_columns(pl.col("buy_date").dt.year().alias("year"))
for year in sorted(buy_df["year"].unique().to_list()):
    sub = buy_df.filter(pl.col("year") == year)
    if len(sub) < 5:
        continue
    info = f"  {year}: n={len(sub)}"
    for t in [3, 5, 10, 15]:
        col = f"t{t}_ret"
        vals = sub[col].drop_nulls()
        if len(vals) > 0:
            info += f"  T+{t}={vals.mean():+.2f}%/{(vals>0).mean()*100:.0f}%"
    print(info)

# ============================================================
# Step 9: 按买入时机分层
# ============================================================
print(f"\n{'='*80}")
print("Step 9: 按买入时机分层统计")
print(f"{'='*80}")

offset_bins = [(3, 5), (5, 10), (10, 15), (15, 20), (20, 31)]
for lo, hi in offset_bins:
    sub = buy_df.filter((pl.col("buy_offset") >= lo) & (pl.col("buy_offset") < hi))
    if len(sub) < 5:
        continue
    info = f"  上榜后{lo}-{hi}天: n={len(sub)}"
    for t in [3, 5, 10, 15]:
        col = f"t{t}_ret"
        vals = sub[col].drop_nulls()
        if len(vals) > 0:
            info += f"  T+{t}={vals.mean():+.2f}%/{(vals>0).mean()*100:.0f}%"
    print(info)

# ============================================================
# Step 10: 按回调幅度分层
# ============================================================
print(f"\n{'='*80}")
print("Step 10: 按回调幅度分层统计")
print(f"{'='*80}")

pb_bins = [(0, 3), (3, 5), (5, 10), (10, 15), (15, 30)]
for lo, hi in pb_bins:
    sub = buy_df.filter((pl.col("pullback_pct") >= lo) & (pl.col("pullback_pct") < hi))
    if len(sub) < 5:
        continue
    info = f"  回调{lo}-{hi}%: n={len(sub)}"
    for t in [3, 5, 10, 15]:
        col = f"t{t}_ret"
        vals = sub[col].drop_nulls()
        if len(vals) > 0:
            info += f"  T+{t}={vals.mean():+.2f}%/{(vals>0).mean()*100:.0f}%"
    print(info)

# ============================================================
# Step 11: 轨迹事件组合排名
# ============================================================
print(f"\n{'='*80}")
print("Step 11: 轨迹事件组合排名（按T+5收益）")
print(f"{'='*80}")

from itertools import combinations

combo_results = []
avail_evts = [e for e in all_events if e in buy_df.columns]
for r in range(1, len(avail_evts) + 1):
    for combo in combinations(avail_evts, r):
        mask = pl.lit(True)
        for evt in combo:
            mask = mask & pl.col(evt)
        sub = buy_df.filter(mask)
        if len(sub) < 10:
            continue
        t5 = sub["t5_ret"].drop_nulls()
        if len(t5) < 10:
            continue
        ret = t5.mean()
        wr = (t5 > 0).mean() * 100
        name = "+".join(combo)
        combo_results.append((name, ret, wr, len(sub)))

combo_results.sort(key=lambda x: -x[1])

print(f"\n  {'事件组合':70s} {'T+5':>8s} {'胜率':>6s} {'n':>6s}")
print(f"  " + "-" * 95)
for name, ret, wr, n in combo_results[:25]:
    print(f"  {name:70s} {ret:+7.2f}% {wr:5.1f}% {n:6d}")

# ============================================================
# Step 12: 验证688359案例
# ============================================================
print(f"\n{'='*80}")
print("Step 12: 验证688359三孚新科")
print(f"{'='*80}")

check = buy_df.filter(
    (pl.col("symbol") == "688359") &
    (pl.col("list_date") >= pl.date(2026, 5, 18)) &
    (pl.col("list_date") <= pl.date(2026, 5, 19))
)
if len(check) > 0:
    for row in check.iter_rows(named=True):
        print(f"  symbol={row['symbol']}, list_date={row['list_date']}")
        print(f"  buy_date={row['buy_date']}, buy_close={row['buy_close']}")
        print(f"  buy_offset={row['buy_offset']}, pullback_pct={row.get('pullback_pct', 'N/A')}")
        for t in [3, 5, 10, 15]:
            v = row.get(f"t{t}_ret")
            if v is not None:
                print(f"  T+{t}={v:+.2f}%")
        for evt in all_events:
            if evt in row and row.get(evt):
                print(f"  事件: {evt}")
        if "qd_at_buy" in row:
            print(f"  QD={row['qd_at_buy']:.1f}, JQD={row['jqd_at_buy']:.1f}, RSI1={row['rsi1_at_buy']:.1f}")
else:
    print("  未找到688359在20260518-19的买入记录")

# 保存
output_path = PROJECT_ROOT / "sandbox/debug/sp_pullback_backtest.parquet"
PathGuard.ensure_dir(output_path.parent)
PathGuard.write_parquet(buy_df, output_path)
print(f"\n完整结果已保存: {output_path}")
print("Done!")
