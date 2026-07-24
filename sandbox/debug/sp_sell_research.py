"""
SP_SELL 卖出信号研究脚本
========================

目标：通过因子轨迹、临界事件、combo事件发现top20上榜股票的卖出时机

卖出事件体系：
  L1 因子轨迹卖出事件（基于因子方向变化）：
    - sell_qd_peak: QD>70 + QD下降 + JQD下降 = 驱动力见顶回落
    - sell_sd_break: SD从>65降到<50 = 速度支撑破位
    - sell_rsi_overbought: RSI1>80 + RSI下降 = 超买回落
    - sell_rsi_high_decel: RSI1>70 + RSI仍在上升但加速度为负 = RSI高位减速
    - sell_kdj_death: K下穿D + J<80 = KDJ死叉
    - sell_macd_death: DIF下穿DEA = MACD死叉
    - sell_boll_retreat: BB从>0.8降到<0.5 = 从布林上轨回落
    - sell_vol_shrink: VOL<MAVOL5 且 MAVOL5<MAVOL35 = 量能萎缩
    - sell_adtm_exhaust: ADTM从>0.5降到<0 = 动量耗尽
    - sell_qd_jqd_diverge: QD上升+JQD下降 = 驱动力上升但加速度下降（顶背离前兆）

  L2 临界卖出事件（复用CriticalEventEngine的bear事件逻辑）：
    - decel_bear_*: 因子在高位减速
    - div_build_bear_*: 顶背离构建
    - sync_bear: 多因子同步看跌

  L3 Combo卖出事件（L1+L2组合，IC筛选）

验证方式：在top20上榜股票上，检测卖出事件出现后T+3/T+5/T+10的收益是否为负

输出：sandbox/debug/sp_sell_research.parquet
  列: symbol, list_date, sell_date, sell_close, source, days_after_list,
      t3_ret, t5_ret, t10_ret, signal_name, signal_score
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import gc
import polars as pl
from pathlib import Path
from datetime import date
from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")

# ============================================================
# Step 1: 构建上榜股票池（复用pullback逻辑）
# ============================================================
print("Step 1: 构建上榜股票池")

acos21_all = pl.read_parquet(str(PROJECT_ROOT / "storage/predictions/acos21/top20_all.parquet"))
# 排除反转猎手
if "species_id" in acos21_all.columns:
    acos21_all = acos21_all.filter(pl.col("species_id") != "SP_REVERSAL")
acos21_listed = acos21_all.select(["symbol", "date"]).with_columns([
    pl.lit("v21").alias("source"), pl.col("date").str.to_date().alias("date"),
])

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
        date_val = f"{d.name[:4]}-{d.name[4:6]}-{d.name[6:8]}"
        for sym in df["symbol"].to_list():
            v2_records.append({"symbol": sym, "date": date_val, "source": "v2"})
    except:
        pass

v2_df = pl.DataFrame(v2_records) if v2_records else pl.DataFrame(schema={"symbol": pl.Utf8, "date": pl.Utf8, "source": pl.Utf8})
if len(v2_df) > 0 and v2_df["date"].dtype == pl.Utf8:
    v2_df = v2_df.with_columns(pl.col("date").str.to_date().alias("date"))

all_listed = pl.concat([acos21_listed, v2_df.select(["symbol", "date", "source"])], how="diagonal_relaxed")
source_agg = all_listed.group_by(["symbol", "date"]).agg(pl.col("source").unique().sort().alias("sources"))
all_listed = source_agg.with_columns(pl.col("sources").list.join("+").alias("source")).drop("sources")
all_listed = all_listed.unique(subset=["symbol", "date"])
listed_symbols = set(all_listed["symbol"].to_list())
print(f"  上榜记录: {len(all_listed)} 条")

# ============================================================
# Step 2: 加载价格+因子数据
# ============================================================
print("Step 2: 加载价格+因子数据")

raw_base = PathGuard.get_raw_path("daily")
raw_dfs = []
for year_dir in sorted(raw_base.glob("year=*")):
    for month_dir in sorted(year_dir.glob("month=*")):
        for f in month_dir.glob("*.parquet"):
            try:
                raw_dfs.append(pl.read_parquet(str(f)).select(["symbol", "date", "close", "high", "low", "open"]))
            except:
                pass
raw_all = pl.concat(raw_dfs).unique(subset=["symbol", "date"])
del raw_dfs; gc.collect()
raw_all = raw_all.filter(pl.col("symbol").is_in(listed_symbols))
raw_all = raw_all.sort(["symbol", "date"])

all_dates = sorted(raw_all["date"].unique().to_list())
dates_df = pl.DataFrame({"date": all_dates}).with_row_index("date_row_idx")

FACTOR_COLS = ["qd", "jqd", "sd", "jsd", "zd", "jzd", "rsi1", "rsi2", "rsi3", "cci",
               "bb", "ub", "lb", "band_width", "dif", "dea", "macd",
               "k", "d", "j", "pdi", "mdi", "adx", "vol", "mavol5", "mavol35",
               "adtm", "zl1", "zl2", "zl3", "zl6", "zl12", "mb"]

cs_base = Path(str(PathGuard.get_cs_path("daily")))
cs_dfs = []
for month_dir in sorted(cs_base.glob("year=*/month=*")):
    for f in sorted(month_dir.glob("*.parquet")):
        try:
            df = pl.read_parquet(str(f))
            avail = [c for c in FACTOR_COLS if c in df.columns]
            if not avail:
                continue
            df = df.filter(pl.col("symbol").is_in(listed_symbols))
            if len(df) > 0:
                cs_dfs.append(df.select(["symbol", "date"] + avail))
        except:
            pass

cs_all = pl.concat(cs_dfs, how="diagonal_relaxed").unique(subset=["symbol", "date"])
del cs_dfs; gc.collect()
cs_all = cs_all.sort(["symbol", "date"])
cs_all = cs_all.join(
    raw_all.select(["symbol", "date", "close", "high", "low", "open"]),
    on=["symbol", "date"], how="left"
)

print(f"  CS数据: {len(cs_all)} 行")

# ============================================================
# Step 3: 计算因子轨迹和卖出事件
# ============================================================
print("Step 3: 计算因子轨迹和卖出事件")

# 历史值
shift_cols = ["qd", "jqd", "sd", "jsd", "rsi1", "rsi2", "rsi3", "k", "d", "j",
              "cci", "bb", "dif", "dea", "macd", "adx", "vol", "mavol5", "mavol35",
              "adtm", "close", "band_width", "ub"]
for col in shift_cols:
    if col not in cs_all.columns:
        continue
    for shift in [1, 2, 3, 5]:
        cs_all = cs_all.with_columns(
            pl.col(col).shift(shift).over("symbol").alias(f"{col}_prev{shift}")
        )

# 5日内最高价
cs_all = cs_all.with_columns([
    pl.max_horizontal(["close", "close_prev1", "close_prev2", "close_prev3", "close_prev5"]).alias("close_max5"),
])

# T+N收益（卖出后验证用）
for shift in [1, 2, 3, 5, 10]:
    cs_all = cs_all.with_columns(
        pl.col("close").shift(-shift).over("symbol").alias(f"close_p{shift}")
    )
for t in [1, 2, 3, 5, 10]:
    if f"close_p{t}" in cs_all.columns:
        cs_all = cs_all.with_columns(
            ((pl.col(f"close_p{t}") - pl.col("close")) / pl.col("close") * 100).alias(f"t{t}_ret")
        )

# ---- L1: 因子轨迹卖出事件 ----
sell_exprs = []

# 1. sell_qd_peak: QD>70 + QD下降 + JQD下降 = 驱动力见顶回落
if all(c in cs_all.columns for c in ["qd", "qd_prev1", "jqd", "jqd_prev1"]):
    sell_exprs.append(
        ((pl.col("qd") > 70) & (pl.col("qd") < pl.col("qd_prev1")) & (pl.col("jqd") < pl.col("jqd_prev1")))
        .alias("sell_qd_peak")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_qd_peak"))

# 2. sell_sd_break: SD从>65降到<50 = 速度支撑破位
if all(c in cs_all.columns for c in ["sd", "sd_prev1"]):
    sell_exprs.append(
        ((pl.col("sd_prev1") > 65) & (pl.col("sd") < 50))
        .alias("sell_sd_break")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_sd_break"))

# 3. sell_rsi_overbought: RSI1>80 + RSI下降 = 超买回落
if all(c in cs_all.columns for c in ["rsi1", "rsi1_prev1"]):
    sell_exprs.append(
        ((pl.col("rsi1") > 80) & (pl.col("rsi1") < pl.col("rsi1_prev1")))
        .alias("sell_rsi_overbought")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_rsi_overbought"))

# 4. sell_rsi_high_decel: RSI1>70 + RSI仍在上升但加速度为负 = RSI高位减速
if all(c in cs_all.columns for c in ["rsi1", "rsi1_prev1", "rsi1_prev2"]):
    sell_exprs.append(
        ((pl.col("rsi1") > 70) & (pl.col("rsi1") > pl.col("rsi1_prev1")) &
         ((pl.col("rsi1") - pl.col("rsi1_prev1")) < (pl.col("rsi1_prev1") - pl.col("rsi1_prev2"))))
        .alias("sell_rsi_high_decel")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_rsi_high_decel"))

# 5. sell_kdj_death: K下穿D + J<80 = KDJ死叉
if all(c in cs_all.columns for c in ["k", "d", "j", "k_prev1", "d_prev1"]):
    sell_exprs.append(
        ((pl.col("k_prev1") > pl.col("d_prev1")) & (pl.col("k") < pl.col("d")) & (pl.col("j") < 80))
        .alias("sell_kdj_death")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_kdj_death"))

# 6. sell_macd_death: DIF下穿DEA = MACD死叉
if all(c in cs_all.columns for c in ["dif", "dea", "dif_prev1", "dea_prev1"]):
    sell_exprs.append(
        ((pl.col("dif_prev1") > pl.col("dea_prev1")) & (pl.col("dif") < pl.col("dea")))
        .alias("sell_macd_death")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_macd_death"))

# 7. sell_boll_retreat: BB从>0.8降到<0.5 = 从布林上轨回落
if all(c in cs_all.columns for c in ["bb", "bb_prev1"]):
    sell_exprs.append(
        ((pl.col("bb_prev1") > 0.8) & (pl.col("bb") < 0.5))
        .alias("sell_boll_retreat")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_boll_retreat"))

# 8. sell_vol_shrink: VOL<MAVOL5 且 MAVOL5<MAVOL35 = 量能萎缩
if all(c in cs_all.columns for c in ["vol", "mavol5", "mavol35"]):
    sell_exprs.append(
        ((pl.col("vol") < pl.col("mavol5")) & (pl.col("mavol5") < pl.col("mavol35")))
        .alias("sell_vol_shrink")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_vol_shrink"))

# 9. sell_adtm_exhaust: ADTM从>0.3降到<0 = 动量耗尽
if all(c in cs_all.columns for c in ["adtm", "adtm_prev1"]):
    sell_exprs.append(
        ((pl.col("adtm_prev1") > 0.3) & (pl.col("adtm") < 0))
        .alias("sell_adtm_exhaust")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_adtm_exhaust"))

# 10. sell_qd_jqd_diverge: QD上升+JQD下降 = 驱动力上升但加速度下降（顶背离前兆）
if all(c in cs_all.columns for c in ["qd", "qd_prev1", "jqd", "jqd_prev1"]):
    sell_exprs.append(
        ((pl.col("qd") > pl.col("qd_prev1")) & (pl.col("jqd") < pl.col("jqd_prev1")) & (pl.col("qd") > 60))
        .alias("sell_qd_jqd_diverge")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_qd_jqd_diverge"))

# 11. sell_cci_overbought: CCI从>200降到<100 = CCI超买回落
if all(c in cs_all.columns for c in ["cci", "cci_prev1"]):
    sell_exprs.append(
        ((pl.col("cci_prev1") > 200) & (pl.col("cci") < 100))
        .alias("sell_cci_overbought")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_cci_overbought"))

# 12. sell_band_width_shrink: band_width从扩张转为收缩 = 波动率收缩（趋势结束）
if all(c in cs_all.columns for c in ["band_width", "band_width_prev1", "band_width_prev2"]):
    sell_exprs.append(
        ((pl.col("band_width_prev1") > pl.col("band_width_prev2")) & (pl.col("band_width") < pl.col("band_width_prev1")) & (pl.col("bb") > 0.5))
        .alias("sell_band_width_shrink")
    )
else:
    sell_exprs.append(pl.lit(False).alias("sell_band_width_shrink"))

cs_all = cs_all.with_columns(sell_exprs)

# ---- L2: 临界卖出事件 ----
# decel_bear: 因子在高位+仍在上升+但加速度为负
for factor, high_thresh in [("rsi1", 70), ("rsi2", 65), ("rsi3", 60), ("k", 80), ("cci", 150), ("adtm", 0.3)]:
    f_col = factor
    f_prev1 = f"{factor}_prev1"
    f_prev2 = f"{factor}_prev2"
    if all(c in cs_all.columns for c in [f_col, f_prev1, f_prev2]):
        cs_all = cs_all.with_columns(
            ((pl.col(f_col) > high_thresh) & (pl.col(f_col) > pl.col(f_prev1)) &
             ((pl.col(f_col) - pl.col(f_prev1)) < (pl.col(f_prev1) - pl.col(f_prev2))))
            .alias(f"decel_bear_{factor}")
        )
    else:
        cs_all = cs_all.with_columns(pl.lit(False).alias(f"decel_bear_{factor}"))

# div_build_bear: 价格接近前高但因子已低于前高 = 顶背离构建
for factor in ["rsi1", "cci", "dif", "jqd", "k"]:
    f_col = factor
    f_prev5 = f"{factor}_prev5"
    if all(c in cs_all.columns for c in [f_col, f_prev5, "close", "close_max5", "close_prev5"]):
        cs_all = cs_all.with_columns(
            ((pl.col("close") >= pl.col("close_max5") * 0.97) &  # 价格接近5日高点
             (pl.col("close") >= pl.col("close_prev5")) &  # 价格高于5日前
             (pl.col(f_col) < pl.col(f_prev5)))  # 但因子低于5日前
            .alias(f"div_build_bear_{factor}")
        )
    else:
        cs_all = cs_all.with_columns(pl.lit(False).alias(f"div_build_bear_{factor}"))

# sync_bear: 多因子同步看跌（>=3个bear条件满足）
bear_cols = [c for c in cs_all.columns if c.startswith("decel_bear_") or c.startswith("div_build_bear_")]
if bear_cols:
    cs_all = cs_all.with_columns(
        (sum(pl.col(c).cast(pl.Int32) for c in bear_cols) >= 3).alias("sync_bear")
    )
else:
    cs_all = cs_all.with_columns(pl.lit(False).alias("sync_bear"))

print(f"  卖出事件计算完成")

# ============================================================
# Step 4: 构建候选卖出日（上榜后1-35天）
# ============================================================
print("Step 4: 构建候选卖出日")

listed_idx = all_listed.join(dates_df, on="date", how="inner").rename(
    {"date_row_idx": "list_row_idx", "date": "list_date"}
)

offsets = pl.DataFrame({"offset": list(range(1, 36))})
candidates = listed_idx.join(offsets, how="cross")
candidates = candidates.with_columns(
    (pl.col("list_row_idx") + pl.col("offset")).alias("sell_row_idx")
)
max_idx = len(all_dates) - 1
candidates = candidates.filter(pl.col("sell_row_idx") <= max_idx)

candidates = candidates.join(
    dates_df.rename({"date": "sell_date", "date_row_idx": "sell_row_idx"}),
    on="sell_row_idx", how="inner"
)

# join价格
candidates = candidates.join(
    raw_all.select(["symbol", "date", "close"]).rename({"date": "sell_date", "close": "sell_close"}),
    on=["symbol", "sell_date"], how="inner"
).join(
    raw_all.select(["symbol", "date", "close"]).rename({"date": "list_date", "close": "list_close"}),
    on=["symbol", "list_date"], how="inner"
)

# join卖出事件和因子
sell_event_cols = [c for c in cs_all.columns if c.startswith("sell_") or c.startswith("decel_bear_") or c.startswith("div_build_bear_") or c == "sync_bear"]
factor_cols_to_join = ["qd", "jqd", "sd", "jsd", "rsi1", "cci", "bb", "k", "d", "j", "dif", "dea", "macd", "adx", "adtm", "vol", "mavol5", "mavol35", "band_width"]
join_cols = ["symbol", "date"] + [c for c in sell_event_cols if c in cs_all.columns] + [c for c in factor_cols_to_join if c in cs_all.columns] + ["t3_ret", "t5_ret", "t10_ret"]
join_cols = [c for c in join_cols if c in cs_all.columns]
cs_select = cs_all.select(join_cols)

candidates = candidates.join(
    cs_select,
    left_on=["symbol", "sell_date"],
    right_on=["symbol", "date"],
    how="left"
)

# 计算涨幅（从上榜日到卖出日）
candidates = candidates.with_columns(
    ((pl.col("sell_close") - pl.col("list_close")) / pl.col("list_close") * 100).alias("gain_pct")
)

print(f"  卖出候选: {len(candidates)} 条")

# ============================================================
# Step 5: 统计各卖出事件胜率
# ============================================================
print("Step 5: 统计各卖出事件胜率")

# 只看上榜后涨幅>5%的股票（已经涨了才需要考虑卖出）
candidates_with_gain = candidates.filter(pl.col("gain_pct") > 5)
print(f"  涨幅>5%的候选: {len(candidates_with_gain)} 条")

# 统计每个卖出事件（排除非事件列）
all_sell_events = [c for c in candidates_with_gain.columns
                   if (c.startswith("sell_") or c.startswith("decel_bear_") or c.startswith("div_build_bear_") or c == "sync_bear")
                   and candidates_with_gain[c].dtype == pl.Boolean]

print(f"\n{'事件名':<30} {'触发次数':>8} {'T+3胜率':>8} {'T+5胜率':>8} {'T+10胜率':>8} {'T+3平均':>8} {'T+5平均':>8} {'T+10平均':>8}")
print("-" * 110)

event_stats = []
for evt in all_sell_events:
    triggered = candidates_with_gain.filter(pl.col(evt) == True)
    n = len(triggered)
    if n < 10:
        continue
    
    for t_label, t_col in [("T+3", "t3_ret"), ("T+5", "t5_ret"), ("T+10", "t10_ret")]:
        if t_col not in triggered.columns:
            continue
        rets = triggered[t_col].drop_nulls().to_list()
        if not rets:
            continue
        avg = sum(rets) / len(rets)
        win = sum(1 for r in rets if r < 0) / len(rets) * 100  # 卖出后下跌=正确
        event_stats.append({
            "event": evt, "n": n, "period": t_label,
            "win_rate": win, "avg_ret": avg
        })
    
    # 打印一行
    t3_rets = triggered["t3_ret"].drop_nulls().to_list() if "t3_ret" in triggered.columns else []
    t5_rets = triggered["t5_ret"].drop_nulls().to_list() if "t5_ret" in triggered.columns else []
    t10_rets = triggered["t10_ret"].drop_nulls().to_list() if "t10_ret" in triggered.columns else []
    
    t3_win = sum(1 for r in t3_rets if r < 0) / len(t3_rets) * 100 if t3_rets else 0
    t5_win = sum(1 for r in t5_rets if r < 0) / len(t5_rets) * 100 if t5_rets else 0
    t10_win = sum(1 for r in t10_rets if r < 0) / len(t10_rets) * 100 if t10_rets else 0
    t3_avg = sum(t3_rets) / len(t3_rets) if t3_rets else 0
    t5_avg = sum(t5_rets) / len(t5_rets) if t5_rets else 0
    t10_avg = sum(t10_rets) / len(t10_rets) if t10_rets else 0
    
    print(f"{evt:<30} {n:>8} {t3_win:>7.1f}% {t5_win:>7.1f}% {t10_win:>7.1f}% {t3_avg:>+7.2f}% {t5_avg:>+7.2f}% {t10_avg:>+7.2f}%")

# ============================================================
# Step 6: L3 Combo卖出事件（2-3事件AND组合）
# ============================================================
print("\nStep 6: L3 Combo卖出事件")

# 找出T+5胜率>55%的单事件（卖出后下跌=正确）
good_events = []
for stat in event_stats:
    if stat["period"] == "T+5" and stat["win_rate"] > 55 and stat["n"] >= 30:
        good_events.append(stat["event"])

print(f"  T+5胜率>55%的单事件: {good_events}")

# 2事件组合
combo_results = []
for i in range(len(good_events)):
    for j in range(i + 1, len(good_events)):
        e1, e2 = good_events[i], good_events[j]
        combo_mask = (pl.col(e1) == True) & (pl.col(e2) == True)
        triggered = candidates_with_gain.filter(combo_mask)
        n = len(triggered)
        if n < 5:
            continue
        
        for t_label, t_col in [("T+3", "t3_ret"), ("T+5", "t5_ret"), ("T+10", "t10_ret")]:
            if t_col not in triggered.columns:
                continue
            rets = triggered[t_col].drop_nulls().to_list()
            if not rets:
                continue
            avg = sum(rets) / len(rets)
            win = sum(1 for r in rets if r < 0) / len(rets) * 100
            combo_results.append({
                "combo": f"{e1}+{e2}", "n": n, "period": t_label,
                "win_rate": win, "avg_ret": avg
            })

# 打印top combo
combo_df = pl.DataFrame(combo_results) if combo_results else pl.DataFrame()
if not combo_df.is_empty():
    combo_t5 = combo_df.filter(pl.col("period") == "T+5").sort("win_rate", descending=True)
    print(f"\n  2事件组合 (T+5胜率排序):")
    print(f"  {'组合':<65} {'n':>5} {'胜率':>7} {'平均收益':>8}")
    print("  " + "-" * 90)
    for row in combo_t5.head(30).iter_rows(named=True):
        print(f"  {row['combo']:<65} {row['n']:>5} {row['win_rate']:>6.1f}% {row['avg_ret']:>+7.2f}%")

# ============================================================
# Step 7: 3事件组合（最优2事件+第3事件）
# ============================================================
print("\nStep 7: 3事件组合")

if not combo_df.is_empty():
    # 取T+5胜率最高的5个2事件组合
    top_combos = combo_t5.head(5)
    triple_results = []
    
    for combo_row in top_combos.iter_rows(named=True):
        combo_str = combo_row["combo"]
        e1, e2 = combo_str.split("+")
        for e3 in good_events:
            if e3 in [e1, e2]:
                continue
            combo_mask = (pl.col(e1) == True) & (pl.col(e2) == True) & (pl.col(e3) == True)
            triggered = candidates_with_gain.filter(combo_mask)
            n = len(triggered)
            if n < 3:
                continue
            
            for t_label, t_col in [("T+3", "t3_ret"), ("T+5", "t5_ret"), ("T+10", "t10_ret")]:
                if t_col not in triggered.columns:
                    continue
                rets = triggered[t_col].drop_nulls().to_list()
                if not rets:
                    continue
                avg = sum(rets) / len(rets)
                win = sum(1 for r in rets if r < 0) / len(rets) * 100
                triple_results.append({
                    "combo": f"{e1}+{e2}+{e3}", "n": n, "period": t_label,
                    "win_rate": win, "avg_ret": avg
                })
    
    triple_df = pl.DataFrame(triple_results) if triple_results else pl.DataFrame()
    if not triple_df.is_empty():
        triple_t5 = triple_df.filter(pl.col("period") == "T+5").sort("win_rate", descending=True)
        print(f"  3事件组合 (T+5胜率排序):")
        print(f"  {'组合':<95} {'n':>5} {'胜率':>7} {'平均收益':>8}")
        print("  " + "-" * 120)
        for row in triple_t5.head(20).iter_rows(named=True):
            print(f"  {row['combo']:<95} {row['n']:>5} {row['win_rate']:>6.1f}% {row['avg_ret']:>+7.2f}%")

# ============================================================
# Step 8: 生成卖出信号并保存
# ============================================================
print("\nStep 8: 生成卖出信号并保存")

# 使用最优combo作为卖出信号
# 先确定最优2事件组合
best_sell_combo = None
if not combo_df.is_empty():
    combo_t5_best = combo_df.filter((pl.col("period") == "T+5") & (pl.col("n") >= 10)).sort("win_rate", descending=True)
    if not combo_t5_best.is_empty():
        best_sell_combo = combo_t5_best.row(0, named=True)

# 也收集所有单事件信号
sell_signals = []

for evt in all_sell_events:
    triggered = candidates.filter(pl.col(evt) == True)
    if triggered.is_empty():
        continue
    for row in triggered.iter_rows(named=True):
        sell_signals.append({
            "symbol": row["symbol"],
            "list_date": row["list_date"],
            "sell_date": row["sell_date"],
            "sell_close": row.get("sell_close"),
            "list_close": row.get("list_close"),
            "source": row.get("source", ""),
            "days_after_list": row.get("offset"),
            "gain_pct": row.get("gain_pct"),
            "t3_ret": row.get("t3_ret"),
            "t5_ret": row.get("t5_ret"),
            "t10_ret": row.get("t10_ret"),
            "signal_name": evt,
        })

if sell_signals:
    sell_df = pl.DataFrame(sell_signals)
    # 去重：同一股票同一天只保留一个信号
    sell_df = sell_df.sort(["symbol", "sell_date", "gain_pct"], descending=[False, False, True])
    sell_df = sell_df.unique(subset=["symbol", "sell_date", "signal_name"])
    
    output_path = str(PROJECT_ROOT / "sandbox" / "debug" / "sp_sell_research.parquet")
    sell_df.write_parquet(output_path)
    print(f"  卖出信号保存: {len(sell_df)} 条 -> {output_path}")
else:
    print("  无卖出信号")

# ============================================================
# Step 9: 汇总统计
# ============================================================
print("\n" + "=" * 80)
print("卖出信号研究汇总")
print("=" * 80)

# 基线：所有候选日的T+5收益分布
all_t5 = candidates_with_gain["t5_ret"].drop_nulls().to_list()
if all_t5:
    baseline_avg = sum(all_t5) / len(all_t5)
    baseline_win = sum(1 for r in all_t5 if r < 0) / len(all_t5) * 100
    print(f"\n基线（涨幅>5%后所有候选日）: n={len(all_t5)}, T+5平均={baseline_avg:+.2f}%, 卖出正确率={baseline_win:.1f}%")

# 最优单事件
if event_stats:
    t5_stats = [s for s in event_stats if s["period"] == "T+5" and s["n"] >= 30]
    if t5_stats:
        best_single = max(t5_stats, key=lambda x: x["win_rate"])
        print(f"最优单事件: {best_single['event']}, n={best_single['n']}, T+5卖出正确率={best_single['win_rate']:.1f}%, T+5平均={best_single['avg_ret']:+.2f}%")

# 最优combo
if best_sell_combo:
    print(f"最优2事件组合: {best_sell_combo['combo']}, n={best_sell_combo['n']}, T+5卖出正确率={best_sell_combo['win_rate']:.1f}%, T+5平均={best_sell_combo['avg_ret']:+.2f}%")

print("\n完成！")
