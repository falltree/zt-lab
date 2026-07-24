"""
SP_PULLBACK 回调买点生成器（生产版v2）
======================================

信号来源：
  1. 轨迹事件评分（旧版）：JQD零轴穿越、QD底背离、价格底背离等事件打分，score>=5触发
  2. QD<30回调买点（新增）：QD下降到30以下即触发

选股源（6 个物种）：
  - ACOS v2   (civilization):  storage/predictions/civilization/YYYYMMDD/top20.parquet
  - ACOS v2.1 (acos21):        storage/predictions/acos21/top20_all.parquet
  - V4 猎手:                    sandbox/experiments/hunter_v4_top20.parquet
  - V8 猎手:                    sandbox/experiments/hunter_v8_top20.parquet
  - Vanguard:                   sandbox/experiments/vanguard_top20.parquet
  - P9 跨周期:                  sandbox/experiments/cross_mp_top20.parquet

时间窗口（2026-07-06 恢复版扩展）：
  - 候选买入日 = 上榜后 1~45 个交易日（"过去 45 个交易日"窗口）
  - 信号触发条件保留原版：轨迹事件 score>=5 且 offset>=7；QD<30 且 offset>=5

输出：sandbox/debug/sp_pullback_backtest_v2.parquet
  列: symbol, list_date, buy_date, buy_close, source, days_after_list,
      t3_ret, t5_ret, t10_ret, signal_name, signal_wr, pullback_pct, list_close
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
# Step 1: 构建上榜股票池
# ============================================================
print("Step 1: 构建上榜股票池")

acos21_all = pl.read_parquet(str(PROJECT_ROOT / "storage/predictions/acos21/top20_all.parquet"))
# 排除物种为反转猎手(SP_REVERSAL)的股票——反转猎手本身就是超卖反弹策略，不适合回调买点
if "species_id" in acos21_all.columns:
    reversal_symbols = set(acos21_all.filter(pl.col("species_id") == "SP_REVERSAL")["symbol"].to_list())
    print(f"  排除反转猎手: {len(reversal_symbols)} 只股票")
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

# 加载实验数据源（V4 / V8 / Vanguard / P9 跨周期）
exp_dir = PROJECT_ROOT / "sandbox/experiments"
# (文件名, source 标签) — 与 web 端 _src_map 保持一致
exp_sources = [
    ("vanguard_top20.parquet", "vanguard"),
    ("hunter_v4_top20.parquet", "v4"),
    ("hunter_v8_top20.parquet", "v8"),
    ("cross_mp_top20.parquet", "cross_mp"),
]
for exp_filename, exp_label in exp_sources:
    exp_path = exp_dir / exp_filename
    if not exp_path.exists():
        print(f"  {exp_label} 实验数据不存在: {exp_path}")
        continue
    try:
        exp_df = pl.read_parquet(str(exp_path), columns=["symbol", "date", "rank"])
        if exp_df["date"].dtype == pl.String:
            exp_df = exp_df.with_columns(pl.col("date").str.to_date().alias("date"))
        elif exp_df["date"].dtype != pl.Date:
            exp_df = exp_df.with_columns(pl.col("date").cast(pl.Date).alias("date"))
        # 只取 Top20
        if "rank" in exp_df.columns:
            exp_df = exp_df.filter(pl.col("rank") <= 20)
        exp_listed = exp_df.select(["symbol", "date"]).with_columns(
            pl.lit(exp_label).alias("source")
        )
        all_listed = pl.concat([all_listed, exp_listed], how="diagonal_relaxed")
        print(f"  {exp_label} 实验上榜: {len(exp_listed)} 条")
    except Exception as e:
        print(f"  {exp_label} 实验数据加载失败: {e}")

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

FACTOR_COLS = ["qd", "jqd", "sd", "jsd", "zd", "jzd", "rsi1", "rsi2", "cci",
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

# ============================================================
# Step 3: 计算轨迹因子
# ============================================================
print("Step 3: 计算轨迹因子")

# 历史值（用于轨迹事件和底背离）
for col in ["qd", "jqd", "rsi1", "sd", "jsd", "close"]:
    if col not in cs_all.columns:
        continue
    for shift in [1, 2, 3, 5]:
        cs_all = cs_all.with_columns(
            pl.col(col).shift(shift).over("symbol").alias(f"{col}_prev{shift}")
        )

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
if all(c in cs_all.columns for c in ["qd", "qd_prev3", "jqd", "jqd_prev3"]):
    trajectory_exprs.append(
        ((pl.col("qd") < pl.col("qd_prev3")) & (pl.col("jqd") > pl.col("jqd_prev3"))).alias("evt_qd_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_qd_divergence"))

# 事件3: 价格底背离（近5日价格创新低 但 QD近5日未创新低）
if all(c in cs_all.columns for c in ["close", "close_min5", "qd", "qd_prev5"]):
    trajectory_exprs.append(
        ((pl.col("close") == pl.col("close_min5")) & (pl.col("close") < pl.col("close_prev5")) & (pl.col("qd") > pl.col("qd_prev5"))).alias("evt_price_qd_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_price_qd_divergence"))

# 事件4: RSI底背离
if all(c in cs_all.columns for c in ["close", "close_min5", "rsi1", "rsi1_prev5"]):
    trajectory_exprs.append(
        ((pl.col("close") == pl.col("close_min5")) & (pl.col("close") < pl.col("close_prev5")) & (pl.col("rsi1") > pl.col("rsi1_prev5"))).alias("evt_price_rsi_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_price_rsi_divergence"))

# 事件5: JQD连续上升3日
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

# 事件7: SD底背离
if all(c in cs_all.columns for c in ["sd", "sd_prev3", "jsd", "jsd_prev3"]):
    trajectory_exprs.append(
        ((pl.col("sd") < pl.col("sd_prev3")) & (pl.col("jsd") > pl.col("jsd_prev3"))).alias("evt_sd_divergence")
    )
else:
    trajectory_exprs.append(pl.lit(False).alias("evt_sd_divergence"))

cs_all = cs_all.with_columns(trajectory_exprs)

# close变化方向
cs_all = cs_all.with_columns(
    pl.when(pl.col("close") > pl.col("close_prev1")).then(1)
    .when(pl.col("close") < pl.col("close_prev1")).then(-1)
    .otherwise(0).alias("price_dir1")
)

# T+N收益
for shift in [1, 2, 3, 5, 10]:
    cs_all = cs_all.with_columns(
        pl.col("close").shift(-shift).over("symbol").alias(f"close_p{shift}")
    )
for t in [1, 2, 3, 5, 10]:
    if f"close_p{t}" in cs_all.columns:
        cs_all = cs_all.with_columns(
            ((pl.col(f"close_p{t}") - pl.col("close")) / pl.col("close") * 100).alias(f"t{t}_ret")
        )

print(f"  轨迹因子计算完成")

# ============================================================
# Step 4: 构建候选买入日（上榜后 1-45 个交易日）
# ============================================================
print("Step 4: 构建候选买入日")

listed_idx = all_listed.join(dates_df, on="date", how="inner").rename(
    {"date_row_idx": "list_row_idx", "date": "list_date"}
)

# 生成 1-45 天偏移（"过去 45 个交易日"窗口）
# offset = buy_date 相对 list_date 的交易日偏移
# offset=1 表示上榜后第 1 个交易日买；offset=45 表示上榜后第 45 个交易日买
offsets = pl.DataFrame({"offset": list(range(1, 46))})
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

# join价格
candidates = candidates.join(
    raw_all.select(["symbol", "date", "close"]).rename({"date": "buy_date", "close": "buy_close"}),
    on=["symbol", "buy_date"], how="inner"
).join(
    raw_all.select(["symbol", "date", "close"]).rename({"date": "list_date", "close": "list_close"}),
    on=["symbol", "list_date"], how="inner"
)

# join轨迹事件和因子
evt_and_factor_cols = ["symbol", "date", "qd", "jqd", "rsi1",
                       "evt_jqd_cross_zero", "evt_qd_divergence",
                       "evt_price_qd_divergence", "evt_price_rsi_divergence",
                       "evt_jqd_3day_rise", "evt_qd_bounce", "evt_sd_divergence",
                       "price_dir1", "t3_ret", "t5_ret", "t10_ret"]
evt_and_factor_cols = [c for c in evt_and_factor_cols if c in cs_all.columns]
cs_select = cs_all.select(evt_and_factor_cols)

candidates = candidates.join(
    cs_select,
    left_on=["symbol", "buy_date"],
    right_on=["symbol", "date"],
    how="left"
)

# 前置条件：当前收盘价 < 上榜日收盘价（已回调）
candidates = candidates.filter(pl.col("buy_close") < pl.col("list_close"))

# 计算回调幅度
candidates = candidates.with_columns(
    ((pl.col("list_close") - pl.col("buy_close")) / pl.col("list_close") * 100).alias("pullback_pct")
)

print(f"  回调候选: {len(candidates)} 条")

# ============================================================
# Step 5: 信号1 - 轨迹事件评分（旧版逻辑）
# ============================================================
print("Step 5: 信号1 - 轨迹事件评分")

# 回调深度加分
candidates = candidates.with_columns(
    pl.when(pl.col("pullback_pct") >= 10).then(3)
    .when(pl.col("pullback_pct") >= 5).then(2)
    .otherwise(0).alias("s_deep_pullback")
)

# L2 核心轨迹事件（各+3分）
score_exprs = []
l2_events = ["evt_jqd_cross_zero", "evt_qd_divergence", "evt_price_qd_divergence"]
l3_events = ["evt_price_rsi_divergence", "evt_jqd_3day_rise", "evt_qd_bounce", "evt_sd_divergence"]

for evt in l2_events:
    if evt in candidates.columns:
        score_exprs.append(pl.when(pl.col(evt)).then(3).otherwise(0).alias(f"s_{evt}"))
    else:
        score_exprs.append(pl.lit(0).alias(f"s_{evt}"))

for evt in l3_events:
    if evt in candidates.columns:
        score_exprs.append(pl.when(pl.col(evt)).then(1).otherwise(0).alias(f"s_{evt}"))
    else:
        score_exprs.append(pl.lit(0).alias(f"s_{evt}"))

candidates = candidates.with_columns(score_exprs)

# 总分
score_cols = [c for c in candidates.columns if c.startswith("s_")]
candidates = candidates.with_columns(
    sum(pl.col(c) for c in score_cols).alias("score")
)

# 买入条件：score >= 5 且 offset >= 7（旧版逻辑）
trajectory_buys = candidates.filter(
    (pl.col("score") >= 5) & (pl.col("offset") >= 7)
)

# 统计各事件触发次数
all_events = l2_events + l3_events
for evt in all_events:
    if evt in trajectory_buys.columns:
        cnt = trajectory_buys.filter(pl.col(evt)).height
        print(f"  {evt}: {cnt}")

# 每次上榜只保留首次买入
trajectory_buys = (
    trajectory_buys.sort(["symbol", "list_date", "offset"])
    .group_by(["symbol", "list_date"])
    .agg([
        pl.first("buy_date"),
        pl.first("buy_close"),
        pl.first("list_close"),
        pl.first("source"),
        pl.first("offset").alias("days_after_list"),
        pl.first("t3_ret"),
        pl.first("t5_ret"),
        pl.first("t10_ret"),
        pl.first("pullback_pct"),
        pl.first("score").alias("score"),
    ])
)

# 计算实际胜率
t5_traj = trajectory_buys["t5_ret"].drop_nulls()
traj_wr = (t5_traj > 0).mean() * 100 if len(t5_traj) > 0 else 0
trajectory_buys = trajectory_buys.with_columns([
    pl.lit("轨迹事件评分").alias("signal_name"),
    pl.lit(round(traj_wr, 1)).alias("signal_wr"),
])
print(f"  轨迹事件评分: n={len(trajectory_buys)}, T+5胜率={traj_wr:.1f}%")

# ============================================================
# Step 6: 信号2 - QD<30回调买点（新增）
# ============================================================
print("Step 6: 信号2 - QD<30回调买点")

# 条件：QD < 30 且 当日下跌（price_dir1 == -1）且 offset >= 5
qd30_buys = candidates.filter(
    (pl.col("qd") < 30) &
    (pl.col("price_dir1") == -1) &
    (pl.col("offset") >= 5)
)

# 每次上榜只保留首次买入
qd30_buys = (
    qd30_buys.sort(["symbol", "list_date", "offset"])
    .group_by(["symbol", "list_date"])
    .agg([
        pl.first("buy_date"),
        pl.first("buy_close"),
        pl.first("list_close"),
        pl.first("source"),
        pl.first("offset").alias("days_after_list"),
        pl.first("t3_ret"),
        pl.first("t5_ret"),
        pl.first("t10_ret"),
        pl.first("pullback_pct"),
    ])
)

t5_qd30 = qd30_buys["t5_ret"].drop_nulls()
qd30_wr = (t5_qd30 > 0).mean() * 100 if len(t5_qd30) > 0 else 0
qd30_buys = qd30_buys.with_columns([
    pl.lit("QD<30回调").alias("signal_name"),
    pl.lit(round(qd30_wr, 1)).alias("signal_wr"),
])
print(f"  QD<30回调: n={len(qd30_buys)}, T+5胜率={qd30_wr:.1f}%")

# ============================================================
# Step 7: 合并所有信号
# ============================================================
print("Step 7: 合并所有信号")

all_buy_points = []

if len(trajectory_buys) > 0:
    all_buy_points.append(trajectory_buys)
if len(qd30_buys) > 0:
    all_buy_points.append(qd30_buys)

if not all_buy_points:
    print("  无买点信号")
    sys.exit(0)

buy_points = pl.concat(all_buy_points, how="diagonal_relaxed")

# 去重：同一股票同一买点日，保留signal_wr最高的
buy_points = buy_points.sort(["symbol", "buy_date", "signal_wr"]).unique(
    subset=["symbol", "buy_date"], keep="last"
)

print(f"\n  总买点数: {len(buy_points)} 条")
print(f"  覆盖交易日: {buy_points['buy_date'].n_unique()} 天")

t5_all = buy_points["t5_ret"].drop_nulls()
if len(t5_all) > 0:
    print(f"  去重后 T+5均收益: {t5_all.mean():+.2f}%, 胜率: {(t5_all>0).mean()*100:.1f}%")

# 按信号类型统计
for sig_name in buy_points["signal_name"].unique().to_list():
    sub = buy_points.filter(pl.col("signal_name") == sig_name)
    t5_sub = sub["t5_ret"].drop_nulls()
    if len(t5_sub) > 0:
        print(f"  {sig_name}: n={len(sub)}, T+5胜率={(t5_sub>0).mean()*100:.1f}%")

# 保存
output_path = PROJECT_ROOT / "sandbox/debug/sp_pullback_backtest_v2.parquet"
PathGuard.ensure_dir(output_path.parent)
PathGuard.write_parquet(buy_points, output_path)
print(f"\n  买点数据已保存: {output_path}")

# 验证
for sym in ["301377", "688359"]:
    check = buy_points.filter(pl.col("symbol") == sym)
    if len(check) > 0:
        print(f"\n  {sym}验证:")
        for row in check.iter_rows(named=True):
            print(f"    list={row['list_date']}, buy={row['buy_date']}, close={row['buy_close']:.2f}, signal={row['signal_name']}")
            for t in [3, 5, 10]:
                v = row.get(f"t{t}_ret")
                if v is not None:
                    print(f"    T+{t}={v:+.2f}%")
    else:
        print(f"\n  {sym}: 未找到买点")

print("\nDone!")
