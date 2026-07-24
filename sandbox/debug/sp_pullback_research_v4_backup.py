"""
SP_PULLBACK v8b — QD位置 + 因子方向组合，在低点日上测试
=======================================================

核心逻辑：
  1. 低点日 = 当日下跌 + 次日反弹的转折日（基线胜率60.1%）
  2. QD位置条件：QD<30（低位）或 QD 40-60+SD>=65（中位+高速度）
  3. 因子方向组合：从v8发现的高胜率模式
  4. 两者结合 → 实时买点信号

实时交易逻辑：
  当天收盘时：
  - 股票在ACOS上榜后5-35天内
  - 当日收盘 < 前日收盘（下跌日）
  - QD<30 或 (QD 40-60 且 SD>=65)
  - 因子方向组合符合高胜率模式
  → 买入（赌明天开始反弹）
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import gc
import polars as pl
import numpy as np
from pathlib import Path
from datetime import date
from core.path_guard import PathGuard
from itertools import product

PROJECT_ROOT = Path("/home/falltree/zt-lab")

# ============================================================
# Step 1: 数据加载（复用v8逻辑，精简）
# ============================================================
print("加载数据...")

acos21_all = pl.read_parquet(str(PROJECT_ROOT / "storage/predictions/acos21/top20_all.parquet"))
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
for w in [5, 10, 20, 30]:
    raw_all = raw_all.with_columns(pl.col("close").rolling_mean(w).over("symbol").alias(f"ma{w}"))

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
    raw_all.select(["symbol", "date", "close", "high", "low", "open", "ma5", "ma10", "ma20", "ma30"]),
    on=["symbol", "date"], how="left"
)

# 因子变化轨迹
trajectory_cols = ["qd", "jqd", "sd", "jsd", "zd", "jzd", "k", "d", "j",
                   "dif", "dea", "macd", "rsi1", "adx", "cci"]

for col in trajectory_cols:
    if col not in cs_all.columns:
        continue
    for shift in [1, 2, 3]:
        cs_all = cs_all.with_columns(
            pl.col(col).shift(shift).over("symbol").alias(f"{col}_m{shift}")
        )
    cs_all = cs_all.with_columns(
        (pl.col(col) - pl.col(f"{col}_m1")).alias(f"{col}_chg1")
    )
    cs_all = cs_all.with_columns(
        pl.when(pl.col(f"{col}_chg1") > 0.1).then(1)
        .when(pl.col(f"{col}_chg1") < -0.1).then(-1)
        .otherwise(0).alias(f"{col}_dir1")
    )
    if f"{col}_m3" in cs_all.columns:
        cs_all = cs_all.with_columns(
            (pl.col(col) - pl.col(f"{col}_m3")).alias(f"{col}_chg3")
        )
        cs_all = cs_all.with_columns(
            pl.when(pl.col(f"{col}_chg3") > 0.3).then(1)
            .when(pl.col(f"{col}_chg3") < -0.3).then(-1)
            .otherwise(0).alias(f"{col}_dir3")
        )
    chg1_m1 = pl.col(f"{col}_chg1").shift(1).over("symbol").alias(f"{col}_chg1_m1")
    cs_all = cs_all.with_columns(chg1_m1)
    cs_all = cs_all.with_columns(
        (pl.col(f"{col}_chg1") - pl.col(f"{col}_chg1_m1")).alias(f"{col}_acc")
    )

for shift in [1, 2, 3]:
    cs_all = cs_all.with_columns(
        pl.col("close").shift(shift).over("symbol").alias(f"close_m{shift}")
    )
cs_all = cs_all.with_columns(
    pl.when(pl.col("close") > pl.col("close_m1")).then(1)
    .when(pl.col("close") < pl.col("close_m1")).then(-1)
    .otherwise(0).alias("price_dir1")
)

for shift in [1, 2, 3, 5, 10]:
    cs_all = cs_all.with_columns(
        pl.col("close").shift(-shift).over("symbol").alias(f"close_p{shift}")
    )
for t in [1, 2, 3, 5, 10]:
    if f"close_p{t}" in cs_all.columns:
        cs_all = cs_all.with_columns(
            ((pl.col(f"close_p{t}") - pl.col("close")) / pl.col("close") * 100).alias(f"t{t}_ret")
        )

for ma in ["ma5", "ma10", "ma20"]:
    if ma in cs_all.columns:
        cs_all = cs_all.with_columns(pl.col(ma).shift(1).over("symbol").alias(f"{ma}_m1"))
        cs_all = cs_all.with_columns(
            pl.when(pl.col(ma) > pl.col(f"{ma}_m1")).then(1)
            .when(pl.col(ma) < pl.col(f"{ma}_m1")).then(-1)
            .otherwise(0).alias(f"{ma}_dir")
        )

if all(c in cs_all.columns for c in ["ma5", "ma10"]):
    cs_all = cs_all.with_columns((pl.col("ma5") > pl.col("ma10")).alias("ma5_gt_ma10"))

# 低点日标记
cs_all = cs_all.with_columns(
    pl.col("price_dir1").shift(-1).over("symbol").alias("price_dir1_next")
)
cs_all = cs_all.with_columns(
    ((pl.col("price_dir1") == -1) & (pl.col("price_dir1_next") == 1)).alias("is_trough")
)

print(f"  数据加载完成")

# ============================================================
# Step 2: 构建低点日候选集
# ============================================================
print(f"\n{'='*80}")
print("Step 2: 构建低点日候选集")
print(f"{'='*80}")

listed_idx = all_listed.join(dates_df, on="date", how="inner").rename(
    {"date_row_idx": "list_row_idx", "date": "list_date"}
)

# 所有上榜后5-35天内的下跌日（不限于低点日，因为实时中我们不知道明天是否反弹）
# 但为了回测，我们分两组：
# A. 低点日（次日确认反弹）— 用于评估因子特征的区分能力
# B. 所有下跌日 — 用于模拟实时买点

# 先做A：低点日分析
troughs = cs_all.filter(pl.col("is_trough")).select(["symbol", "date"]).join(
    dates_df, on="date", how="inner"
).rename({"date_row_idx": "trough_row_idx", "date": "trough_date"})

listed_troughs = listed_idx.join(troughs, on="symbol", how="inner")
listed_troughs = listed_troughs.with_columns(
    (pl.col("trough_row_idx") - pl.col("list_row_idx")).alias("days_after_list")
)
listed_troughs = listed_troughs.filter(
    (pl.col("days_after_list") >= 5) & (pl.col("days_after_list") <= 35)
)

# join因子
factor_cols = ["symbol", "date", "close", "qd", "jqd", "sd", "jsd", "zd", "jzd",
               "k", "d", "j", "dif", "dea", "macd", "rsi1", "cci", "adx",
               "qd_dir1", "qd_dir3", "qd_chg1", "qd_acc",
               "jqd_dir1", "jqd_dir3", "jqd_chg1", "jqd_acc",
               "sd_dir1", "sd_dir3", "sd_chg1",
               "jsd_dir1", "jsd_dir3", "jsd_chg1",
               "zd_dir1", "jzd_dir1",
               "k_dir1", "k_dir3",
               "d_dir1", "j_dir1",
               "dif_dir1", "dif_dir3",
               "dea_dir1", "macd_dir1",
               "rsi1_dir1", "adx_dir1", "cci_dir1",
               "price_dir1",
               "ma5_dir", "ma10_dir", "ma20_dir", "ma5_gt_ma10",
               "t1_ret", "t2_ret", "t3_ret", "t5_ret", "t10_ret",
               "qd_m1", "qd_m2", "qd_m3",
               "jqd_m1", "jqd_m2",
               "sd_m1", "sd_m2",
               "jsd_m1", "jsd_m2"]
factor_cols = [c for c in factor_cols if c in cs_all.columns]

cs_trough = cs_all.select(factor_cols)
troughs_data = listed_troughs.join(
    cs_trough.rename({"date": "trough_date"}),
    on=["symbol", "trough_date"], how="left"
)

troughs_data = troughs_data.with_columns(
    pl.when(pl.col("t5_ret") > 0).then(pl.lit("valid"))
    .when(pl.col("t5_ret") <= 0).then(pl.lit("invalid"))
    .otherwise(pl.lit("unknown")).alias("rebound_type")
)

valid = troughs_data.filter(pl.col("rebound_type") == "valid")
invalid = troughs_data.filter(pl.col("rebound_type") == "invalid")
print(f"  低点日: {len(troughs_data)} 条")
print(f"  有效反弹(T+5>0): {len(valid)} ({len(valid)/len(troughs_data)*100:.1f}%)")
print(f"  假反弹(T+5<=0): {len(invalid)} ({len(invalid)/len(troughs_data)*100:.1f}%)")

# ============================================================
# Step 3: QD位置条件 + 因子方向组合 系统搜索
# ============================================================
print(f"\n{'='*80}")
print("Step 3: QD位置条件 + 因子方向组合 系统搜索")
print(f"{'='*80}")

# QD位置条件
qd_pos_conditions = [
    ("QD<30", pl.col("qd") < 30),
    ("QD<20", pl.col("qd") < 20),
    ("QD 40-60+SD>=65", (pl.col("qd") >= 40) & (pl.col("qd") <= 60) & (pl.col("sd") >= 65)),
    ("QD 40-60+SD>=70", (pl.col("qd") >= 40) & (pl.col("qd") <= 60) & (pl.col("sd") >= 70)),
    ("QD 40-70+SD>=65", (pl.col("qd") >= 40) & (pl.col("qd") <= 70) & (pl.col("sd") >= 65)),
    ("QD<30 或 QD40-60+SD>=65", (pl.col("qd") < 30) | ((pl.col("qd") >= 40) & (pl.col("qd") <= 60) & (pl.col("sd") >= 65))),
    ("QD<50", pl.col("qd") < 50),
]

# 因子方向组合（从v8发现的高胜率模式）
dir_combos = [
    ("无方向条件", pl.lit(True)),
    ("QD↓+JQD↑", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1)),
    ("QD↓+JQD↑+SD↓", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("sd_dir1") == -1)),
    ("QD↓+JQD↑+SD↑", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("sd_dir1") == 1)),
    ("QD↓+JQD↑+JSD↓", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("jsd_dir1") == -1)),
    ("QD↓+JQD↑+JSD↑", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("jsd_dir1") == 1)),
    ("QD↓+JQD↑+SD↓+JSD↓", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("sd_dir1") == -1) & (pl.col("jsd_dir1") == -1)),
    ("QD↓+JQD↑+SD↑+JSD↓", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("sd_dir1") == 1) & (pl.col("jsd_dir1") == -1)),
    ("QD↑+JQD↓+SD↑+JSD↓", (pl.col("qd_dir1") == 1) & (pl.col("jqd_dir1") == -1) & (pl.col("sd_dir1") == 1) & (pl.col("jsd_dir1") == -1)),
    ("QD↑+JQD↓+SD↑+JSD↓+K↓", (pl.col("qd_dir1") == 1) & (pl.col("jqd_dir1") == -1) & (pl.col("sd_dir1") == 1) & (pl.col("jsd_dir1") == -1) & (pl.col("k_dir1") == -1)),
    ("QD↓+JQD↑+SD↓+JSD↓+K↓", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("sd_dir1") == -1) & (pl.col("jsd_dir1") == -1) & (pl.col("k_dir1") == -1)),
    ("QD↓+JQD↑+MA5↑", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("ma5_dir") == 1)),
    ("QD↓+JQD↑+MA5↑+MA5>MA10", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("ma5_dir") == 1) & pl.col("ma5_gt_ma10")),
    ("JQD↑+JSD↓", (pl.col("jqd_dir1") == 1) & (pl.col("jsd_dir1") == -1)),
    ("JQD↑+JSD↓+K↓", (pl.col("jqd_dir1") == 1) & (pl.col("jsd_dir1") == -1) & (pl.col("k_dir1") == -1)),
    ("QD↓+JQD↑+SD↓+JSD↓+MA5↑", (pl.col("qd_dir1") == -1) & (pl.col("jqd_dir1") == 1) & (pl.col("sd_dir1") == -1) & (pl.col("jsd_dir1") == -1) & (pl.col("ma5_dir") == 1)),
]

print(f"\n  {'QD位置+方向组合':60s} {'n':>6s} {'T+5WR':>7s} {'T+5':>8s} {'T+10WR':>7s}")
print(f"  " + "-" * 95)

all_results = []

for qd_name, qd_expr in qd_pos_conditions:
    for dir_name, dir_expr in dir_combos:
        mask = qd_expr & dir_expr
        try:
            sub = troughs_data.filter(mask)
        except:
            continue
        n = len(sub)
        if n < 30:
            continue
        t5 = sub["t5_ret"].drop_nulls()
        if len(t5) < 30:
            continue
        t5_wr = (t5 > 0).mean() * 100
        t5_mean = t5.mean()
        t10 = sub["t10_ret"].drop_nulls()
        t10_wr = (t10 > 0).mean() * 100 if len(t10) > 0 else 0
        
        label = f"{qd_name}+{dir_name}"
        all_results.append({
            "name": label, "n": n,
            "t5_wr": t5_wr, "t5_mean": t5_mean,
            "t10_wr": t10_wr,
            "qd_name": qd_name, "dir_name": dir_name,
            "qd_expr": qd_expr, "dir_expr": dir_expr,
        })
        print(f"  {label:60s} {n:6d} {t5_wr:6.1f}% {t5_mean:+7.2f}% {t10_wr:6.1f}%")

# 按T+5胜率排序
all_results.sort(key=lambda x: -x["t5_wr"])

print(f"\n  Top 30（按T+5胜率排序）:")
print(f"  {'QD位置+方向组合':60s} {'n':>6s} {'T+5WR':>7s} {'T+5':>8s} {'T+10WR':>7s}")
print(f"  " + "-" * 95)
for r in all_results[:30]:
    print(f"  {r['name']:60s} {r['n']:6d} {r['t5_wr']:6.1f}% {r['t5_mean']:+7.2f}% {r['t10_wr']:6.1f}%")

# ============================================================
# Step 4: QD位置条件单独效果（在低点日上）
# ============================================================
print(f"\n{'='*80}")
print("Step 4: QD位置条件单独效果")
print(f"{'='*80}")

for qd_name, qd_expr in qd_pos_conditions:
    sub = troughs_data.filter(qd_expr)
    n = len(sub)
    if n < 30:
        print(f"  {qd_name:30s}: n={n}, 样本不足")
        continue
    t5 = sub["t5_ret"].drop_nulls()
    t5_wr = (t5 > 0).mean() * 100
    t5_mean = t5.mean()
    print(f"  {qd_name:30s}: n={n:6d}, T+5={t5_mean:+.2f}%/{t5_wr:.1f}%")

# ============================================================
# Step 5: 因子轨迹详细分析 — QD<30 和 QD 40-60+SD>=65
# ============================================================
print(f"\n{'='*80}")
print("Step 5: 因子轨迹详细分析")
print(f"{'='*80}")

for qd_name, qd_expr in [("QD<30", pl.col("qd") < 30),
                           ("QD 40-60+SD>=65", (pl.col("qd") >= 40) & (pl.col("qd") <= 60) & (pl.col("sd") >= 65))]:
    sub = troughs_data.filter(qd_expr)
    v = sub.filter(pl.col("rebound_type") == "valid")
    i = sub.filter(pl.col("rebound_type") == "invalid")
    
    print(f"\n  --- {qd_name}: 有效反弹 {len(v)} vs 假反弹 {len(i)} ---")
    
    # 因子轨迹对比
    print(f"  {'因子':8s} {'类型':6s} {'前3天':>10s} {'前2天':>10s} {'前1天':>10s} {'低点日':>10s}")
    print(f"  " + "-" * 60)
    
    for col in ["qd", "jqd", "sd", "jsd", "k", "dif", "rsi1"]:
        m1 = f"{col}_m1"
        m2 = f"{col}_m2"
        m3 = f"{col}_m3"
        if not all(c in sub.columns for c in [col, m1, m2, m3]):
            continue
        for label, df in [("有效", v), ("假反弹", i)]:
            vals = [df[m3].drop_nulls().mean(), df[m2].drop_nulls().mean(),
                    df[m1].drop_nulls().mean(), df[col].drop_nulls().mean()]
            print(f"  {col:8s} {label:6s} {vals[0]:10.2f} {vals[1]:10.2f} {vals[2]:10.2f} {vals[3]:10.2f}")
    
    # 因子方向差异
    print(f"\n  {'因子方向':20s} {'有效上升%':>10s} {'假反弹上升%':>12s} {'差异':>8s}")
    print(f"  " + "-" * 55)
    
    for col in ["qd_dir1", "jqd_dir1", "sd_dir1", "jsd_dir1", "k_dir1", "dif_dir1", "rsi1_dir1"]:
        if col not in sub.columns:
            continue
        v_up = (v[col].drop_nulls() == 1).mean() * 100 if len(v) > 0 else 0
        i_up = (i[col].drop_nulls() == 1).mean() * 100 if len(i) > 0 else 0
        diff = v_up - i_up
        name = col.replace("_dir1", "")
        print(f"  {name:20s} {v_up:9.1f}% {i_up:11.1f}% {diff:+7.1f}%")

# ============================================================
# Step 6: 选择最优信号组合 + 生成买点
# ============================================================
print(f"\n{'='*80}")
print("Step 6: 选择最优信号组合 + 生成买点")
print(f"{'='*80}")

# 策略：优先选n>=200且T+5WR最高的组合
best = None
for r in all_results:
    if r["n"] >= 200:
        best = r
        break

if not best:
    for r in all_results:
        if r["n"] >= 100:
            best = r
            break

if not best:
    for r in all_results:
        if r["n"] >= 50:
            best = r
            break

if best:
    print(f"  最优组合: {best['name']}")
    print(f"  n={best['n']}, T+5胜率={best['t5_wr']:.1f}%, T+5均收益={best['t5_mean']:+.2f}%")
    
    mask = best["qd_expr"] & best["dir_expr"]
    buy_points = troughs_data.filter(mask)
    
    # 每次上榜只保留首次买点
    buy_points = buy_points.sort(["symbol", "list_date", "days_after_list"]).group_by(["symbol", "list_date"]).agg([
        pl.first("trough_date").alias("buy_date"),
        pl.first("close").alias("buy_close"),
        pl.first("source"),
        pl.first("days_after_list"),
        pl.first("t3_ret"),
        pl.first("t5_ret"),
        pl.first("t10_ret"),
    ])
    buy_points = buy_points.sort(["symbol", "buy_date"]).unique(subset=["symbol", "buy_date"], keep="first")
    buy_points = buy_points.with_columns([
        pl.lit(best["name"]).alias("signal_name"),
        pl.lit(best["t5_wr"]).alias("signal_wr"),
    ])
    buy_points = buy_points.join(
        raw_all.select(["symbol", "date", "close"]).rename({"date": "list_date", "close": "list_close"}),
        on=["symbol", "list_date"], how="left"
    )
    buy_points = buy_points.with_columns(
        ((pl.col("list_close") - pl.col("buy_close")) / pl.col("list_close") * 100).alias("pullback_pct")
    )
    
    print(f"\n  买点数: {len(buy_points)} 条")
    print(f"  覆盖交易日: {buy_points['buy_date'].n_unique()} 天")
    
    t5 = buy_points["t5_ret"].drop_nulls()
    if len(t5) > 0:
        print(f"  去重后 T+5均收益: {t5.mean():+.2f}%, 胜率: {(t5>0).mean()*100:.1f}%")
    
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
                print(f"    list={row['list_date']}, buy={row['buy_date']}, close={row['buy_close']:.2f}")
                for t in [3, 5, 10]:
                    v = row.get(f"t{t}_ret")
                    if v is not None:
                        print(f"    T+{t}={v:+.2f}%")
        else:
            print(f"\n  {sym}: 未找到买点")
else:
    print("  无满足条件的信号组合")

# ============================================================
# Step 7: 实时买点逻辑 — 在所有下跌日上测试
# ============================================================
print(f"\n{'='*80}")
print("Step 7: 实时买点逻辑 — 在所有下跌日上测试")
print(f"{'='*80}")

# 实时交易中，我们不知道明天是否反弹
# 所以需要在所有下跌日（price_dir1 == -1）上测试
# 条件：上榜后5-35天 + 当日下跌 + QD位置条件 + 因子方向组合

decline_days = cs_all.filter(pl.col("price_dir1") == -1).select(["symbol", "date"]).join(
    dates_df, on="date", how="inner"
).rename({"date_row_idx": "decline_row_idx", "date": "decline_date"})

listed_declines = listed_idx.join(decline_days, on="symbol", how="inner")
listed_declines = listed_declines.with_columns(
    (pl.col("decline_row_idx") - pl.col("list_row_idx")).alias("days_after_list")
)
listed_declines = listed_declines.filter(
    (pl.col("days_after_list") >= 5) & (pl.col("days_after_list") <= 35)
)

# join因子
declines_data = listed_declines.join(
    cs_trough.rename({"date": "decline_date"}),  # 复用cs_trough（它有所有因子列）
    on=["symbol", "decline_date"], how="left"
)

print(f"  所有下跌日: {len(declines_data)} 条")

# 基线
t5_base = declines_data["t5_ret"].drop_nulls()
print(f"  基线 T+5胜率: {(t5_base>0).mean()*100:.1f}%, 均收益: {t5_base.mean():+.2f}%")

# 测试最优条件
if best:
    mask = best["qd_expr"] & best["dir_expr"]
    sub = declines_data.filter(mask)
    if len(sub) > 0:
        t5 = sub["t5_ret"].drop_nulls()
        print(f"\n  最优条件({best['name']})在所有下跌日上:")
        print(f"  n={len(sub)}, T+5胜率={(t5>0).mean()*100:.1f}%, 均收益={t5.mean():+.2f}%")

# 测试各QD位置条件
print(f"\n  --- 各QD位置条件在所有下跌日上的效果 ---")
for qd_name, qd_expr in qd_pos_conditions:
    sub = declines_data.filter(qd_expr)
    n = len(sub)
    if n < 30:
        continue
    t5 = sub["t5_ret"].drop_nulls()
    if len(t5) < 30:
        continue
    print(f"  {qd_name:30s}: n={n:6d}, T+5={(t5>0).mean()*100:.1f}%/{t5.mean():+.2f}%")

# QD位置 + 方向组合在所有下跌日上
print(f"\n  --- QD位置+方向组合在所有下跌日上（Top 15）---")
decline_results = []
for qd_name, qd_expr in qd_pos_conditions:
    for dir_name, dir_expr in dir_combos:
        mask = qd_expr & dir_expr
        try:
            sub = declines_data.filter(mask)
        except:
            continue
        n = len(sub)
        if n < 30:
            continue
        t5 = sub["t5_ret"].drop_nulls()
        if len(t5) < 30:
            continue
        t5_wr = (t5 > 0).mean() * 100
        t5_mean = t5.mean()
        decline_results.append({
            "name": f"{qd_name}+{dir_name}", "n": n,
            "t5_wr": t5_wr, "t5_mean": t5_mean,
        })

decline_results.sort(key=lambda x: -x["t5_wr"])
print(f"  {'组合':60s} {'n':>6s} {'T+5WR':>7s} {'T+5':>8s}")
print(f"  " + "-" * 85)
for r in decline_results[:15]:
    print(f"  {r['name']:60s} {r['n']:6d} {r['t5_wr']:6.1f}% {r['t5_mean']:+7.2f}%")

print("\nDone!")
