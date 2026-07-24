"""
新物种实验室 — SP_PULLBACK 回调买点物种
==========================================

核心逻辑：
1. 股票池 = ACOS v2 + ACOS 2.1 历史上榜的top20股票
2. 时间线：上榜 → 回调（5-30交易日内的低点）→ 冲高（阶段高点）→ 见顶
3. 目标：在回调低点买入，抓住回调后到见顶之间的收益
4. 重点关注 QD/SD/JQD/JSD 轨迹曲线

回调买点信号假设：
- QD下降到50附近 + JQD开始上升 = 驱动力减速但加速度转正 → 即将反弹
- SD从高位回落 + JSD转正 = 速度减慢但加速度恢复 → 动量恢复
- 量能萎缩到极致 + 价格不再新低 = 卖压耗尽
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

# ACOS v2 从目录扫描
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
print(f"  ACOS v2: {len(v2_df)} records, {v2_df['date'].n_unique() if len(v2_df) > 0 else 0} dates")

acos21_listed = acos21_all.select(["symbol", "date"]).with_columns([
    pl.lit("v21").alias("source"),
    pl.col("date").str.to_date().alias("date"),  # String → Date
])
all_listed = pl.concat([acos21_listed, v2_df.select(["symbol", "date", "source"])], how="diagonal_relaxed")
# v2_df的date也需要转换
if len(v2_df) > 0 and v2_df["date"].dtype == pl.Utf8:
    v2_df = v2_df.with_columns(pl.col("date").str.to_date().alias("date"))
    all_listed = pl.concat([acos21_listed, v2_df.select(["symbol", "date", "source"])], how="diagonal_relaxed")
all_listed = all_listed.unique(subset=["symbol", "date"])
print(f"  合并后: {len(all_listed)} 条上榜记录, {all_listed['symbol'].n_unique()} 只股票")

# ============================================================
# Step 2: 加载价格数据
# ============================================================
print(f"\n{'='*80}")
print("Step 2: 加载价格数据")
print(f"{'='*80}")

print("  加载raw日线...")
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
print(f"  raw数据: {len(raw_all)} records")

all_dates = sorted(raw_all["date"].unique().to_list())
date_idx = {d: i for i, d in enumerate(all_dates)}
print(f"  交易日: {all_dates[0]} ~ {all_dates[-1]}, 共{len(all_dates)}天")

price_map = {}
for row in raw_all.iter_rows(named=True):
    price_map[(row["symbol"], row["date"])] = row["close"]
del raw_all; gc.collect()
print(f"  价格表: {len(price_map)} entries")

# ============================================================
# Step 3: 标注回调低点和后续高点
# ============================================================
# 时间线：上榜日 → 回调低点(5-30天内最低) → 冲高(回调后5-60天内最高) → 见顶
# 买入点：回调低点
# 卖出目标：冲高后的阶段高点
# ============================================================
print(f"\n{'='*80}")
print("Step 3: 标注回调低点和后续阶段高点")
print(f"{'='*80}")

listing_events = [(row["symbol"], row["date"]) for row in all_listed.iter_rows(named=True)]
print(f"  上榜事件: {len(listing_events)} 条")

pullback_records = []
skipped = 0

for idx, (sym, list_date) in enumerate(listing_events):
    list_idx = date_idx.get(list_date)
    if list_idx is None:
        skipped += 1
        continue

    list_close = price_map.get((sym, list_date))
    if not list_close or list_close <= 0:
        skipped += 1
        continue

    # 1) 找回调低点：上榜后5-30交易日内最低收盘价
    trough_close = list_close
    trough_date = None
    trough_offset = None
    
    for offset in range(1, min(31, len(all_dates) - list_idx)):
        future_idx = list_idx + offset
        if future_idx >= len(all_dates):
            break
        future_date = all_dates[future_idx]
        future_close = price_map.get((sym, future_date))
        if future_close and future_close < trough_close:
            trough_close = future_close
            trough_date = future_date
            trough_offset = offset

    if trough_date is None or trough_close >= list_close:
        # 没有回调（一直涨），跳过
        skipped += 1
        continue

    # 回调幅度
    pullback_pct = (list_close - trough_close) / list_close * 100

    # 2) 找回调低点后的阶段高点：回调低点后5-60交易日内最高收盘价
    trough_idx = date_idx.get(trough_date)
    peak_close = trough_close
    peak_date = None
    peak_offset_from_trough = None
    
    for offset in range(1, min(61, len(all_dates) - trough_idx)):
        future_idx = trough_idx + offset
        if future_idx >= len(all_dates):
            break
        future_date = all_dates[future_idx]
        future_close = price_map.get((sym, future_date))
        if future_close and future_close > peak_close:
            peak_close = future_close
            peak_date = future_date
            peak_offset_from_trough = offset

    if peak_date is None or peak_close <= trough_close:
        skipped += 1
        continue

    # 冲高幅度（从回调低点到阶段高点）
    rally_pct = (peak_close - trough_close) / trough_close * 100

    # 3) 计算收益
    # 回调低点买入 → T+5收益
    if trough_idx + 5 < len(all_dates):
        t5_date = all_dates[trough_idx + 5]
        t5_close = price_map.get((sym, t5_date))
        t5_ret = (t5_close - trough_close) / trough_close * 100 if t5_close and trough_close > 0 else None
    else:
        t5_ret = None

    # 回调低点买入 → T+10收益
    if trough_idx + 10 < len(all_dates):
        t10_date = all_dates[trough_idx + 10]
        t10_close = price_map.get((sym, t10_date))
        t10_ret = (t10_close - trough_close) / trough_close * 100 if t10_close and trough_close > 0 else None
    else:
        t10_ret = None

    # 回调低点买入 → 阶段高点收益（最大收益）
    peak_ret = rally_pct

    # 上榜日买入 → T+5收益（对比）
    if list_idx + 5 < len(all_dates):
        list_t5_date = all_dates[list_idx + 5]
        list_t5_close = price_map.get((sym, list_t5_date))
        list_t5_ret = (list_t5_close - list_close) / list_close * 100 if list_t5_close and list_close > 0 else None
    else:
        list_t5_ret = None

    pullback_records.append({
        "symbol": sym,
        "list_date": list_date,
        "list_close": list_close,
        "trough_date": trough_date,
        "trough_close": trough_close,
        "trough_offset": trough_offset,  # 上榜后多少天到回调低点
        "pullback_pct": pullback_pct,  # 回调幅度%
        "peak_date": peak_date,
        "peak_close": peak_close,
        "peak_offset_from_trough": peak_offset_from_trough,  # 回调低点后多少天到阶段高点
        "rally_pct": rally_pct,  # 冲高幅度%
        "t5_ret": t5_ret,
        "t10_ret": t10_ret,
        "peak_ret": peak_ret,  # 买到顶的最大收益
        "list_t5_ret": list_t5_ret,
    })

    if (idx + 1) % 5000 == 0:
        print(f"  已处理 {idx+1}/{len(listing_events)} ({skipped} skipped)")

print(f"  完成: {len(pullback_records)} 条回调记录 ({skipped} skipped)")

if not pullback_records:
    print("无回调记录，退出")
    sys.exit(1)

pb_df = pl.DataFrame(pullback_records)
print(f"\n  回调统计:")
print(f"    平均回调天数: {pb_df['trough_offset'].mean():.1f}")
print(f"    平均回调幅度: {pb_df['pullback_pct'].mean():.1f}%")
print(f"    平均冲高天数: {pb_df['peak_offset_from_trough'].mean():.1f}")
print(f"    平均冲高幅度: {pb_df['rally_pct'].mean():.1f}%")
print(f"    回调低点买入T+5均收益: {pb_df['t5_ret'].drop_nulls().mean():+.2f}%")
print(f"    回调低点买入T+5胜率: {(pb_df['t5_ret'].drop_nulls() > 0).mean()*100:.1f}%")
print(f"    回调低点买入T+10均收益: {pb_df['t10_ret'].drop_nulls().mean():+.2f}%")
print(f"    回调低点买入到阶段高点均收益: {pb_df['peak_ret'].mean():+.2f}%")
print(f"    上榜日买入T+5均收益: {pb_df['list_t5_ret'].drop_nulls().mean():+.2f}%")
print(f"    上榜日买入T+5胜率: {(pb_df['list_t5_ret'].drop_nulls() > 0).mean()*100:.1f}%")

# ============================================================
# Step 4: 加载CS因子数据 + 分析回调低点因子特征（内存优化版）
# ============================================================
print(f"\n{'='*80}")
print("Step 4: 加载CS因子数据 + 分析回调低点因子特征")
print(f"{'='*80}")

DXQR_FACTOR_COLS = ["qd", "sd", "zd", "jqd", "jsd", "jzd"]
OTHER_FACTOR_COLS = ["rsi1", "rsi2", "rsi3", "k", "d", "j", "cci", "macd", "dif", "dea",
                     "ub", "lb", "mb", "bb", "band_width", "adx", "pdi", "mdi",
                     "vol", "mavol5", "mavol35", "adtm",
                     "zl1", "zl2", "zl3", "zl6", "zl12"]
NEEDED_COLS = DXQR_FACTOR_COLS + OTHER_FACTOR_COLS

# 构建回调记录的DataFrame
pb_df = pl.DataFrame(pullback_records)

# 收集所有需要的(symbol, date)对：回调低点日 + 回调低点前5天
print("  收集需要的(symbol, date)对...")
needed_pairs = set()
for rec in pullback_records:
    sym = rec["symbol"]
    trough_date = rec["trough_date"]
    needed_pairs.add((sym, trough_date))
    trough_idx_val = date_idx.get(trough_date, -1)
    if trough_idx_val >= 0:
        for offset in range(-5, 0):
            idx = trough_idx_val + offset
            if 0 <= idx < len(all_dates):
                needed_pairs.add((sym, all_dates[idx]))

needed_symbols = set(s for s, _ in needed_pairs)
needed_dates = set(d for _, d in needed_pairs)
min_date = min(needed_dates)
max_date = max(needed_dates)
print(f"  需要: {len(needed_symbols)} symbols, {len(needed_dates)} dates ({min_date} ~ {max_date})")

# 只加载相关月份的CS数据
print("  加载CS因子数据（按需过滤）...")
cs_base = Path(str(PathGuard.get_cs_path("daily")))
cs_dfs = []
for month_dir in sorted(cs_base.glob("year=*/month=*")):
    for f in sorted(month_dir.glob("*.parquet")):
        try:
            df = pl.read_parquet(str(f))
            avail_cols = [c for c in NEEDED_COLS if c in df.columns]
            if not avail_cols:
                continue
            # 过滤：只保留需要的symbol和日期范围
            if "date" in df.columns and "symbol" in df.columns:
                df = df.filter(
                    (pl.col("symbol").is_in(needed_symbols)) &
                    (pl.col("date") >= min_date) &
                    (pl.col("date") <= max_date)
                )
            if len(df) > 0:
                cs_dfs.append(df.select(["symbol", "date"] + avail_cols))
        except:
            pass

if not cs_dfs:
    print("  无CS数据，退出")
    sys.exit(1)

cs_all = pl.concat(cs_dfs, how="diagonal_relaxed").unique(subset=["symbol", "date"])
del cs_dfs; gc.collect()
print(f"  CS数据（过滤后）: {len(cs_all)} records")

# 用Polars窗口函数计算因子趋势
print("  计算因子5日趋势...")
cs_all = cs_all.sort(["symbol", "date"])
# 计算每个因子5天前的值和当前值的差
for col in ["qd", "jqd", "sd", "jsd"]:
    if col in cs_all.columns:
        cs_all = cs_all.with_columns(
            pl.col(col).shift(5).over("symbol").alias(f"{col}_prev5")
        )

# Step 5: 分析回调低点日的因子特征
print(f"\n{'='*80}")
print("Step 5: 分析回调低点日的因子特征（Polars join版）")
print(f"{'='*80}")

# 将回调记录与CS因子join
# 回调低点日的因子
trough_factors = cs_all.select(
    [pl.col("symbol"), pl.col("date").alias("trough_date")] +
    [pl.col(c).alias(f"trough_{c}") for c in NEEDED_COLS if c in cs_all.columns] +
    [pl.col(f"{c}_prev5").alias(f"trough_{c}_prev5") for c in ["qd", "jqd", "sd", "jsd"] if f"{c}_prev5" in cs_all.columns]
)

pf_df = pb_df.join(trough_factors, on=["symbol", "trough_date"], how="left")
del trough_factors; gc.collect()
print(f"  join后记录: {len(pf_df)} 条")

# 计算信号 - 分两步：先创建趋势列，再创建组合信号列
# Step A: 趋势列
trend_exprs = []

if "trough_qd" in pf_df.columns and "trough_qd_prev5" in pf_df.columns:
    trend_exprs.append(
        pl.when(pl.col("trough_qd") > pl.col("trough_qd_prev5")).then(pl.lit("rising"))
          .when(pl.col("trough_qd") < pl.col("trough_qd_prev5")).then(pl.lit("falling"))
          .otherwise(None).alias("qd_trend"),
    )
else:
    trend_exprs.append(pl.lit(None).cast(pl.Utf8).alias("qd_trend"))

if "trough_jqd" in pf_df.columns and "trough_jqd_prev5" in pf_df.columns:
    trend_exprs.append(
        pl.when(pl.col("trough_jqd") > pl.col("trough_jqd_prev5")).then(pl.lit("rising"))
          .when(pl.col("trough_jqd") < pl.col("trough_jqd_prev5")).then(pl.lit("falling"))
          .otherwise(None).alias("jqd_trend"),
    )
else:
    trend_exprs.append(pl.lit(None).cast(pl.Utf8).alias("jqd_trend"))

if "trough_sd" in pf_df.columns and "trough_sd_prev5" in pf_df.columns:
    trend_exprs.append(
        pl.when(pl.col("trough_sd") > pl.col("trough_sd_prev5")).then(pl.lit("rising"))
          .when(pl.col("trough_sd") < pl.col("trough_sd_prev5")).then(pl.lit("falling"))
          .otherwise(None).alias("sd_trend"),
    )
else:
    trend_exprs.append(pl.lit(None).cast(pl.Utf8).alias("sd_trend"))

if "trough_jsd" in pf_df.columns and "trough_jsd_prev5" in pf_df.columns:
    trend_exprs.append(
        pl.when(pl.col("trough_jsd") > pl.col("trough_jsd_prev5")).then(pl.lit("rising"))
          .when(pl.col("trough_jsd") < pl.col("trough_jsd_prev5")).then(pl.lit("falling"))
          .otherwise(None).alias("jsd_trend"),
    )
else:
    trend_exprs.append(pl.lit(None).cast(pl.Utf8).alias("jsd_trend"))

pf_df = pf_df.with_columns(trend_exprs)

# Step B: 组合信号和其他信号（现在可以引用qd_trend等列）
signal_exprs = []

# 组合趋势信号
signal_exprs.extend([
    ((pl.col("qd_trend") == "falling") & (pl.col("jqd_trend") == "rising")).alias("qd_falling_jqd_rising"),
    ((pl.col("sd_trend") == "falling") & (pl.col("jsd_trend") == "rising")).alias("sd_falling_jsd_rising"),
])

# QD区间信号
if "trough_qd" in pf_df.columns:
    signal_exprs.append(
        ((pl.col("trough_qd") >= 40) & (pl.col("trough_qd") <= 60)).alias("qd_in_mid")
    )
else:
    signal_exprs.append(pl.lit(False).alias("qd_in_mid"))

# QD极低信号 (<30)
if "trough_qd" in pf_df.columns:
    signal_exprs.append(
        (pl.col("trough_qd") < 30).alias("qd_very_low")
    )
else:
    signal_exprs.append(pl.lit(False).alias("qd_very_low"))

# JQD转正信号（回调低点日JQD>0，但5天前JQD<0）
if "trough_jqd" in pf_df.columns and "trough_jqd_prev5" in pf_df.columns:
    signal_exprs.append(
        ((pl.col("trough_jqd") > 0) & (pl.col("trough_jqd_prev5") < 0)).alias("jqd_cross_zero")
    )
else:
    signal_exprs.append(pl.lit(False).alias("jqd_cross_zero"))

# RSI信号
if "trough_rsi1" in pf_df.columns:
    signal_exprs.extend([
        (pl.col("trough_rsi1") < 30).alias("rsi_oversold"),
        (pl.col("trough_rsi1") < 40).alias("rsi_near_oversold"),
    ])
else:
    signal_exprs.extend([pl.lit(False).alias("rsi_oversold"), pl.lit(False).alias("rsi_near_oversold")])

# MACD/DIF信号
if "trough_macd" in pf_df.columns:
    signal_exprs.append((pl.col("trough_macd") < 0).alias("macd_negative"))
else:
    signal_exprs.append(pl.lit(False).alias("macd_negative"))

if "trough_dif" in pf_df.columns:
    signal_exprs.append((pl.col("trough_dif") < 0).alias("dif_negative"))
else:
    signal_exprs.append(pl.lit(False).alias("dif_negative"))

# BB信号
if "trough_bb" in pf_df.columns:
    signal_exprs.append((pl.col("trough_bb") < 0).alias("bb_below"))
else:
    signal_exprs.append(pl.lit(False).alias("bb_below"))

# CCI信号
if "trough_cci" in pf_df.columns:
    signal_exprs.append((pl.col("trough_cci") < -100).alias("cci_oversold"))
else:
    signal_exprs.append(pl.lit(False).alias("cci_oversold"))

# 量缩信号
if "trough_vol" in pf_df.columns and "trough_mavol5" in pf_df.columns:
    signal_exprs.append((pl.col("trough_vol") < pl.col("trough_mavol5")).alias("vol_shrink"))
else:
    signal_exprs.append(pl.lit(False).alias("vol_shrink"))

# KDJ信号
if "trough_k" in pf_df.columns:
    signal_exprs.append((pl.col("trough_k") < 20).alias("k_oversold"))
else:
    signal_exprs.append(pl.lit(False).alias("k_oversold"))

if "trough_j" in pf_df.columns:
    signal_exprs.append((pl.col("trough_j") < 0).alias("j_oversold"))
else:
    signal_exprs.append(pl.lit(False).alias("j_oversold"))

# ADX信号
if "trough_adx" in pf_df.columns:
    signal_exprs.append((pl.col("trough_adx") < 20).alias("adx_weak"))
else:
    signal_exprs.append(pl.lit(False).alias("adx_weak"))

# ZLCC信号
if "trough_zl1" in pf_df.columns:
    signal_exprs.append((pl.col("trough_zl1") < 0).alias("zl_negative"))
else:
    signal_exprs.append(pl.lit(False).alias("zl_negative"))

pf_df = pf_df.with_columns(signal_exprs)
del cs_all; gc.collect()
print(f"  信号计算完成: {len(pf_df)} 条")

# 验证688359案例
print(f"\n  --- 验证688359三孚新科 ---")
check = pf_df.filter(
    (pl.col("symbol") == "688359") &
    (pl.col("list_date") >= pl.date(2026, 5, 18)) &
    (pl.col("list_date") <= pl.date(2026, 5, 19))
)
if len(check) > 0:
    for row in check.iter_rows(named=True):
        print(f"  symbol={row['symbol']}, list_date={row['list_date']}, trough_date={row['trough_date']}")
        print(f"  trough_close={row['trough_close']}, peak_date={row['peak_date']}, peak_close={row['peak_close']}")
        print(f"  pullback_pct={row['pullback_pct']:.1f}%, rally_pct={row['rally_pct']:.1f}%")
        if "trough_qd" in row:
            print(f"  QD={row.get('trough_qd'):.1f}, JQD={row.get('trough_jqd'):.1f}")
            print(f"  QD_prev5={row.get('trough_qd_prev5')}, JQD_prev5={row.get('trough_jqd_prev5')}")
            print(f"  qd_trend={row.get('qd_trend')}, jqd_trend={row.get('jqd_trend')}")
            print(f"  qd_falling_jqd_rising={row.get('qd_falling_jqd_rising')}")
            print(f"  qd_very_low={row.get('qd_very_low')}, jqd_cross_zero={row.get('jqd_cross_zero')}")
else:
    print("  未找到688359在20260518-19的上榜记录")

# ============================================================
# Step 6: 信号有效性分析
# ============================================================
print(f"\n{'='*80}")
print("Step 6: 信号有效性分析")
print(f"{'='*80}")

# 基准
base_t5 = pf_df["t5_ret"].drop_nulls().mean()
base_t5_wr = (pf_df["t5_ret"].drop_nulls() > 0).mean() * 100
base_peak = pf_df["peak_ret"].mean()
base_peak_wr = (pf_df["peak_ret"] > 0).mean() * 100
print(f"\n  基准（所有回调低点买入）:")
print(f"    T+5: {base_t5:+.2f}%, 胜率={base_t5_wr:.1f}%, n={len(pf_df)}")
print(f"    到顶: {base_peak:+.2f}%, 胜率={base_peak_wr:.1f}%")

# 单信号测试
signals = [
    ("qd_falling_jqd_rising", "QD↓+JQD↑"),
    ("qd_in_mid", "QD在40-60"),
    ("qd_very_low", "QD<30"),
    ("jqd_cross_zero", "JQD转正"),
    ("sd_falling_jsd_rising", "SD↓+JSD↑"),
    ("rsi_oversold", "RSI1<30"),
    ("rsi_near_oversold", "RSI1<40"),
    ("macd_negative", "MACD<0"),
    ("dif_negative", "DIF<0"),
    ("bb_below", "BB<0"),
    ("cci_oversold", "CCI<-100"),
    ("vol_shrink", "量缩"),
    ("k_oversold", "K<20"),
    ("j_oversold", "J<0"),
    ("adx_weak", "ADX<20"),
    ("zl_negative", "ZL1<0"),
]

print(f"\n  --- 单信号 T+5收益 ---")
print(f"  {'信号':20s} {'T+5均收益':>10s} {'胜率':>8s} {'样本':>8s} {'提升':>8s} {'到顶收益':>10s}")
print(f"  " + "-" * 75)

for signal_col, signal_name in signals:
    filtered = pf_df.filter(pl.col(signal_col))
    if len(filtered) < 10:
        continue
    t5 = filtered["t5_ret"].drop_nulls()
    if len(t5) < 10:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = filtered["peak_ret"].mean()
    improvement = ret - base_t5
    print(f"  {signal_name:20s} {ret:+9.2f}% {wr:6.1f}% {len(filtered):8d} {improvement:+7.2f}% {peak:+9.2f}%")

# 组合信号
combo2_signals = [
    ("qd_falling_jqd_rising", "rsi_near_oversold", "QD↓JQD↑+RSI<40"),
    ("qd_falling_jqd_rising", "vol_shrink", "QD↓JQD↑+量缩"),
    ("qd_falling_jqd_rising", "macd_negative", "QD↓JQD↑+MACD<0"),
    ("qd_falling_jqd_rising", "dif_negative", "QD↓JQD↑+DIF<0"),
    ("qd_very_low", "jqd_cross_zero", "QD<30+JQD转正"),
    ("qd_very_low", "vol_shrink", "QD<30+量缩"),
    ("qd_very_low", "rsi_near_oversold", "QD<30+RSI<40"),
    ("jqd_cross_zero", "vol_shrink", "JQD转正+量缩"),
    ("jqd_cross_zero", "rsi_near_oversold", "JQD转正+RSI<40"),
    ("qd_in_mid", "rsi_near_oversold", "QD40-60+RSI<40"),
    ("qd_in_mid", "vol_shrink", "QD40-60+量缩"),
    ("sd_falling_jsd_rising", "rsi_near_oversold", "SD↓JSD↑+RSI<40"),
    ("sd_falling_jsd_rising", "vol_shrink", "SD↓JSD↑+量缩"),
    ("rsi_near_oversold", "vol_shrink", "RSI<40+量缩"),
    ("rsi_near_oversold", "bb_below", "RSI<40+BB<0"),
    ("cci_oversold", "vol_shrink", "CCI超卖+量缩"),
    ("macd_negative", "vol_shrink", "MACD<0+量缩"),
    ("dif_negative", "vol_shrink", "DIF<0+量缩"),
    ("k_oversold", "vol_shrink", "K<20+量缩"),
    ("j_oversold", "vol_shrink", "J<0+量缩"),
    ("qd_falling_jqd_rising", "sd_falling_jsd_rising", "QD↓JQD↑+SD↓JSD↑"),
]

print(f"\n  --- 双信号组合 T+5收益 ---")
print(f"  {'组合信号':30s} {'T+5均收益':>10s} {'胜率':>8s} {'样本':>8s} {'提升':>8s} {'到顶收益':>10s}")
print(f"  " + "-" * 80)

for s1, s2, name in combo2_signals:
    filtered = pf_df.filter(pl.col(s1) & pl.col(s2))
    if len(filtered) < 10:
        continue
    t5 = filtered["t5_ret"].drop_nulls()
    if len(t5) < 10:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = filtered["peak_ret"].mean()
    improvement = ret - base_t5
    print(f"  {name:30s} {ret:+9.2f}% {wr:6.1f}% {len(filtered):8d} {improvement:+7.2f}% {peak:+9.2f}%")

# 三信号组合
combo3_signals = [
    ("qd_falling_jqd_rising", "rsi_near_oversold", "vol_shrink", "QD↓JQD↑+RSI<40+量缩"),
    ("qd_falling_jqd_rising", "macd_negative", "vol_shrink", "QD↓JQD↑+MACD<0+量缩"),
    ("qd_falling_jqd_rising", "dif_negative", "vol_shrink", "QD↓JQD↑+DIF<0+量缩"),
    ("qd_very_low", "jqd_cross_zero", "vol_shrink", "QD<30+JQD转正+量缩"),
    ("qd_very_low", "jqd_cross_zero", "rsi_near_oversold", "QD<30+JQD转正+RSI<40"),
    ("qd_in_mid", "rsi_near_oversold", "vol_shrink", "QD40-60+RSI<40+量缩"),
    ("sd_falling_jsd_rising", "rsi_near_oversold", "vol_shrink", "SD↓JSD↑+RSI<40+量缩"),
    ("rsi_near_oversold", "bb_below", "vol_shrink", "RSI<40+BB<0+量缩"),
    ("qd_falling_jqd_rising", "sd_falling_jsd_rising", "vol_shrink", "QD↓JQD↑+SD↓JSD↑+量缩"),
    ("qd_falling_jqd_rising", "sd_falling_jsd_rising", "rsi_near_oversold", "QD↓JQD↑+SD↓JSD↑+RSI<40"),
    ("jqd_cross_zero", "vol_shrink", "rsi_near_oversold", "JQD转正+量缩+RSI<40"),
]

print(f"\n  --- 三信号组合 T+5收益 ---")
print(f"  {'三信号组合':35s} {'T+5均收益':>10s} {'胜率':>8s} {'样本':>8s} {'提升':>8s} {'到顶收益':>10s}")
print(f"  " + "-" * 85)

for s1, s2, s3, name in combo3_signals:
    filtered = pf_df.filter(pl.col(s1) & pl.col(s2) & pl.col(s3))
    if len(filtered) < 5:
        continue
    t5 = filtered["t5_ret"].drop_nulls()
    if len(t5) < 5:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = filtered["peak_ret"].mean()
    improvement = ret - base_t5
    print(f"  {name:35s} {ret:+9.2f}% {wr:6.1f}% {len(filtered):8d} {improvement:+7.2f}% {peak:+9.2f}%")

# ============================================================
# Step 7: 按回调幅度分层
# ============================================================
print(f"\n{'='*80}")
print("Step 7: 按回调幅度分层分析")
print(f"{'='*80}")

pb_bins = [(0, 3), (3, 5), (5, 10), (10, 15), (15, 20), (20, 100)]
for lo, hi in pb_bins:
    sub = pf_df.filter((pl.col("pullback_pct") >= lo) & (pl.col("pullback_pct") < hi))
    if len(sub) < 5:
        continue
    t5 = sub["t5_ret"].drop_nulls()
    if len(t5) < 5:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = sub["peak_ret"].mean()
    
    # QD↓JQD↑信号效果
    sig_sub = sub.filter(pl.col("qd_falling_jqd_rising"))
    sig_t5 = sig_sub["t5_ret"].drop_nulls()
    sig_info = ""
    if len(sig_t5) >= 5:
        sig_info = f"  QD↓JQD↑: {sig_t5.mean():+.2f}%/{(sig_t5>0).mean()*100:.0f}% (n={len(sig_sub)})"
    
    print(f"  回调{lo}-{hi}%: T+5={ret:+.2f}%, 胜率={wr:.1f}%, 到顶={peak:+.2f}%, n={len(sub)}{sig_info}")

# ============================================================
# Step 8: 按回调天数分层
# ============================================================
print(f"\n{'='*80}")
print("Step 8: 按回调天数分层分析")
print(f"{'='*80}")

trough_bins = [(1, 3), (3, 5), (5, 10), (10, 15), (15, 30)]
for lo, hi in trough_bins:
    sub = pf_df.filter((pl.col("trough_offset") >= lo) & (pl.col("trough_offset") < hi))
    if len(sub) < 5:
        continue
    t5 = sub["t5_ret"].drop_nulls()
    if len(t5) < 5:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = sub["peak_ret"].mean()
    
    sig_sub = sub.filter(pl.col("qd_falling_jqd_rising"))
    sig_t5 = sig_sub["t5_ret"].drop_nulls()
    sig_info = ""
    if len(sig_t5) >= 5:
        sig_info = f"  QD↓JQD↑: {sig_t5.mean():+.2f}%/{(sig_t5>0).mean()*100:.0f}% (n={len(sig_sub)})"
    
    print(f"  回调{lo}-{hi}天: T+5={ret:+.2f}%, 胜率={wr:.1f}%, 到顶={peak:+.2f}%, n={len(sub)}{sig_info}")

# ============================================================
# Step 9: 信号排名
# ============================================================
print(f"\n{'='*80}")
print("Step 9: 最优信号排名（按T+5收益提升）")
print(f"{'='*80}")

all_signal_tests = []

for signal_col, signal_name in signals:
    filtered = pf_df.filter(pl.col(signal_col))
    t5 = filtered["t5_ret"].drop_nulls()
    if len(t5) < 20:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = filtered["peak_ret"].mean()
    improvement = ret - base_t5
    all_signal_tests.append((signal_name, ret, wr, len(filtered), improvement, peak))

for s1, s2, name in combo2_signals:
    filtered = pf_df.filter(pl.col(s1) & pl.col(s2))
    t5 = filtered["t5_ret"].drop_nulls()
    if len(t5) < 10:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = filtered["peak_ret"].mean()
    improvement = ret - base_t5
    all_signal_tests.append((name, ret, wr, len(filtered), improvement, peak))

for s1, s2, s3, name in combo3_signals:
    filtered = pf_df.filter(pl.col(s1) & pl.col(s2) & pl.col(s3))
    t5 = filtered["t5_ret"].drop_nulls()
    if len(t5) < 5:
        continue
    ret = t5.mean()
    wr = (t5 > 0).mean() * 100
    peak = filtered["peak_ret"].mean()
    improvement = ret - base_t5
    all_signal_tests.append((name, ret, wr, len(filtered), improvement, peak))

all_signal_tests.sort(key=lambda x: -x[4])

print(f"\n  {'信号':35s} {'T+5':>8s} {'胜率':>6s} {'n':>6s} {'提升':>7s} {'到顶':>8s}")
print(f"  " + "-" * 75)
for name, ret, wr, n, imp, peak in all_signal_tests[:20]:
    print(f"  {name:35s} {ret:+7.2f}% {wr:5.1f}% {n:6d} {imp:+6.2f}% {peak:+7.2f}%")

# 保存
output_path = PROJECT_ROOT / "sandbox/debug/pullback_species_lab.parquet"
PathGuard.ensure_dir(output_path.parent)
PathGuard.write_parquet(pf_df, output_path)
print(f"\n完整结果已保存: {output_path}")
print("Done!")
