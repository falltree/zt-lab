"""
SP_SELLGUARD 卖出守卫物种 v3（因子-价格背离版）
=================================================

核心思想：股价仍在上涨时，因子已出现疲态 = 顶背离早期信号
  - 不是等因子和价格都下跌才发出信号（太晚了）
  - 而是价格还在涨，但因子轨迹已经出现变化 = 提前预警

卖出事件体系：
  L1 因子-价格背离事件（价格涨+因子弱）：
    - div_qd_jqd: QD还在升但JQD已降 = 驱动力加速度衰减
    - div_qd_sd: QD还在升但SD已降 = 驱动力升但速度降
    - div_qd_jsd: QD还在升但JSD已降 = 驱动力升但速度加速度降
    - div_price_vol: 价格涨但量缩 = 量价背离
    - div_price_pdi: 价格涨但PDI角度减小 = 上升趋势动能减弱
    - div_price_adx: 价格涨但ADX降 = 趋势强度减弱
    - div_price_dif: 价格涨但DIF降 = MACD顶背离
    - div_price_rsi: 价格涨但RSI降 = RSI顶背离
    - div_price_cci: 价格涨但CCI降 = CCI顶背离
    - div_price_k: 价格涨但K降 = KDJ顶背离
    - div_price_jsd: 价格涨但JSD降 = 速度加速度背离
    - div_vol_structure: 量<量MA5 且 量MA5<量MA35 = 量能结构弱势
    - div_band_squeeze: band_width下降 + bb>0.7 = 高位波动率压缩

  L2 多因子共振事件：
    - multi_div_3: 3+个L1背离事件同时出现
    - multi_div_5: 5+个L1背离事件同时出现

  L3 高置信度组合事件：
    - combo_qd_accel: QD升+JQD降+SD降 = 驱动力还在但速度和加速度都衰减
    - combo_momentum_div: 价格涨+RSI降+CCI降 = 动量双重背离
    - combo_pvm_div: 价格涨+量缩+动量降 = 量价动量三重背离
    - combo_qd_vol_div: QD升+JQD降+量缩 = 驱动力虚高+量能不足

  准确性验证：
    - 以max(卖出收盘, T+1收盘)为参考基准
    - 过滤T+5准确率<55%的信号类型

输出：storage/predictions/sellguard/sell_signals.parquet
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import gc
import polars as pl
from pathlib import Path
from datetime import date
from core.path_guard import PathGuard

PROJECT_ROOT = Path("/home/falltree/zt-lab")

# 准确率过滤阈值
MIN_T5_ACCURACY = 0.55
MIN_SAMPLE_SIZE = 50

# ============================================================
# Step 1: 构建上榜股票池
# ============================================================
print("Step 1: 构建上榜股票池")

acos21_all = pl.read_parquet(str(PROJECT_ROOT / "storage/predictions/acos21/top20_all.parquet"))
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
                raw_dfs.append(pl.read_parquet(str(f)).select(["symbol", "date", "close"]))
            except:
                pass
raw_all = pl.concat(raw_dfs).unique(subset=["symbol", "date"])
del raw_dfs; gc.collect()
raw_all = raw_all.filter(pl.col("symbol").is_in(listed_symbols))
raw_all = raw_all.sort(["symbol", "date"])

all_dates = sorted(raw_all["date"].unique().to_list())
dates_df = pl.DataFrame({"date": all_dates}).with_row_index("date_row_idx")

FACTOR_COLS = ["qd", "jqd", "sd", "jsd", "zd", "jzd",
               "rsi1", "rsi2", "rsi3", "cci",
               "bb", "ub", "lb", "band_width", "dif", "dea", "macd",
               "k", "d", "j", "pdi", "mdi", "adx", "vol", "mavol5", "mavol35",
               "adtm", "zl1", "zl2", "zl3", "zl6", "zl12", "mb"]

cs_base = Path(str(PathGuard.get_cs_path("daily")))
cs_dfs = []
for month_dir in sorted(cs_base.glob("year=*/month=*")):
    for f in sorted(month_dir.glob("*.parquet")):
        try:
            df = pl.read_parquet(str(f))
            avail = [c for c in FACTOR_COLS + ["symbol", "date"] if c in df.columns]
            if avail:
                df = df.filter(pl.col("symbol").is_in(listed_symbols))
                if len(df) > 0:
                    cs_dfs.append(df.select(avail))
        except:
            pass

cs_all = pl.concat(cs_dfs, how="diagonal_relaxed").unique(subset=["symbol", "date"])
del cs_dfs; gc.collect()
cs_all = cs_all.sort(["symbol", "date"])
cs_all = cs_all.join(raw_all.select(["symbol", "date", "close"]), on=["symbol", "date"], how="left")

print(f"  CS数据: {len(cs_all)} 行")
print(f"  可用因子列: {[c for c in FACTOR_COLS if c in cs_all.columns]}")

# ============================================================
# Step 3: 计算因子轨迹和卖出事件（v3: 因子-价格背离）
# ============================================================
print("Step 3: 计算因子轨迹和卖出事件（因子-价格背离版）")

# 历史值
shift_cols = [c for c in FACTOR_COLS + ["close"] if c in cs_all.columns]
for col in shift_cols:
    for shift in [1, 2, 3, 5]:
        cs_all = cs_all.with_columns(
            pl.col(col).shift(shift).over("symbol").alias(f"{col}_prev{shift}")
        )

# T+1收盘价
cs_all = cs_all.with_columns(
    pl.col("close").shift(-1).over("symbol").alias("close_p1")
)
# T+N收益
for shift in [3, 5, 10]:
    cs_all = cs_all.with_columns(
        pl.col("close").shift(-shift).over("symbol").alias(f"close_p{shift}")
    )
for t in [3, 5, 10]:
    if f"close_p{t}" in cs_all.columns:
        cs_all = cs_all.with_columns(
            ((pl.col(f"close_p{t}") - pl.col("close")) / pl.col("close") * 100).alias(f"t{t}_ret")
        )

# 参考价格 = max(卖出收盘, T+1收盘)
cs_all = cs_all.with_columns(
    pl.max_horizontal(["close", "close_p1"]).alias("ref_price")
)
for t in [3, 5, 10]:
    if f"close_p{t}" in cs_all.columns and "ref_price" in cs_all.columns:
        cs_all = cs_all.with_columns(
            ((pl.col(f"close_p{t}") - pl.col("ref_price")) / pl.col("ref_price") * 100).alias(f"t{t}_ret_ref")
        )

# ---- L1: 因子-价格背离事件 ----
# 核心逻辑：价格还在涨（close > close_prev1），但因子已经出现疲态
sell_exprs = []

# 1. div_qd_jqd: QD还在升但JQD已降 = 驱动力加速度衰减
#    价格涨 + QD升 + JQD降 → 驱动力还在但加速度已转弱
if all(c in cs_all.columns for c in ["close", "close_prev1", "qd", "qd_prev1", "jqd", "jqd_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &  # 价格还在涨
            (pl.col("qd") > pl.col("qd_prev1")) &         # QD还在升
            (pl.col("jqd") < pl.col("jqd_prev1")) &       # 但JQD已降
            (pl.col("qd") > 40)                            # QD在中等以上位置
        ).alias("div_qd_jqd")
    )

# 2. div_qd_sd: QD还在升但SD已降 = 驱动力升但速度降
if all(c in cs_all.columns for c in ["close", "close_prev1", "qd", "qd_prev1", "sd", "sd_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("qd") > pl.col("qd_prev1")) &         # QD还在升
            (pl.col("sd") < pl.col("sd_prev1")) &          # 但SD已降
            (pl.col("qd") > 40)
        ).alias("div_qd_sd")
    )

# 3. div_qd_jsd: QD还在升但JSD已降 = 驱动力升但速度加速度降
if all(c in cs_all.columns for c in ["close", "close_prev1", "qd", "qd_prev1", "jsd", "jsd_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("qd") > pl.col("qd_prev1")) &
            (pl.col("jsd") < pl.col("jsd_prev1")) &
            (pl.col("qd") > 40)
        ).alias("div_qd_jsd")
    )

# 4. div_price_vol: 价格涨但量缩 = 量价背离
if all(c in cs_all.columns for c in ["close", "close_prev1", "vol", "vol_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("vol") < pl.col("vol_prev1"))
        ).alias("div_price_vol")
    )

# 5. div_price_pdi: 价格涨但PDI角度减小 = 上升趋势动能减弱
#    PDI还在升但PDI变化量在缩小（二阶导为负）
if all(c in cs_all.columns for c in ["close", "close_prev1", "pdi", "pdi_prev1", "pdi_prev2"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("pdi") > pl.col("pdi_prev1")) &       # PDI还在升
            ((pl.col("pdi") - pl.col("pdi_prev1")) < (pl.col("pdi_prev1") - pl.col("pdi_prev2")))  # 但角度减小
        ).alias("div_price_pdi")
    )

# 6. div_price_adx: 价格涨但ADX降 = 趋势强度减弱
if all(c in cs_all.columns for c in ["close", "close_prev1", "adx", "adx_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("adx") < pl.col("adx_prev1")) &
            (pl.col("adx") > 20)                           # ADX在趋势区间
        ).alias("div_price_adx")
    )

# 7. div_price_dif: 价格涨但DIF降 = MACD顶背离
if all(c in cs_all.columns for c in ["close", "close_prev1", "dif", "dif_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("dif") < pl.col("dif_prev1")) &
            (pl.col("dif") > 0)                            # DIF在零轴上方
        ).alias("div_price_dif")
    )

# 8. div_price_rsi: 价格涨但RSI降 = RSI顶背离
if all(c in cs_all.columns for c in ["close", "close_prev1", "rsi1", "rsi1_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("rsi1") < pl.col("rsi1_prev1")) &
            (pl.col("rsi1") > 50)                          # RSI在中位以上
        ).alias("div_price_rsi")
    )

# 9. div_price_cci: 价格涨但CCI降 = CCI顶背离
if all(c in cs_all.columns for c in ["close", "close_prev1", "cci", "cci_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("cci") < pl.col("cci_prev1")) &
            (pl.col("cci") > 0)                            # CCI在零轴上方
        ).alias("div_price_cci")
    )

# 10. div_price_k: 价格涨但K降 = KDJ顶背离
if all(c in cs_all.columns for c in ["close", "close_prev1", "k", "k_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("k") < pl.col("k_prev1")) &
            (pl.col("k") > 50)                             # K在中位以上
        ).alias("div_price_k")
    )

# 11. div_price_jsd: 价格涨但JSD降 = 速度加速度背离
if all(c in cs_all.columns for c in ["close", "close_prev1", "jsd", "jsd_prev1"]):
    sell_exprs.append(
        (
            (pl.col("close") > pl.col("close_prev1")) &
            (pl.col("jsd") < pl.col("jsd_prev1")) &
            (pl.col("jsd") > 0)                            # JSD在正值区间
        ).alias("div_price_jsd")
    )

# 12. div_vol_structure: 量<量MA5 且 量MA5<量MA35 = 量能结构弱势
if all(c in cs_all.columns for c in ["vol", "mavol5", "mavol35"]):
    sell_exprs.append(
        (
            (pl.col("vol") < pl.col("mavol5")) &
            (pl.col("mavol5") < pl.col("mavol35"))
        ).alias("div_vol_structure")
    )

# 13. div_band_squeeze: band_width下降 + bb>0.7 = 高位波动率压缩
if all(c in cs_all.columns for c in ["band_width", "band_width_prev1", "bb"]):
    sell_exprs.append(
        (
            (pl.col("band_width") < pl.col("band_width_prev1")) &
            (pl.col("bb") > 0.7)
        ).alias("div_band_squeeze")
    )

cs_all = cs_all.with_columns(sell_exprs)

# ---- L2: 多因子共振事件 ----
# 收集所有L1背离事件列
l1_div_cols = [c for c in cs_all.columns if c.startswith("div_") and cs_all[c].dtype == pl.Boolean]
print(f"  L1背离事件: {len(l1_div_cols)} 个")

if l1_div_cols:
    # multi_div_3: 3+个L1背离同时出现
    cs_all = cs_all.with_columns(
        (sum(pl.col(c).cast(pl.Int32) for c in l1_div_cols) >= 3).alias("multi_div_3")
    )
    # multi_div_5: 5+个L1背离同时出现
    cs_all = cs_all.with_columns(
        (sum(pl.col(c).cast(pl.Int32) for c in l1_div_cols) >= 5).alias("multi_div_5")
    )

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

candidates = candidates.join(
    raw_all.select(["symbol", "date", "close"]).rename({"date": "sell_date", "close": "sell_close"}),
    on=["symbol", "sell_date"], how="inner"
).join(
    raw_all.select(["symbol", "date", "close"]).rename({"date": "list_date", "close": "list_close"}),
    on=["symbol", "list_date"], how="inner"
)

# join卖出事件和因子
sell_event_cols = [c for c in cs_all.columns if c.startswith("div_") or c.startswith("multi_")]
factor_cols_to_join = ["qd", "jqd", "sd", "jsd", "cci", "bb", "k", "d", "j", "dif", "vol", "mavol5", "mavol35", "rsi1", "pdi", "adx"]
ret_cols = ["t3_ret", "t5_ret", "t10_ret", "t3_ret_ref", "t5_ret_ref", "t10_ret_ref", "close_p1"]
join_cols = ["symbol", "date"] + sell_event_cols + factor_cols_to_join + ret_cols
join_cols = [c for c in join_cols if c in cs_all.columns]
cs_select = cs_all.select(join_cols)

candidates = candidates.join(
    cs_select,
    left_on=["symbol", "sell_date"],
    right_on=["symbol", "date"],
    how="left"
)

# 计算涨幅
candidates = candidates.with_columns(
    ((pl.col("sell_close") - pl.col("list_close")) / pl.col("list_close") * 100).alias("gain_pct")
)

print(f"  卖出候选: {len(candidates)} 条")

# ============================================================
# Step 5: 物种定义和触发
# ============================================================
print("Step 5: 物种定义和触发")

# 卖出物种定义：3个差异化物种，适应不同市场风格
SPECIES_DEFS = {
    "SP_SELL_ACCEL": {
        "name": "加速度衰减",
        "desc": "QD还在升但加速度已衰减，趋势减速前兆",
        "style": "强势趋势减速",
        # Genome: DXQR加速度因子背离事件
        "genome": ["div_qd_jqd", "div_qd_sd", "div_qd_jsd"],
        # 触发条件：2+ genome事件 OR combo_qd_accel OR combo_qd_jsd_sd
        "trigger_genome_min": 2,
        "trigger_combos": ["combo_qd_accel", "combo_qd_jsd_sd"],
    },
    "SP_SELL_VOLUME": {
        "name": "量价背离",
        "desc": "价格涨但量缩+趋势结构弱，上涨不可持续",
        "style": "投机行情衰竭",
        # Genome: 量价背离+趋势结构事件
        "genome": ["div_price_vol", "div_vol_structure", "div_price_adx", "div_band_squeeze"],
        # 触发条件：div_price_vol + 1+ other genome OR combo_qd_vol_div
        "trigger_core": "div_price_vol",
        "trigger_combos": ["combo_qd_vol_div"],
    },
    "SP_SELL_DIVERGE": {
        "name": "多因子共振",
        "desc": "3+因子同时与价格背离，市场共识转弱",
        "style": "多因子共振高置信",
        # Genome: 多因子共振事件
        "genome": ["multi_div_3", "multi_div_5"],
        # 触发条件：multi_div_3
        "trigger_core": "multi_div_3",
    },
}

# L3 Combo定义（保留用于物种触发）
COMBO_DEFS = {
    "combo_qd_accel": ("QD升+JQD降+SD降", ["div_qd_jqd", "div_qd_sd"]),
    "combo_qd_vol_div": ("QD升+JQD降+量缩", ["div_qd_jqd", "div_price_vol"]),
    "combo_qd_jsd_sd": ("QD升+JSD降+SD降", ["div_qd_jsd", "div_qd_sd"]),
}

# 检测combo信号
combo_exprs = []
for combo_id, (combo_name, events) in COMBO_DEFS.items():
    if all(e in candidates.columns for e in events):
        combo_exprs.append(
            (pl.all_horizontal([pl.col(e) == True for e in events])).alias(combo_id)
        )

if combo_exprs:
    candidates = candidates.with_columns(combo_exprs)

# 为每个物种计算触发条件
species_records = []

for sp_id, sp_def in SPECIES_DEFS.items():
    print(f"  计算物种: {sp_id} ({sp_def['name']})")

    genome = [g for g in sp_def["genome"] if g in candidates.columns]
    combos = [c for c in sp_def.get("trigger_combos", []) if c in candidates.columns]

    # 构建触发条件
    conditions = []

    # 条件1: genome_min（N+个genome事件同时触发）
    if "trigger_genome_min" in sp_def and genome:
        min_count = sp_def["trigger_genome_min"]
        if len(genome) >= min_count:
            conditions.append(
                sum(pl.col(g).cast(pl.Int32) for g in genome) >= min_count
            )

    # 条件2: core + 1+ other genome
    if "trigger_core" in sp_def:
        core = sp_def["trigger_core"]
        if core in candidates.columns:
            other_genome = [g for g in genome if g != core]
            if other_genome:
                conditions.append(
                    (pl.col(core) == True) & (sum(pl.col(g).cast(pl.Int32) for g in other_genome) >= 1)
                )
            else:
                conditions.append(pl.col(core) == True)

    # 条件3: combo事件
    for combo in combos:
        conditions.append(pl.col(combo) == True)

    if not conditions:
        print(f"    跳过（无可用条件）")
        continue

    # 任一条件满足即触发
    trigger_expr = conditions[0]
    for cond in conditions[1:]:
        trigger_expr = trigger_expr | cond

    triggered = candidates.filter(trigger_expr)
    n_triggered = triggered.height
    print(f"    触发: {n_triggered} 条")

    if n_triggered == 0:
        continue

    # 收集每条触发的具体事件详情
    for row in triggered.iter_rows(named=True):
        # 收集触发的genome事件名称
        triggered_events = []
        name_map_all = {
            "div_qd_jqd": "QD升+JQD降", "div_qd_sd": "QD升+SD降", "div_qd_jsd": "QD升+JSD降",
            "div_price_vol": "价格涨+量缩", "div_vol_structure": "量能结构弱势",
            "div_price_adx": "价格涨+ADX降", "div_band_squeeze": "高位波动率压缩",
            "multi_div_3": "3+因子背离", "multi_div_5": "5+因子背离",
        }
        for g in genome:
            if row.get(g) == True:
                triggered_events.append(name_map_all.get(g, g))

        # 收集触发的combo事件
        for c in combos:
            if row.get(c) == True:
                triggered_events.append(COMBO_DEFS.get(c, (c, []))[0])

        species_records.append({
            "symbol": row["symbol"],
            "sell_date": row["sell_date"],
            "sell_close": row.get("sell_close"),
            "list_date": row["list_date"],
            "list_close": row.get("list_close"),
            "source": row.get("source", ""),
            "days_after_list": row.get("offset"),
            "gain_pct": row.get("gain_pct"),
            "species_id": sp_id,
            "species_name": sp_def["name"],
            "species_style": sp_def["style"],
            "signal_detail": "+".join(triggered_events),
            "n_events": len(triggered_events),
            "t3_ret": row.get("t3_ret"),
            "t5_ret": row.get("t5_ret"),
            "t10_ret": row.get("t10_ret"),
            "t3_ret_ref": row.get("t3_ret_ref"),
            "t5_ret_ref": row.get("t5_ret_ref"),
            "t10_ret_ref": row.get("t10_ret_ref"),
            "close_p1": row.get("close_p1"),
        })

if not species_records:
    print("  无物种触发信号！")
    sys.exit(0)

sell_df = pl.DataFrame(species_records)

# 去重：同一股票同一天同一物种只保留一条（保留n_events最多的）
sell_df = sell_df.sort(["symbol", "sell_date", "species_id", "n_events"]).unique(
    subset=["symbol", "sell_date", "species_id"], keep="last"
)

# 加载股票名称
from engines.universe.symbol_name_map import SymbolNameMap
name_map = SymbolNameMap.get_name_map()
sell_df = sell_df.with_columns(
    pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
)

# 排序
sell_df = sell_df.sort(["sell_date", "symbol", "species_id"])

print(f"  物种信号总数（过滤前）: {len(sell_df)}")

# ============================================================
# Step 6: 物种准确性验证和过滤
# ============================================================
print("\nStep 6: 物种准确性验证和过滤")

# 计算每个物种的准确率
species_accuracy = {}
for sp_id in sell_df["species_id"].unique().to_list():
    sub = sell_df.filter(pl.col("species_id") == sp_id)
    sp_name = sub["species_name"][0]
    n = sub.height

    # 使用ref_price基准的准确率
    t5_ref_valid = sub.filter(pl.col("t5_ret_ref").is_not_null())
    if t5_ref_valid.height >= MIN_SAMPLE_SIZE:
        t5_ref_acc = t5_ref_valid.filter(pl.col("t5_ret_ref") < 0).height / t5_ref_valid.height
    else:
        t5_valid = sub.filter(pl.col("t5_ret").is_not_null())
        t5_ref_acc = t5_valid.filter(pl.col("t5_ret") < 0).height / max(t5_valid.height, 1)

    t3_ref_valid = sub.filter(pl.col("t3_ret_ref").is_not_null())
    t3_ref_acc = t3_ref_valid.filter(pl.col("t3_ret_ref") < 0).height / max(t3_ref_valid.height, 1)

    t10_ref_valid = sub.filter(pl.col("t10_ret_ref").is_not_null())
    t10_ref_acc = t10_ref_valid.filter(pl.col("t10_ret_ref") < 0).height / max(t10_ref_valid.height, 1)

    all_valid = sub.filter(
        pl.col("t3_ret_ref").is_not_null() & pl.col("t5_ret_ref").is_not_null() & pl.col("t10_ret_ref").is_not_null()
    )
    all_neg = all_valid.filter(
        (pl.col("t3_ret_ref") < 0) & (pl.col("t5_ret_ref") < 0) & (pl.col("t10_ret_ref") < 0)
    )
    all_neg_acc = all_neg.height / max(all_valid.height, 1)

    species_accuracy[sp_id] = {
        "name": sp_name, "n": n,
        "t3_acc": t3_ref_acc, "t5_acc": t5_ref_acc, "t10_acc": t10_ref_acc,
        "all_neg_acc": all_neg_acc,
        "t5_valid_n": t5_ref_valid.height,
    }

# 打印准确率
print(f"\n  物种准确率（参考基准=max(卖出收盘,T+1收盘)）:")
print(f"  {'物种':<25} {'数量':>7} {'T+3':>7} {'T+5':>7} {'T+10':>7} {'全负':>7} {'通过':>4}")
print(f"  {'-'*70}")

passed_species = set()
for sp_id, acc in sorted(species_accuracy.items(), key=lambda x: -x[1]["t5_acc"]):
    passed = acc["t5_acc"] >= MIN_T5_ACCURACY and acc["t5_valid_n"] >= MIN_SAMPLE_SIZE
    if passed:
        passed_species.add(sp_id)
    mark = "✓" if passed else "✗"
    print(f"  {acc['name']:<25} {acc['n']:>7} {acc['t3_acc']:>6.1%} {acc['t5_acc']:>6.1%} {acc['t10_acc']:>6.1%} {acc['all_neg_acc']:>6.1%} {mark:>4}")

# 过滤
before_count = len(sell_df)
sell_df = sell_df.filter(pl.col("species_id").is_in(passed_species))
after_count = len(sell_df)
print(f"\n  准确率过滤: {before_count} → {after_count} 条")

# 物种间重叠分析
print(f"\n  物种间重叠分析:")
for sp1 in passed_species:
    for sp2 in passed_species:
        if sp1 >= sp2:
            continue
        days1 = set(sell_df.filter(pl.col("species_id") == sp1).select(["symbol", "sell_date"]).unique().iter_rows())
        days2 = set(sell_df.filter(pl.col("species_id") == sp2).select(["symbol", "sell_date"]).unique().iter_rows())
        overlap = len(days1 & days2)
        print(f"    {sp1} ∩ {sp2}: {overlap} 股日重叠")

# ============================================================
# Step 7: 保存
# ============================================================
print("\nStep 7: 保存卖出信号")

output_dir = PROJECT_ROOT / "storage" / "predictions" / "sellguard"
PathGuard.ensure_dir(output_dir)
output_path = str(output_dir / "sell_signals.parquet")

output_cols = ["symbol", "name", "sell_date", "sell_close", "list_date", "list_close",
               "source", "days_after_list", "gain_pct",
               "species_id", "species_name", "species_style", "signal_detail", "n_events",
               "t3_ret", "t5_ret", "t10_ret"]
output_cols = [c for c in output_cols if c in sell_df.columns]
sell_df.select(output_cols).write_parquet(output_path)

print(f"  保存至: {output_path}")
print(f"  总记录: {len(sell_df)} 条")
print(f"  涉及股票: {sell_df['symbol'].n_unique()} 只")
print(f"  涉及日期: {sell_df['sell_date'].n_unique()} 天")

# 物种统计
for sp_id in sorted(passed_species):
    sub = sell_df.filter(pl.col("species_id") == sp_id)
    sp_name = sub["species_name"][0]
    n_unique = sub.unique(subset=["symbol", "sell_date"]).height
    print(f"  {sp_id} ({sp_name}): {len(sub)} 条信号, {n_unique} 个股日")

# ============================================================
# Step 8: 最近5个交易日信号预览
# ============================================================
print("\nStep 8: 最近5个交易日信号预览")

latest_dates = sorted(sell_df["sell_date"].unique().to_list())[-5:]
for d in latest_dates:
    day_signals = sell_df.filter(pl.col("sell_date") == d)
    print(f"\n  {d}: 总={len(day_signals)}")
    for sp_id in sorted(day_signals["species_id"].unique().to_list()):
        sp_sub = day_signals.filter(pl.col("species_id") == sp_id)
        sp_name = sp_sub["species_name"][0]
        print(f"    [{sp_id}] {sp_name}: {len(sp_sub)} 条")
        for row in sp_sub.head(5).iter_rows(named=True):
            t5 = row.get('t5_ret')
            t5_str = f" T+5={t5:+.1f}%" if t5 is not None else ""
            print(f"      {row['symbol']} {row['name']} {row['signal_detail']} 涨幅={row['gain_pct']:+.1f}%{t5_str}")

print("\n完成！")
