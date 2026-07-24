"""
301151 冠龙节能 深度分析
- 实际价格走势
- 5月26日 vs 6月3-4日 因子/事件/临界事件全量对比
- 寻找能区分真假买点的信号组合
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from core.path_guard import PathGuard
from trainer.genome.enhanced_event_engine import EnhancedEventEngine
from trainer.genome.critical_event_engine import CriticalEventEngine

TARGET = "301151"

# ============================================================
# 1. 实际价格走势
# ============================================================
print("=" * 80)
print("1. 301151 冠龙节能 实际价格走势")
print("=" * 80)

raw_dir = Path("/home/falltree/tdxraw/daily")
for prefix in ["SH", "SZ", "BJ"]:
    fpath = raw_dir / f"{prefix}#{TARGET}.txt"
    if fpath.exists():
        content = fpath.read_bytes().decode("gbk")
        lines = content.strip().split("\n")
        print(f"标题: {lines[0].strip()}")
        
        records = []
        for line in lines[2:]:
            parts = line.strip().split("\t")
            if len(parts) >= 7:
                d = parts[0].replace("/", "-")
                if "2026-05" in d or "2026-06" in d:
                    o, h, l, c = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    vol = int(parts[5])
                    records.append({"date": d, "open": o, "high": h, "low": l, "close": c, "vol": vol})
        
        print(f"\n{'日期':12s} {'开盘':>8s} {'最高':>8s} {'最低':>8s} {'收盘':>8s} {'涨跌%':>8s} {'5日收益':>8s} {'10日收益':>8s}")
        print("-" * 80)
        
        for i, r in enumerate(records):
            chg = (r["close"] - r["open"]) / r["open"] * 100 if r["open"] > 0 else 0
            ret5 = ""
            ret10 = ""
            if i + 5 < len(records):
                ret5_val = (records[i+5]["close"] - r["close"]) / r["close"] * 100
                ret5 = f"{ret5_val:+.2f}%"
            if i + 10 < len(records):
                ret10_val = (records[i+10]["close"] - r["close"]) / r["close"] * 100
                ret10 = f"{ret10_val:+.2f}%"
            
            marker = ""
            if "05-26" in r["date"]:
                marker = " ← 上榜日"
            elif "06-03" in r["date"] or "06-04" in r["date"]:
                marker = " ← 最佳买点"
            
            print(f"  {r['date']:12s} {r['open']:8.2f} {r['high']:8.2f} {r['low']:8.2f} {r['close']:8.2f} {chg:+7.2f}% {ret5:>8s} {ret10:>8s}{marker}")
        break

# ============================================================
# 2. CS数据加载工具
# ============================================================
def load_cs_wide(target_date):
    cs_base = PathGuard.get_cs_path("daily")
    dfs = []
    y = int(target_date[:4])
    m = int(target_date[4:6])
    for offset in [-2, -1, 0]:
        mm = m + offset
        yy = y
        if mm <= 0:
            mm += 12
            yy -= 1
        month_dir = cs_base / f"year={yy}" / f"month={mm:02d}"
        if not month_dir.exists():
            continue
        for f in month_dir.glob("*.parquet"):
            try:
                df = pl.read_parquet(str(f))
                dfs.append(df)
            except:
                pass
    if not dfs:
        return pl.DataFrame()
    result = pl.concat(dfs).unique(subset=["date", "symbol"] if "symbol" in pl.concat(dfs).columns else ["date", "code"])
    if "code" in result.columns and "symbol" not in result.columns:
        result = result.rename({"code": "symbol"})
    return result

def load_cs_single(target_date, symbol):
    """加载单日CS数据"""
    cs_base = PathGuard.get_cs_path("daily")
    y, m = target_date[:4], target_date[4:6]
    month_dir = cs_base / f"year={y}" / f"month={m}"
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
    date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    return result.filter(
        (pl.col("symbol") == symbol) &
        (pl.col("date").cast(pl.Utf8) == date_str)
    )

# ============================================================
# 3. 因子对比
# ============================================================
print("\n" + "=" * 80)
print("2. 因子对比（5月26日 vs 6月3日 vs 6月4日）")
print("=" * 80)

factor_cols = [
    "ub", "lb", "mb", "bb", "band_width",
    "dif", "dea", "macd",
    "k", "d", "j",
    "rsi1", "rsi2", "rsi3",
    "pdi", "mdi", "adx",
    "cci", "adtm",
    "vol", "mavol5", "mavol35",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
]

rows = {}
for label, date in [("5月26日", "20260526"), ("6月3日", "20260603"), ("6月4日", "20260604")]:
    df = load_cs_single(date, TARGET)
    if not df.is_empty():
        rows[label] = df.row(0, named=True)
        print(f"  {label}: 有数据")
    else:
        print(f"  {label}: 无数据")

if len(rows) >= 2:
    labels = list(rows.keys())
    print(f"\n{'因子':14s}", end="")
    for l in labels:
        print(f" {l:>10s}", end="")
    if len(labels) >= 2:
        print(f" {'变化':>10s}", end="")
    print()
    print("-" * (14 + 11 * len(labels) + 11))
    
    significant = []
    for col in factor_cols:
        vals = {}
        for l in labels:
            v = rows[l].get(col)
            vals[l] = float(v) if v is not None else None
        
        if all(v is not None for v in vals.values()):
            line = f"  {col:14s}"
            for l in labels:
                line += f" {vals[l]:10.4f}"
            
            # 变化率（5月26日 vs 6月4日）
            if len(labels) >= 2:
                first, last = vals[labels[0]], vals[labels[-1]]
                if first != 0:
                    pct = (last - first) / abs(first) * 100
                    marker = "▲" if pct > 0 else "▼" if pct < 0 else "="
                    line += f" {pct:+9.1f}% {marker}"
                    if abs(pct) > 30:
                        significant.append((col, first, last, pct))
                else:
                    line += f" {'N/A':>10s}"
            print(line)
    
    if significant:
        print(f"\n显著变化（>30%）:")
        for col, first, last, pct in sorted(significant, key=lambda x: abs(x[3]), reverse=True):
            print(f"  {col:14s}: {first:.4f} → {last:.4f} ({pct:+.1f}%)")

# ============================================================
# 4. 事件宽表全量对比
# ============================================================
print("\n" + "=" * 80)
print("3. 事件宽表全量对比")
print("=" * 80)

for label, target_date in [("5月26日", "20260526"), ("6月3日", "20260603"), ("6月4日", "20260604")]:
    print(f"\n--- {label} ---")
    
    cs_wide = load_cs_wide(target_date)
    if cs_wide.is_empty():
        print("  无CS数据")
        continue
    
    event_df = EnhancedEventEngine.compute_events(cs_wide)
    if "code" in event_df.columns and "symbol" not in event_df.columns:
        event_df = event_df.rename({"code": "symbol"})
    
    date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    target_events = event_df.filter(
        (pl.col("symbol") == TARGET) &
        (pl.col("date").cast(pl.Utf8) == date_str)
    )
    
    if target_events.is_empty():
        print(f"  无事件数据")
        continue
    
    event_cols = [c for c in target_events.columns if c not in ("date", "symbol", "code")]
    
    categories = {"状态": [], "突破": [], "交叉": [], "转换": []}
    for col in event_cols:
        val = target_events[col][0]
        if val is None or val == 0 or (isinstance(val, float) and np.isnan(val)):
            continue
        if "_brk_" in col:
            categories["突破"].append((col, val))
        elif "_x_" in col:
            categories["交叉"].append((col, val))
        elif "_to_" in col:
            categories["转换"].append((col, val))
        else:
            categories["状态"].append((col, val))
    
    for cat_name, events in categories.items():
        if events:
            print(f"\n  {cat_name}事件 ({len(events)}):")
            for evt, val in sorted(events, key=lambda x: abs(x[1]), reverse=True):
                print(f"    {evt}: {val:.4f}")

# ============================================================
# 5. 临界事件全量对比
# ============================================================
print("\n" + "=" * 80)
print("4. 临界事件全量对比")
print("=" * 80)

for label, target_date in [("5月26日", "20260526"), ("6月3日", "20260603"), ("6月4日", "20260604")]:
    print(f"\n--- {label} ---")
    
    cs_wide = load_cs_wide(target_date)
    if cs_wide.is_empty():
        continue
    
    ce_df = CriticalEventEngine.compute_events(cs_wide)
    if "code" in ce_df.columns and "symbol" not in ce_df.columns:
        ce_df = ce_df.rename({"code": "symbol"})
    
    date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    target_ce = ce_df.filter(
        (pl.col("symbol") == TARGET) &
        (pl.col("date").cast(pl.Utf8) == date_str)
    )
    
    if target_ce.is_empty():
        print(f"  无临界事件")
        continue
    
    print(f"  临界事件 ({len(target_ce)}):")
    for row in target_ce.iter_rows(named=True):
        evt = row.get("event_name", row.get("event_type", "?"))
        intensity = row.get("intensity", 0)
        print(f"    {evt}: intensity={intensity:.4f}")

# ============================================================
# 6. 反转评分对比
# ============================================================
print("\n" + "=" * 80)
print("5. 反转评分对比")
print("=" * 80)

for label, target_date in [("5月26日", "20260526"), ("6月3日", "20260603"), ("6月4日", "20260604")]:
    df = load_cs_single(target_date, TARGET)
    if df.is_empty():
        print(f"\n{label}: 无数据")
        continue
    
    row = df.row(0, named=True)
    
    rsi1 = float(row.get("rsi1", 0))
    k_val = float(row.get("k", 0))
    j_val = float(row.get("j", 0))
    cci_val = float(row.get("cci", 0))
    bb_val = float(row.get("bb", 0))
    dif_val = float(row.get("dif", 0))
    macd_val = float(row.get("macd", 0))
    adx_val = float(row.get("adx", 0))
    pdi_val = float(row.get("pdi", 0))
    mdi_val = float(row.get("mdi", 0))
    close = float(row.get("close", 0))
    lb = float(row.get("lb", 0))
    ub = float(row.get("ub", 0))
    
    reversal_score = 0
    signals = []
    
    # RSI超卖
    if rsi1 < 20: reversal_score += 3; signals.append(f"RSI极超卖({rsi1:.1f}) +3")
    elif rsi1 < 30: reversal_score += 2; signals.append(f"RSI超卖({rsi1:.1f}) +2")
    elif rsi1 < 40: reversal_score += 1; signals.append(f"RSI偏低({rsi1:.1f}) +1")
    
    # KDJ超卖
    if k_val < 10: reversal_score += 3; signals.append(f"K极超卖({k_val:.1f}) +3")
    elif k_val < 20: reversal_score += 2; signals.append(f"K超卖({k_val:.1f}) +2")
    if j_val < -5: reversal_score += 3; signals.append(f"J极低({j_val:.1f}) +3")
    elif j_val < 0: reversal_score += 2; signals.append(f"J超卖({j_val:.1f}) +2")
    elif j_val < 20: reversal_score += 1; signals.append(f"J偏低({j_val:.1f}) +1")
    
    # CCI超卖
    if cci_val < -200: reversal_score += 3; signals.append(f"CCI极端超卖({cci_val:.1f}) +3")
    elif cci_val < -100: reversal_score += 2; signals.append(f"CCI深度超卖({cci_val:.1f}) +2")
    elif cci_val < -50: reversal_score += 1; signals.append(f"CCI偏低({cci_val:.1f}) +1")
    
    # BB位置
    if bb_val < 0: reversal_score += 3; signals.append(f"BB下轨外({bb_val:.2f}) +3")
    elif bb_val < 0.05: reversal_score += 2; signals.append(f"BB极低({bb_val:.2f}) +2")
    elif bb_val < 0.15: reversal_score += 1; signals.append(f"BB偏低({bb_val:.2f}) +1")
    
    # 收盘价 vs 下轨
    if close < lb:
        reversal_score += 2; signals.append(f"收盘<下轨({close:.2f}<{lb:.2f}) +2")
    
    # MACD底背离潜力
    if dif_val < 0 and macd_val < 0:
        reversal_score += 1; signals.append(f"MACD空头({macd_val:.2f}) +1")
    
    # ADX趋势衰竭
    if adx_val < 20: reversal_score += 2; signals.append(f"ADX极弱({adx_val:.1f}) +2")
    elif adx_val < 30: reversal_score += 1; signals.append(f"ADX偏弱({adx_val:.1f}) +1")
    
    print(f"\n--- {label} ---")
    print(f"  反转评分: {reversal_score}/21")
    for s in signals:
        print(f"    {s}")
    if reversal_score >= 12:
        print(f"  → ★★★ 极强反转信号！")
    elif reversal_score >= 8:
        print(f"  → ★★ 强反转信号")
    elif reversal_score >= 5:
        print(f"  → ★ 中等反转信号")
    else:
        print(f"  → 弱/无反转信号")

# ============================================================
# 7. 逐日事件变化（5月22日-6月6日）
# ============================================================
print("\n" + "=" * 80)
print("6. 逐日事件变化（5月22日-6月6日）")
print("=" * 80)

cs_wide = load_cs_wide("20260604")
if not cs_wide.is_empty():
    event_df = EnhancedEventEngine.compute_events(cs_wide)
    ce_df = CriticalEventEngine.compute_events(cs_wide)
    
    if "code" in event_df.columns and "symbol" not in event_df.columns:
        event_df = event_df.rename({"code": "symbol"})
    if "code" in ce_df.columns and "symbol" not in ce_df.columns:
        ce_df = ce_df.rename({"code": "symbol"})
    
    dates_to_check = [
        "20260522", "20260525", "20260526", "20260527", "20260528", "20260529",
        "20260602", "20260603", "20260604", "20260605", "20260606"
    ]
    
    for target_date in dates_to_check:
        date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
        
        target_events = event_df.filter(
            (pl.col("symbol") == TARGET) &
            (pl.col("date").cast(pl.Utf8) == date_str)
        )
        target_ce = ce_df.filter(
            (pl.col("symbol") == TARGET) &
            (pl.col("date").cast(pl.Utf8) == date_str)
        )
        
        if target_events.is_empty():
            continue
        
        # 关键事件
        event_cols = [c for c in target_events.columns if c not in ("date", "symbol", "code")]
        active = {}
        for col in event_cols:
            val = target_events[col][0]
            if val is not None and val != 0 and not (isinstance(val, float) and np.isnan(val)):
                active[col] = val
        
        key_types = ["_brk_", "_x_", "_to_"]
        key_events = {k: v for k, v in active.items() if any(t in k for t in key_types)}
        
        # 临界事件
        ce_list = []
        if not target_ce.is_empty():
            for row in target_ce.iter_rows(named=True):
                evt = row.get("event_name", row.get("event_type", "?"))
                intensity = row.get("intensity", 0)
                ce_list.append(f"{evt}={intensity:.2f}")
        
        marker = ""
        if "05-26" in date_str:
            marker = " ★上榜"
        elif "06-03" in date_str or "06-04" in date_str:
            marker = " ★★★最佳买点"
        
        print(f"\n  {date_str}{marker}:")
        if key_events:
            for evt, val in sorted(key_events.items(), key=lambda x: abs(x[1]), reverse=True)[:6]:
                print(f"    事件: {evt} = {val:.4f}")
        else:
            print(f"    无关键事件")
        if ce_list:
            print(f"    临界: {', '.join(ce_list)}")

# ============================================================
# 8. 横截面对比 - 6月4日全市场超卖深度排名
# ============================================================
print("\n" + "=" * 80)
print("7. 6月4日全市场超卖深度排名（301151排第几？）")
print("=" * 80)

cs_jun4 = load_cs_wide("20260604")
if not cs_jun4.is_empty():
    date_str = "2026-06-04"
    day_cs = cs_jun4.filter(pl.col("date").cast(pl.Utf8) == date_str)
    
    if not day_cs.is_empty():
        # 计算超卖深度评分
        oversold_score = (
            (pl.when(pl.col("rsi1") < 20).then(3)
             .when(pl.col("rsi1") < 30).then(2)
             .when(pl.col("rsi1") < 40).then(1).otherwise(0)).alias("rsi_score") +
            (pl.when(pl.col("k") < 10).then(3)
             .when(pl.col("k") < 20).then(2)
             .when(pl.col("k") < 30).then(1).otherwise(0)).alias("k_score") +
            (pl.when(pl.col("j") < -5).then(3)
             .when(pl.col("j") < 0).then(2)
             .when(pl.col("j") < 20).then(1).otherwise(0)).alias("j_score") +
            (pl.when(pl.col("cci") < -200).then(3)
             .when(pl.col("cci") < -100).then(2)
             .when(pl.col("cci") < -50).then(1).otherwise(0)).alias("cci_score") +
            (pl.when(pl.col("bb") < 0).then(3)
             .when(pl.col("bb") < 0.05).then(2)
             .when(pl.col("bb") < 0.15).then(1).otherwise(0)).alias("bb_score")
        )
        
        scored = day_cs.with_columns(oversold_score).with_columns(
            (pl.col("rsi_score") + pl.col("k_score") + pl.col("j_score") + 
             pl.col("cci_score") + pl.col("bb_score")).alias("oversold_total")
        ).sort("oversold_total", descending=True)
        
        # 301151的排名
        target_rank = scored.with_row_index("rank").filter(pl.col("symbol") == TARGET)
        if not target_rank.is_empty():
            rank = target_rank["rank"][0] + 1
            total = len(scored)
            score = target_rank["oversold_total"][0]
            print(f"  301151 超卖深度排名: {rank}/{total}, 评分={score}")
        
        # Top 20 超卖股
        top20 = scored.head(20)
        print(f"\n  超卖深度Top20:")
        for i, row in enumerate(top20.iter_rows(named=True)):
            sym = row.get("symbol", "?")
            rsi = row.get("rsi1", 0)
            k = row.get("k", 0)
            j = row.get("j", 0)
            cci = row.get("cci", 0)
            bb = row.get("bb", 0)
            total_score = row.get("oversold_total", 0)
            marker = " ← 301151" if sym == TARGET else ""
            print(f"    {i+1:2d}. {sym} score={total_score} rsi={rsi:.1f} k={k:.1f} j={j:.1f} cci={cci:.1f} bb={bb:.2f}{marker}")

# ============================================================
# 9. 新型组合事件探索
# ============================================================
print("\n" + "=" * 80)
print("8. 新型组合事件探索 - 多指标共振超卖反转")
print("=" * 80)

# 定义新的组合事件检测
for label, target_date in [("5月26日", "20260526"), ("6月3日", "20260603"), ("6月4日", "20260604")]:
    df = load_cs_single(target_date, TARGET)
    if df.is_empty():
        continue
    
    row = df.row(0, named=True)
    
    rsi1 = float(row.get("rsi1", 0))
    k_val = float(row.get("k", 0))
    j_val = float(row.get("j", 0))
    cci_val = float(row.get("cci", 0))
    bb_val = float(row.get("bb", 0))
    dif_val = float(row.get("dif", 0))
    macd_val = float(row.get("macd", 0))
    adx_val = float(row.get("adx", 0))
    pdi_val = float(row.get("pdi", 0))
    mdi_val = float(row.get("mdi", 0))
    close = float(row.get("close", 0))
    lb = float(row.get("lb", 0))
    ub = float(row.get("ub", 0))
    band_width = float(row.get("band_width", 0))
    
    # 新型组合事件1: 多指标同步超卖共振
    oversold_count = sum([
        rsi1 < 30,
        k_val < 20,
        j_val < 0,
        cci_val < -100,
        bb_val < 0.1,
    ])
    
    # 新型组合事件2: 价格破下轨 + 超卖
    price_below_lb = close < lb
    
    # 新型组合事件3: MACD空头减速（dif<0但macd开始收窄）
    macd_decel = dif_val < 0 and macd_val > dif_val  # macd柱比dif浅
    
    # 新型组合事件4: ADX趋势衰竭 + 超卖
    adx_exhaustion = adx_val < 25 and rsi1 < 30
    
    # 新型组合事件5: 布林带收窄后破下轨（squeeze breakout down）
    bw_pct = band_width / close * 100 if close > 0 else 0
    
    # 新型组合事件6: PDI/MDI反转（PDI从下方接近MDI）
    pdi_approaching = pdi_val < mdi_val and (mdi_val - pdi_val) < 10
    
    print(f"\n--- {label} ---")
    print(f"  超卖共振指标数: {oversold_count}/5 (RSI<30={rsi1<30}, K<20={k_val<20}, J<0={j_val<0}, CCI<-100={cci_val<-100}, BB<0.1={bb_val<0.1})")
    print(f"  价格破下轨: {price_below_lb} (close={close:.2f}, lb={lb:.2f})")
    print(f"  MACD空头减速: {macd_decel} (dif={dif_val:.4f}, macd={macd_val:.4f})")
    print(f"  ADX衰竭+超卖: {adx_exhaustion} (adx={adx_val:.1f}, rsi={rsi1:.1f})")
    print(f"  布林带宽度%: {bw_pct:.2f}%")
    print(f"  PDI接近MDI: {pdi_approaching} (pdi={pdi_val:.1f}, mdi={mdi_val:.1f}, gap={mdi_val-pdi_val:.1f})")
    
    # 综合反转信号评分
    combo_score = 0
    combo_signals = []
    
    if oversold_count >= 4:
        combo_score += 5
        combo_signals.append(f"超卖4+共振({oversold_count}/5) +5")
    elif oversold_count >= 3:
        combo_score += 3
        combo_signals.append(f"超卖3共振({oversold_count}/5) +3")
    elif oversold_count >= 2:
        combo_score += 1
        combo_signals.append(f"超卖2共振({oversold_count}/5) +1")
    
    if price_below_lb:
        combo_score += 3
        combo_signals.append(f"破下轨 +3")
    
    if macd_decel:
        combo_score += 2
        combo_signals.append(f"MACD减速 +2")
    
    if adx_exhaustion:
        combo_score += 2
        combo_signals.append(f"ADX衰竭+超卖 +2")
    
    if pdi_approaching and rsi1 < 40:
        combo_score += 2
        combo_signals.append(f"PDI接近MDI+超卖 +2")
    
    print(f"\n  综合反转评分: {combo_score}/14")
    for s in combo_signals:
        print(f"    {s}")

# ============================================================
# 10. 与603014对比 - 两个案例的共同特征
# ============================================================
print("\n" + "=" * 80)
print("9. 603014 vs 301151 两个案例的共同特征")
print("=" * 80)

print("""
  603014 威高血净:
    上榜日(5/19): 反转评分2/13, 超卖共振1/5 → 假反弹
    买点(6/10):  反转评分11/13, 超卖共振4/5 → 真反转(6/11+9.9%, 6/12+10%)
    
  301151 冠龙节能:
    上榜日(5/26): 待验证
    买点(6/3-4): 待验证
""")

print("Done!")
