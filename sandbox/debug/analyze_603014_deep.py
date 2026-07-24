"""
603014 威高血净 深度临界事件分析
- 实际价格走势验证
- 全量临界事件扫描（不只看intensity>0的，也看接近触发的）
- 5日/10日收益率回溯
- 反转信号检测
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from core.path_guard import PathGuard
from trainer.genome.enhanced_event_engine import EnhancedEventEngine
from trainer.genome.critical_event_engine import CriticalEventEngine

TARGET = "603014"

# ============================================================
# 1. 实际价格走势
# ============================================================
print("=" * 80)
print("1. 实际价格走势（从通达信原始数据）")
print("=" * 80)

raw_dir = Path("/home/falltree/tdxraw/daily")
# 找603014的文件
for prefix in ["SH", "SZ", "BJ"]:
    fpath = raw_dir / f"{prefix}#{TARGET}.txt"
    if fpath.exists():
        lines = fpath.read_text(encoding="gbk").strip().split("\n")
        # 解析日期和收盘价
        print(f"\n文件: {fpath.name}")
        print(f"标题: {lines[0].strip()}")
        
        # 取5月15日-6月16日的数据
        records = []
        for line in lines[2:]:
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                d = parts[0].replace("/", "-")
                if "2026-05" in d or "2026-06" in d:
                    o, h, l, c = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    vol = int(parts[5]) if len(parts) > 5 else 0
                    records.append({"date": d, "open": o, "high": h, "low": l, "close": c, "vol": vol})
        
        print(f"\n{'日期':12s} {'开盘':>8s} {'最高':>8s} {'最低':>8s} {'收盘':>8s} {'涨跌%':>8s} {'5日收益':>8s} {'10日收益':>8s}")
        print("-" * 80)
        
        for i, r in enumerate(records):
            chg = (r["close"] - r["open"]) / r["open"] * 100 if r["open"] > 0 else 0
            
            # 5日/10日收益率
            ret5 = ""
            ret10 = ""
            if i + 5 < len(records):
                ret5_val = (records[i+5]["close"] - r["close"]) / r["close"] * 100
                ret5 = f"{ret5_val:+.2f}%"
            if i + 10 < len(records):
                ret10_val = (records[i+10]["close"] - r["close"]) / r["close"] * 100
                ret10 = f"{ret10_val:+.2f}%"
            
            marker = ""
            if "05-18" in r["date"] or "05-19" in r["date"]:
                marker = " ← 上榜日"
            elif "06-09" in r["date"] or "06-10" in r["date"]:
                marker = " ← 未上榜日"
            
            print(f"  {r['date']:12s} {r['open']:8.2f} {r['high']:8.2f} {r['low']:8.2f} {r['close']:8.2f} {chg:+7.2f}% {ret5:>8s} {ret10:>8s}{marker}")
        break

# ============================================================
# 2. 全量临界事件扫描（包括低intensity的）
# ============================================================
print("\n" + "=" * 80)
print("2. 全量临界事件扫描（5月15日-6月15日每日）")
print("=" * 80)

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

# 加载5月和6月的CS数据
cs_may = load_cs_wide("20260519")
cs_jun = load_cs_wide("20260610")

# 计算临界事件
for period_name, cs_wide in [("5月", cs_may), ("6月", cs_jun)]:
    if cs_wide.is_empty():
        continue
    
    ce_df = CriticalEventEngine.compute_events(cs_wide)
    if "code" in ce_df.columns and "symbol" not in ce_df.columns:
        ce_df = ce_df.rename({"code": "symbol"})
    
    # 过滤603014
    target_ce = ce_df.filter(pl.col("symbol") == TARGET)
    
    if target_ce.is_empty():
        print(f"\n{period_name}: 603014无临界事件")
        continue
    
    print(f"\n--- {period_name} 603014 全部临界事件 ---")
    print(f"  总事件数: {len(target_ce)}")
    
    # 按日期分组显示
    for date_val in sorted(target_ce["date"].unique().to_list()):
        day_ce = target_ce.filter(pl.col("date") == date_val)
        date_str = str(date_val)[:10]
        
        # 只显示5月15-25日和6月5-15日
        if "05" in date_str and int(date_str[8:10]) < 15:
            continue
        if "06" in date_str and int(date_str[8:10]) > 15:
            continue
        
        marker = ""
        if "05-18" in date_str or "05-19" in date_str:
            marker = " ★上榜"
        elif "06-09" in date_str or "06-10" in date_str:
            marker = " ★未上榜"
        
        print(f"\n  {date_str}{marker}:")
        for row in day_ce.iter_rows(named=True):
            evt = row.get("event_name", row.get("event_type", "?"))
            intensity = row.get("intensity", 0)
            print(f"    {evt}: intensity={intensity:.4f}")

# ============================================================
# 3. 事件宽表全量对比（5月19日 vs 6月10日，所有非零事件）
# ============================================================
print("\n" + "=" * 80)
print("3. 事件宽表全量对比（5月19日 vs 6月10日）")
print("=" * 80)

for period_name, target_date in [("5月19日", "20260519"), ("6月10日", "20260610")]:
    cs_wide = load_cs_wide(target_date)
    if cs_wide.is_empty():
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
        continue
    
    # 所有事件列
    event_cols = [c for c in target_events.columns if c not in ("date", "symbol", "code")]
    
    # 分类统计
    categories = {
        "状态事件": [],
        "突破事件": [],
        "交叉事件": [],
        "转换事件": [],
    }
    
    for col in event_cols:
        val = target_events[col][0]
        if val is None or val == 0 or (isinstance(val, float) and np.isnan(val)):
            continue
        
        if "_brk_" in col:
            categories["突破事件"].append((col, val))
        elif "_x_" in col:
            categories["交叉事件"].append((col, val))
        elif "_to_" in col:
            categories["转换事件"].append((col, val))
        else:
            categories["状态事件"].append((col, val))
    
    print(f"\n--- {period_name} ---")
    for cat_name, events in categories.items():
        if events:
            print(f"\n  {cat_name} ({len(events)}):")
            for evt, val in sorted(events, key=lambda x: abs(x[1]), reverse=True):
                print(f"    {evt}: {val:.4f}")

# ============================================================
# 4. 反转信号检测 - 超卖深度和反弹潜力
# ============================================================
print("\n" + "=" * 80)
print("4. 反转信号检测")
print("=" * 80)

# 加载CS数据
cs_may_data = load_cs_wide("20260519")
cs_jun_data = load_cs_wide("20260610")

for period_name, target_date, cs_wide in [
    ("5月19日", "20260519", cs_may_data), 
    ("6月10日", "20260610", cs_jun_data)
]:
    if cs_wide.is_empty():
        continue
    
    date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    
    # 获取603014的CS数据
    target_cs = cs_wide.filter(
        (pl.col("symbol") == TARGET) &
        (pl.col("date").cast(pl.Utf8) == date_str)
    )
    
    if target_cs.is_empty():
        continue
    
    row = target_cs.row(0, named=True)
    
    print(f"\n--- {period_name} 反转指标 ---")
    
    # 超卖深度指标
    rsi1 = row.get("rsi1", 0)
    k_val = row.get("k", 0)
    j_val = row.get("j", 0)
    cci_val = row.get("cci", 0)
    bb_val = row.get("bb", 0)
    dif_val = row.get("dif", 0)
    macd_val = row.get("macd", 0)
    adx_val = row.get("adx", 0)
    pdi_val = row.get("pdi", 0)
    mdi_val = row.get("mdi", 0)
    
    # 反转评分
    reversal_score = 0
    signals = []
    
    # RSI超卖
    if rsi1 < 30:
        reversal_score += 2
        signals.append(f"RSI超卖({rsi1:.1f}) +2")
    elif rsi1 < 40:
        reversal_score += 1
        signals.append(f"RSI偏低({rsi1:.1f}) +1")
    
    # KDJ超卖
    if k_val < 20:
        reversal_score += 2
        signals.append(f"K超卖({k_val:.1f}) +2")
    if j_val < 0:
        reversal_score += 2
        signals.append(f"J极低({j_val:.1f}) +2")
    elif j_val < 20:
        reversal_score += 1
        signals.append(f"J偏低({j_val:.1f}) +1")
    
    # CCI超卖
    if cci_val < -100:
        reversal_score += 2
        signals.append(f"CCI深度超卖({cci_val:.1f}) +2")
    elif cci_val < -50:
        reversal_score += 1
        signals.append(f"CCI偏低({cci_val:.1f}) +1")
    
    # BB位置
    if bb_val < 0.1:
        reversal_score += 2
        signals.append(f"BB极低({bb_val:.2f}) +2")
    elif bb_val < 0.2:
        reversal_score += 1
        signals.append(f"BB偏低({bb_val:.2f}) +1")
    
    # DIF/DEA底背离潜力
    if dif_val < 0 and macd_val < 0:
        reversal_score += 1
        signals.append(f"MACD空头({macd_val:.2f}) +1")
    
    # ADX趋势衰竭
    if adx_val < 25:
        reversal_score += 1
        signals.append(f"ADX趋势弱({adx_val:.1f}) +1")
    
    # PDI < MDI 但差距缩小
    if pdi_val < mdi_val:
        pdi_mdi_gap = mdi_val - pdi_val
        if pdi_mdi_gap < 10:
            reversal_score += 1
            signals.append(f"PDI接近MDI(gap={pdi_mdi_gap:.1f}) +1")
    
    print(f"  反转评分: {reversal_score}/13")
    for s in signals:
        print(f"    {s}")
    
    if reversal_score >= 8:
        print(f"  → 强反转信号！")
    elif reversal_score >= 5:
        print(f"  → 中等反转信号")
    else:
        print(f"  → 弱/无反转信号")

# ============================================================
# 5. 5月18-19日 vs 6月9-10日 逐日事件变化
# ============================================================
print("\n" + "=" * 80)
print("5. 5月15-22日 vs 6月5-12日 逐日事件变化")
print("=" * 80)

for period_name, dates in [
    ("5月15-22日", ["20260515", "20260516", "20260518", "20260519", "20260520", "20260521", "20260522"]),
    ("6月5-12日", ["20260605", "20260606", "20260609", "20260610", "20260611", "20260612"])
]:
    print(f"\n--- {period_name} ---")
    
    cs_wide = load_cs_wide(dates[0])
    if cs_wide.is_empty():
        continue
    
    event_df = EnhancedEventEngine.compute_events(cs_wide)
    if "code" in event_df.columns and "symbol" not in event_df.columns:
        event_df = event_df.rename({"code": "symbol"})
    
    ce_df = CriticalEventEngine.compute_events(cs_wide)
    if "code" in ce_df.columns and "symbol" not in ce_df.columns:
        ce_df = ce_df.rename({"code": "symbol"})
    
    for target_date in dates:
        date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
        
        # 状态事件
        target_events = event_df.filter(
            (pl.col("symbol") == TARGET) &
            (pl.col("date").cast(pl.Utf8) == date_str)
        )
        
        # 临界事件
        target_ce = ce_df.filter(
            (pl.col("symbol") == TARGET) &
            (pl.col("date").cast(pl.Utf8) == date_str)
        )
        
        if target_events.is_empty():
            print(f"\n  {date_str}: 无事件数据")
            continue
        
        # 关键事件摘要
        event_cols = [c for c in target_events.columns if c not in ("date", "symbol", "code")]
        active = {}
        for col in event_cols:
            val = target_events[col][0]
            if val is not None and val != 0 and not (isinstance(val, float) and np.isnan(val)):
                active[col] = val
        
        # 只显示关键事件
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
        if "05-18" in date_str or "05-19" in date_str:
            marker = " ★上榜"
        elif "06-09" in date_str or "06-10" in date_str:
            marker = " ★未上榜"
        
        print(f"\n  {date_str}{marker}:")
        if key_events:
            for evt, val in sorted(key_events.items(), key=lambda x: abs(x[1]), reverse=True)[:8]:
                print(f"    事件: {evt} = {val:.4f}")
        else:
            print(f"    无关键事件")
        if ce_list:
            print(f"    临界: {', '.join(ce_list)}")

# ============================================================
# 6. 检查是否有被忽略的临界事件类型
# ============================================================
print("\n" + "=" * 80)
print("6. 临界事件引擎的全部事件类型")
print("=" * 80)

# 查看CriticalEventEngine支持的所有事件类型
cs_wide = load_cs_wide("20260610")
ce_df = CriticalEventEngine.compute_events(cs_wide)
if "code" in ce_df.columns and "symbol" not in ce_df.columns:
    ce_df = ce_df.rename({"code": "symbol"})

# 全部事件类型
all_event_types = ce_df.filter(pl.col("symbol") == TARGET)["event_name"].unique().to_list() if not ce_df.is_empty() else []
print(f"  603014的全部临界事件类型: {all_event_types}")

# 全市场事件类型
all_types = ce_df["event_name"].unique().to_list() if not ce_df.is_empty() else []
print(f"  全市场临界事件类型 ({len(all_types)}): {all_types}")

# 每种事件类型的数量和平均intensity
if not ce_df.is_empty():
    type_stats = ce_df.group_by("event_name").agg([
        pl.len().alias("count"),
        pl.col("intensity").mean().alias("avg_intensity"),
        pl.col("intensity").max().alias("max_intensity"),
    ]).sort("count", descending=True)
    
    print(f"\n  事件类型统计:")
    for row in type_stats.iter_rows(named=True):
        print(f"    {row['event_name']:30s}: count={row['count']}, avg_intensity={row['avg_intensity']:.4f}, max={row['max_intensity']:.4f}")

print("\nDone!")
