"""
分析603014 威高血净 在5月18-19日 vs 6月9-10日的因子/事件差异
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from core.path_guard import PathGuard

TARGET = "603014"

# ============================================================
# 1. 加载CS数据（列名可能是code或symbol）
# ============================================================
print("加载CS数据...")

def load_cs_for_symbol(target_date_start, target_date_end, symbol):
    """加载指定日期范围的CS数据"""
    cs_base = PathGuard.get_cs_path("daily")
    dfs = []
    
    # 遍历可能的月份
    start_y = int(target_date_start[:4])
    start_m = int(target_date_start[4:6])
    end_y = int(target_date_end[:4])
    end_m = int(target_date_end[4:6])
    
    months = []
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    
    for year, month in months:
        month_dir = cs_base / f"year={year}" / f"month={month:02d}"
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
    
    all_df = pl.concat(dfs)
    
    # 统一列名
    if "code" in all_df.columns and "symbol" not in all_df.columns:
        all_df = all_df.rename({"code": "symbol"})
    
    # 过滤
    sym_col = "symbol" if "symbol" in all_df.columns else "code"
    
    # 日期过滤
    start_str = f"{target_date_start[:4]}-{target_date_start[4:6]}-{target_date_start[6:8]}"
    end_str = f"{target_date_end[:4]}-{target_date_end[4:6]}-{target_date_end[6:8]}"
    
    result = all_df.filter(
        (pl.col(sym_col) == symbol) &
        (pl.col("date").cast(pl.Utf8) >= start_str) &
        (pl.col("date").cast(pl.Utf8) <= end_str)
    )
    
    return result.sort("date")

# 加载两个时段
cs_may = load_cs_for_symbol("20260501", "20260519", TARGET)
cs_jun = load_cs_for_symbol("20260601", "20260610", TARGET)

print(f"5月数据: {len(cs_may)} rows")
if not cs_may.is_empty():
    print(f"  日期范围: {cs_may['date'].min()} ~ {cs_may['date'].max()}")
    print(f"  列名: {cs_may.columns[:10]}...")

print(f"6月数据: {len(cs_jun)} rows")
if not cs_jun.is_empty():
    print(f"  日期范围: {cs_jun['date'].min()} ~ {cs_jun['date'].max()}")

# ============================================================
# 2. 基础因子对比
# ============================================================
print("\n" + "=" * 80)
print("基础因子对比（5月19日 vs 6月10日）")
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

# 取5月19日和6月10日的数据
may19 = cs_may.filter(pl.col("date").cast(pl.Utf8).str.contains("2026-05-19")) if not cs_may.is_empty() else pl.DataFrame()
jun10 = cs_jun.filter(pl.col("date").cast(pl.Utf8).str.contains("2026-06-10")) if not cs_jun.is_empty() else pl.DataFrame()

# 如果5月19日没数据，取最近的
if may19.is_empty() and not cs_may.is_empty():
    may19 = cs_may.tail(1)
    print(f"  5月19日无数据，使用最近日期: {may19['date'][0]}")

if jun10.is_empty() and not cs_jun.is_empty():
    jun10 = cs_jun.tail(1)
    print(f"  6月10日无数据，使用最近日期: {jun10['date'][0]}")

if not may19.is_empty() and not jun10.is_empty():
    may_row = may19.row(0, named=True)
    jun_row = jun10.row(0, named=True)
    
    print(f"\n{'因子':14s} {'5月19日':>10s} {'6月10日':>10s} {'变化':>10s} {'变化率':>10s}")
    print("-" * 60)
    
    significant_changes = []
    for col in factor_cols:
        may_val = may_row.get(col)
        jun_val = jun_row.get(col)
        if may_val is not None and jun_val is not None:
            try:
                may_f = float(may_val)
                jun_f = float(jun_val)
                diff = jun_f - may_f
                pct = (diff / abs(may_f) * 100) if may_f != 0 else float('inf')
                marker = "▲" if diff > 0 else "▼" if diff < 0 else "="
                print(f"  {col:14s} {may_f:10.4f} {jun_f:10.4f} {diff:+10.4f} {pct:+9.1f}% {marker}")
                if abs(pct) > 20:
                    significant_changes.append((col, may_f, jun_f, pct))
            except:
                pass
    
    if significant_changes:
        print(f"\n显著变化（>20%）:")
        for col, may_f, jun_f, pct in sorted(significant_changes, key=lambda x: abs(x[3]), reverse=True):
            print(f"  {col:14s}: {may_f:.4f} → {jun_f:.4f} ({pct:+.1f}%)")
else:
    print("无法对比，缺少数据")

# ============================================================
# 3. 事件宽表对比
# ============================================================
print("\n" + "=" * 80)
print("事件宽表对比")
print("=" * 80)

def load_cs_wide_for_events(target_date):
    """加载目标日期前2个月的CS数据"""
    cs_base = PathGuard.get_cs_path("daily")
    dfs = []
    
    # 加载近3个月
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
    
    # 统一列名
    if "code" in result.columns and "symbol" not in result.columns:
        result = result.rename({"code": "symbol"})
    
    return result

from trainer.genome.enhanced_event_engine import EnhancedEventEngine

for period_name, target_date in [("5月19日", "20260519"), ("6月10日", "20260610")]:
    print(f"\n--- {period_name} ---")
    
    cs_wide = load_cs_wide_for_events(target_date)
    if cs_wide.is_empty():
        print("  无CS数据")
        continue
    
    print(f"  CS数据: {len(cs_wide)} rows")
    
    # 计算事件
    event_df = EnhancedEventEngine.compute_events(cs_wide)
    
    if event_df.is_empty():
        print("  事件计算结果为空")
        continue
    
    # 统一列名
    if "code" in event_df.columns and "symbol" not in event_df.columns:
        event_df = event_df.rename({"code": "symbol"})
    
    # 过滤目标日期和股票
    date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    target_events = event_df.filter(
        (pl.col("symbol") == TARGET) &
        (pl.col("date").cast(pl.Utf8) == date_str)
    )
    
    if target_events.is_empty():
        # 尝试模糊匹配
        target_events = event_df.filter(
            (pl.col("symbol") == TARGET) &
            (pl.col("date").cast(pl.Utf8).str.contains(target_date[:8]))
        )
    
    if target_events.is_empty():
        print(f"  603014 在{date_str}无事件数据")
        continue
    
    # 找出活跃事件
    event_cols = [c for c in target_events.columns if c not in ("date", "symbol", "code")]
    active_events = {}
    for col in event_cols:
        val = target_events[col][0]
        if val is not None and val != 0 and not (isinstance(val, float) and np.isnan(val)):
            active_events[col] = val
    
    print(f"  活跃事件 ({len(active_events)}/{len(event_cols)}):")
    # 按绝对值排序
    for evt, val in sorted(active_events.items(), key=lambda x: abs(x[1]), reverse=True)[:20]:
        print(f"    {evt}: {val:.4f}")

# ============================================================
# 4. 临界事件对比
# ============================================================
print("\n" + "=" * 80)
print("临界事件对比")
print("=" * 80)

from trainer.genome.critical_event_engine import CriticalEventEngine

for period_name, target_date in [("5月19日", "20260519"), ("6月10日", "20260610")]:
    print(f"\n--- {period_name} ---")
    
    cs_wide = load_cs_wide_for_events(target_date)
    if cs_wide.is_empty():
        continue
    
    ce_df = CriticalEventEngine.compute_events(cs_wide)
    
    if ce_df.is_empty():
        print("  临界事件计算结果为空")
        continue
    
    # 统一列名
    if "code" in ce_df.columns and "symbol" not in ce_df.columns:
        ce_df = ce_df.rename({"code": "symbol"})
    
    date_str = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    target_ce = ce_df.filter(
        (pl.col("symbol") == TARGET) &
        (pl.col("date").cast(pl.Utf8) == date_str)
    )
    
    if target_ce.is_empty():
        target_ce = ce_df.filter(
            (pl.col("symbol") == TARGET) &
            (pl.col("date").cast(pl.Utf8).str.contains(target_date[:8]))
        )
    
    if target_ce.is_empty():
        print(f"  603014 在{date_str}无临界事件")
        continue
    
    print(f"  临界事件 ({len(target_ce)}):")
    for row in target_ce.iter_rows(named=True):
        evt_name = row.get("event_name", row.get("event_type", "unknown"))
        intensity = row.get("intensity", row.get("score", 0))
        print(f"    {evt_name}: intensity={intensity:.4f}")

# ============================================================
# 5. 5月18-19日 vs 6月9-10日 事件差异
# ============================================================
print("\n" + "=" * 80)
print("事件差异汇总")
print("=" * 80)

for target_date, label in [("20260518", "5月18日"), ("20260519", "5月19日"), 
                            ("20260609", "6月9日"), ("20260610", "6月10日")]:
    cs_wide = load_cs_wide_for_events(target_date)
    if cs_wide.is_empty():
        print(f"{label}: 无数据")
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
        target_events = event_df.filter(
            (pl.col("symbol") == TARGET) &
            (pl.col("date").cast(pl.Utf8).str.contains(target_date[:8]))
        )
    
    if target_events.is_empty():
        print(f"{label}: 无事件数据")
        continue
    
    # 状态事件（非零）
    event_cols = [c for c in target_events.columns if c not in ("date", "symbol", "code")]
    active = {}
    for col in event_cols:
        val = target_events[col][0]
        if val is not None and val != 0 and not (isinstance(val, float) and np.isnan(val)):
            active[col] = val
    
    # 分类
    state_events = {k: v for k, v in active.items() if not any(k.startswith(p) for p in ["rsi1_brk", "rsi2_brk", "rsi3_brk", "k_brk", "d_brk", "j_brk", "cci_brk", "adtm_brk", "bb_brk", "dif_brk", "dea_brk", "macd_brk", "qd_brk", "sd_brk", "zd_brk", "zl", "pdi_x", "qd_x", "k_x", "dif_x", "vol_x", "mavol5_x"])}
    breakout_events = {k: v for k, v in active.items() if "_brk_" in k}
    cross_events = {k: v for k, v in active.items() if "_x_" in k}
    transition_events = {k: v for k, v in active.items() if "_to_" in k}
    
    print(f"\n{label}: 状态={len(state_events)}, 突破={len(breakout_events)}, 交叉={len(cross_events)}, 转换={len(transition_events)}")
    
    # 关键事件
    key_events = {**breakout_events, **cross_events, **transition_events}
    if key_events:
        for evt, val in sorted(key_events.items(), key=lambda x: abs(x[1]), reverse=True)[:10]:
            print(f"    {evt}: {val:.4f}")

print("\nDone!")
