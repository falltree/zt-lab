"""
修复ACOS v2 top20的上榜天数
从civilization/子目录的历史top20重新计算consecutive_days/total_days/is_new
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path("/home/falltree/zt-lab")
CIV_DIR = PROJECT_ROOT / "storage" / "predictions" / "civilization"

# 需要修复的日期
FIX_DATES = ["20260611", "20260612", "20260615"]

def get_recent_civilization_top20(target_date: str, n=20):
    """从civilization/子目录获取近N个交易日的历史top20"""
    date_dirs = sorted([
        d.name for d in CIV_DIR.iterdir()
        if d.is_dir() and d.name.startswith("20") and len(d.name) == 8 and d.name.isdigit()
        and d.name < target_date
    ], reverse=True)
    
    recent = []  # [(date_str, set(symbols))]
    checked = 0
    for dd in date_dirs:
        pred_path = CIV_DIR / dd / "top20.parquet"
        if pred_path.exists():
            try:
                df = pl.read_parquet(str(pred_path))
                if "symbol" in df.columns:
                    recent.append((dd, set(df["symbol"].to_list())))
            except:
                pass
            checked += 1
            if checked >= n:
                break
    return recent

def compute_streak_stats(current_symbols: set, recent_list: list):
    """计算上榜统计"""
    symbol_appear_days = Counter()
    symbol_consecutive = {}
    
    for sym in current_symbols:
        total = 0
        for _, syms in recent_list:
            if sym in syms:
                total += 1
        symbol_appear_days[sym] = total
        
        consecutive = 0
        for _, syms in recent_list:
            if sym in syms:
                consecutive += 1
            else:
                break
        symbol_consecutive[sym] = consecutive
    
    return symbol_appear_days, symbol_consecutive

# 修复每个日期
for target_date in FIX_DATES:
    top20_path = CIV_DIR / target_date / "top20.parquet"
    if not top20_path.exists():
        print(f"{target_date}: top20.parquet not found, skipping")
        continue
    
    df = pl.read_parquet(str(top20_path))
    current_symbols = set(df["symbol"].to_list())
    
    # 获取历史
    recent = get_recent_civilization_top20(target_date)
    print(f"\n{target_date}: {len(recent)} recent trading days found")
    
    # 计算统计
    appear_days, consecutive = compute_streak_stats(current_symbols, recent)
    
    # 更新DataFrame
    new_consecutive = []
    new_total = []
    new_is_new = []
    for sym in df["symbol"].to_list():
        total = appear_days.get(sym, 0)
        consec = consecutive.get(sym, 0)
        is_new = (total == 0)
        new_consecutive.append(consec + 1)  # 含当天
        new_total.append(total + 1)  # 含当天
        new_is_new.append(is_new)
    
    df = df.with_columns([
        pl.Series("consecutive_days", new_consecutive),
        pl.Series("total_days", new_total),
        pl.Series("is_new", new_is_new),
    ])
    
    df.write_parquet(str(top20_path))
    
    # 显示结果
    print(f"  Updated {target_date}:")
    for row in df.iter_rows(named=True):
        sym = row["symbol"]
        name = row.get("name", "")
        consec = row["consecutive_days"]
        total = row["total_days"]
        is_new = row["is_new"]
        status = "NEW" if is_new else f"{consec}/{total}"
        print(f"    {row['rank']:2d}. {sym} {name:8s} {status}")

print("\nDone!")
