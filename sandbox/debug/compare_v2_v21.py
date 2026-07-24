"""
ACOS v2 vs ACOS 2.1 实际收益对比
2026年4-6月每个交易日的Top20实际T+5收益
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import numpy as np
from pathlib import Path
from datetime import date, timedelta
from core.path_guard import PathGuard

# ============================================================
# 1. 加载价格数据
# ============================================================
print("加载价格数据...")
raw_base = PathGuard.get_raw_path("daily")
raw_dfs = []
for month_dir in sorted(raw_base.glob("year=2026/month=*")):
    for f in month_dir.glob("*.parquet"):
        try:
            df = pl.read_parquet(str(f))
            raw_dfs.append(df.select(["symbol", "date", "close"]))
        except:
            pass

raw_all = pl.concat(raw_dfs).unique(subset=["date", "symbol"])
print(f"  Raw: {len(raw_all)} rows")

# 交易日列表
trading_days = sorted(raw_all["date"].unique().to_list())
trading_days = [d for d in trading_days if d >= date(2026, 4, 1)]
print(f"  交易日: {trading_days[0]} ~ {trading_days[-1]}, 共{len(trading_days)}天")

# ============================================================
# 2. 加载两套系统的Top20
# ============================================================

PRED_DIR = Path("/home/falltree/zt-lab/storage/predictions")

def load_top20(source, target_date):
    """加载指定日期和source的top20"""
    date_str = str(target_date).replace("-", "")
    if source == "civilization":
        fpath = PRED_DIR / "civilization" / date_str / "top20.parquet"
    else:
        fpath = PRED_DIR / "acos21" / date_str / "top20.parquet"
    
    if not fpath.exists():
        return None
    
    try:
        df = pl.read_parquet(str(fpath))
        # 统一列名
        if "code" in df.columns and "symbol" not in df.columns:
            df = df.rename({"code": "symbol"})
        return df
    except:
        return None

def get_available_dates(source):
    """获取有数据的日期列表"""
    base = PRED_DIR / source
    dates = []
    if not base.exists():
        return dates
    for d in sorted(base.iterdir()):
        if d.is_dir() and (d / "top20.parquet").exists():
            try:
                dates.append(date(int(d.name[:4]), int(d.name[4:6]), int(d.name[6:8])))
            except:
                pass
    return dates

# 获取两套系统的可用日期
civ_dates = get_available_dates("civilization")
acos21_dates = get_available_dates("acos21")

print(f"\n  ACOS v2 (civilization) 可用日期: {len(civ_dates)}")
if civ_dates:
    print(f"    {civ_dates[0]} ~ {civ_dates[-1]}")

print(f"  ACOS 2.1 (acos21) 可用日期: {len(acos21_dates)}")
if acos21_dates:
    print(f"    {acos21_dates[0]} ~ {acos21_dates[-1]}")

# ============================================================
# 3. 计算实际T+5收益
# ============================================================

print("\n" + "=" * 80)
print("实际T+5收益对比")
print("=" * 80)

results = []

for source, dates, label in [
    ("civilization", civ_dates, "ACOS v2"),
    ("acos21", acos21_dates, "ACOS 2.1"),
]:
    for d in dates:
        if d < date(2026, 4, 1):
            continue
        
        top20 = load_top20(source, d)
        if top20 is None:
            continue
        
        symbols = top20["symbol"].to_list()
        
        # 当前价格
        cur_prices = raw_all.filter(pl.col("date") == d)
        if cur_prices.is_empty():
            continue
        cur_map = dict(zip(cur_prices["symbol"].to_list(), cur_prices["close"].to_list()))
        
        # T+5价格
        day_idx = trading_days.index(d) if d in trading_days else -1
        if day_idx < 0 or day_idx + 5 >= len(trading_days):
            continue
        
        future_day = trading_days[day_idx + 5]
        fut_prices = raw_all.filter(pl.col("date") == future_day)
        if fut_prices.is_empty():
            continue
        fut_map = dict(zip(fut_prices["symbol"].to_list(), fut_prices["close"].to_list()))
        
        # 计算收益
        returns = []
        for sym in symbols:
            cur = cur_map.get(sym)
            fut = fut_map.get(sym)
            if cur and fut and cur > 0:
                returns.append((fut - cur) / cur * 100)
        
        if returns:
            results.append({
                "date": str(d),
                "source": label,
                "mean_ret": float(np.mean(returns)),
                "median_ret": float(np.median(returns)),
                "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                "max_ret": float(max(returns)),
                "min_ret": float(min(returns)),
                "n": len(returns),
            })

if not results:
    print("无结果")
    sys.exit(1)

all_df = pl.DataFrame(results)

# ============================================================
# 4. 汇总统计
# ============================================================

print(f"\n{'系统':12s} {'均收益':>10s} {'中位收益':>10s} {'胜率':>8s} {'最大均收益':>10s} {'最小均收益':>10s} {'样本数':>8s}")
print("-" * 75)

for source in ["ACOS v2", "ACOS 2.1"]:
    s_df = all_df.filter(pl.col("source") == source)
    if s_df.is_empty():
        continue
    print(f"  {source:12s} {s_df['mean_ret'].mean():+9.2f}% {s_df['median_ret'].mean():+9.2f}% {s_df['win_rate'].mean():7.1f}% {s_df['mean_ret'].max():+9.2f}% {s_df['mean_ret'].min():+9.2f}% {len(s_df):8d}")

# ============================================================
# 5. 逐日对比
# ============================================================

print("\n" + "=" * 80)
print("逐日对比")
print("=" * 80)

# 找到两套系统都有数据的日期
common_dates = set(d.strftime("%Y-%m-%d") if isinstance(d, date) else str(d) for d in civ_dates) & \
               set(d.strftime("%Y-%m-%d") if isinstance(d, date) else str(d) for d in acos21_dates)
common_dates = sorted([d for d in common_dates if d >= "2026-04-01"])

print(f"\n{'日期':12s} {'v2收益':>10s} {'v2胜率':>8s} {'2.1收益':>10s} {'2.1胜率':>8s} {'差异':>10s}")
print("-" * 65)

v2_wins = 0
a21_wins = 0
ties = 0

for d_str in common_dates:
    v2_row = all_df.filter((pl.col("source") == "ACOS v2") & (pl.col("date") == d_str))
    a21_row = all_df.filter((pl.col("source") == "ACOS 2.1") & (pl.col("date") == d_str))
    
    if v2_row.is_empty() or a21_row.is_empty():
        continue
    
    v2_ret = v2_row["mean_ret"][0]
    v2_wr = v2_row["win_rate"][0]
    a21_ret = a21_row["mean_ret"][0]
    a21_wr = a21_row["win_rate"][0]
    diff = v2_ret - a21_ret
    
    marker = ""
    if diff > 0:
        v2_wins += 1
        marker = " ← v2胜"
    elif diff < 0:
        a21_wins += 1
        marker = " ← 2.1胜"
    else:
        ties += 1
    
    print(f"  {d_str:12s} {v2_ret:+9.2f}% {v2_wr:6.1f}% {a21_ret:+9.2f}% {a21_wr:6.1f}% {diff:+9.2f}%{marker}")

print(f"\n  v2胜: {v2_wins}, 2.1胜: {a21_wins}, 平: {ties}")

# ============================================================
# 6. 分月统计
# ============================================================

print("\n" + "=" * 80)
print("分月统计")
print("=" * 80)

for month in ["2026-04", "2026-05", "2026-06"]:
    print(f"\n--- {month} ---")
    for source in ["ACOS v2", "ACOS 2.1"]:
        s_df = all_df.filter(
            (pl.col("source") == source) & 
            (pl.col("date").str.starts_with(month))
        )
        if s_df.is_empty():
            continue
        print(f"  {source:12s}: 均收益={s_df['mean_ret'].mean():+.2f}%, 胜率={s_df['win_rate'].mean():.1f}%, 样本={len(s_df)}")

# ============================================================
# 7. T+3/T+10也看一下
# ============================================================

print("\n" + "=" * 80)
print("不同持有期对比")
print("=" * 80)

for horizon in [3, 5, 10]:
    h_results = []
    
    for source, dates, label in [
        ("civilization", civ_dates, "ACOS v2"),
        ("acos21", acos21_dates, "ACOS 2.1"),
    ]:
        for d in dates:
            if d < date(2026, 4, 1):
                continue
            
            top20 = load_top20(source, d)
            if top20 is None:
                continue
            
            symbols = top20["symbol"].to_list()
            
            cur_prices = raw_all.filter(pl.col("date") == d)
            if cur_prices.is_empty():
                continue
            cur_map = dict(zip(cur_prices["symbol"].to_list(), cur_prices["close"].to_list()))
            
            day_idx = trading_days.index(d) if d in trading_days else -1
            if day_idx < 0 or day_idx + horizon >= len(trading_days):
                continue
            
            future_day = trading_days[day_idx + horizon]
            fut_prices = raw_all.filter(pl.col("date") == future_day)
            if fut_prices.is_empty():
                continue
            fut_map = dict(zip(fut_prices["symbol"].to_list(), fut_prices["close"].to_list()))
            
            returns = []
            for sym in symbols:
                cur = cur_map.get(sym)
                fut = fut_map.get(sym)
                if cur and fut and cur > 0:
                    returns.append((fut - cur) / cur * 100)
            
            if returns:
                h_results.append({
                    "source": label,
                    "mean_ret": float(np.mean(returns)),
                    "win_rate": float(sum(1 for r in returns if r > 0) / len(returns) * 100),
                })
    
    if h_results:
        h_df = pl.DataFrame(h_results)
        print(f"\n--- T+{horizon} ---")
        for source in ["ACOS v2", "ACOS 2.1"]:
            s_df = h_df.filter(pl.col("source") == source)
            if s_df.is_empty():
                continue
            print(f"  {source:12s}: 均收益={s_df['mean_ret'].mean():+.2f}%, 胜率={s_df['win_rate'].mean():.1f}%")

print("\nDone!")
