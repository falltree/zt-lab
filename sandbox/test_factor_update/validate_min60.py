import sys
import os
sys.path.insert(0, '/home/falltree/zt-lab')

import glob
import polars as pl
from core.path_guard import PathGuard

print(f"📊 验证60分钟raw数据准确性")
print(f"{'='*70}")

# 获取日线数据路径
daily_path = PathGuard.get_raw_path("daily")
min60_path = PathGuard.get_raw_path("min60")

print(f"日线数据路径: {daily_path}")
print(f"60分钟数据路径: {min60_path}")

# 获取日线数据中的股票列表
daily_files = glob.glob(os.path.join(daily_path, "year=*", "month=*", "data.parquet"))
all_daily_dfs = []
for f in daily_files:
    df = pl.read_parquet(f)
    all_daily_dfs.append(df)
daily_df = pl.concat(all_daily_dfs)

# 按股票代码前缀筛选
def filter_by_prefix(symbols, prefixes):
    filtered = []
    for p in prefixes:
        filtered.extend([s for s in symbols if str(s).startswith(p)])
    return filtered

all_symbols = daily_df["symbol"].unique().to_list()

# 筛选各板块股票
prefixes = ["600", "601", "603", "000", "002", "300", "688"]
sample_symbols = []
for prefix in prefixes:
    candidates = [s for s in all_symbols if str(s).startswith(prefix)]
    if candidates:
        sample_symbols.extend(candidates[:20])

# 最多取100只
sample_symbols = list(set(sample_symbols))[:100]
print(f"\n📈 抽样股票数: {len(sample_symbols)}")

# 按前缀统计
prefix_counts = {}
for s in sample_symbols:
    prefix = str(s)[:3]
    prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
print(f"股票分布: {prefix_counts}")

# 读取60分钟数据
min60_files = glob.glob(os.path.join(min60_path, "year=*", "month=*", "data.parquet"))
all_min60_dfs = []
for f in min60_files:
    df = pl.read_parquet(f)
    all_min60_dfs.append(df)
min60_df = pl.concat(all_min60_dfs)

# 筛选样本股票数据
daily_sample = daily_df.filter(pl.col("symbol").is_in(sample_symbols))
min60_sample = min60_df.filter(pl.col("symbol").is_in(sample_symbols))

print(f"\n📊 数据量:")
print(f"  日线样本: {len(daily_sample)}条记录")
print(f"  60分钟样本: {len(min60_sample)}条记录")

# 验证逻辑
def validate_stock(symbol):
    daily_data = daily_sample.filter(pl.col("symbol") == symbol).sort("date")
    min60_data = min60_sample.filter(pl.col("symbol") == symbol).sort("datetime")
    
    if len(daily_data) == 0 or len(min60_data) == 0:
        return {"symbol": symbol, "valid": False, "reason": "数据缺失"}
    
    # 按日期分组60分钟数据
    min60_with_date = min60_data.with_columns([
        pl.col("datetime").dt.date().alias("date")
    ])
    
    dates = min60_with_date["date"].unique().to_list()
    
    mismatches = []
    
    for date in dates:
        # 获取当日60分钟数据
        group = min60_with_date.filter(pl.col("date") == date)
        
        # 获取当日日线数据
        daily_row = daily_data.filter(pl.col("date") == date)
        if len(daily_row) == 0:
            continue
        
        daily_open = daily_row["open"].to_list()[0]
        daily_high = daily_row["high"].to_list()[0]
        daily_low = daily_row["low"].to_list()[0]
        daily_close = daily_row["close"].to_list()[0]
        
        # 60分钟数据应该有4根（9:30-10:30, 10:30-11:30, 13:00-14:00, 14:00-15:00）
        # 按时间排序
        group_sorted = group.sort("datetime")
        
        if len(group_sorted) >= 1:
            min60_open = group_sorted["open"].to_list()[0]
        else:
            min60_open = None
        
        if len(group_sorted) >= 1:
            min60_close = group_sorted["close"].to_list()[-1]
        else:
            min60_close = None
        
        min60_high = group["high"].max() if len(group) > 0 else None
        min60_low = group["low"].min() if len(group) > 0 else None
        
        # 比较（允许微小浮点误差）
        tolerance = 0.0001
        ok = True
        
        if abs(daily_open - min60_open) > tolerance:
            mismatches.append(f"开盘价: {daily_open} vs {min60_open}")
            ok = False
        
        if abs(daily_high - min60_high) > tolerance:
            mismatches.append(f"最高价: {daily_high} vs {min60_high}")
            ok = False
        
        if abs(daily_low - min60_low) > tolerance:
            mismatches.append(f"最低价: {daily_low} vs {min60_low}")
            ok = False
        
        if abs(daily_close - min60_close) > tolerance:
            mismatches.append(f"收盘价: {daily_close} vs {min60_close}")
            ok = False
    
    return {
        "symbol": symbol,
        "valid": len(mismatches) == 0,
        "mismatches": mismatches,
        "daily_days": len(daily_data),
        "min60_rows": len(min60_data)
    }

# 执行验证
print(f"\n🔍 开始验证...")
results = []
for i, symbol in enumerate(sample_symbols):
    if (i + 1) % 10 == 0:
        print(f"   已验证 {i+1}/{len(sample_symbols)}")
    result = validate_stock(symbol)
    results.append(result)

# 统计结果
valid_count = sum(1 for r in results if r["valid"])
invalid_count = len(results) - valid_count

print(f"\n{'='*70}")
print(f"验证结果:")
print(f"  ✅ 验证通过: {valid_count}/{len(results)}")
print(f"  ❌ 验证失败: {invalid_count}/{len(results)}")

if invalid_count > 0:
    print(f"\n失败详情:")
    for r in results:
        if not r["valid"]:
            print(f"   {r['symbol']}: {r['reason'] if 'reason' in r else r['mismatches'][:3]}")

print(f"\n{'='*70}")
if valid_count == len(results):
    print("✅ 所有抽样验证通过！")
else:
    print(f"❌ {invalid_count}只股票验证失败")
