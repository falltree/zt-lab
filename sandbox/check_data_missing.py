"""检查数据完整性"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np

from engines.factor.factor_debug_engine import FactorDebugEngine

fd = FactorDebugEngine()
df = fd.load_single_stock("600519")

dates = df["date"].to_numpy()
target_date = np.datetime64("2024-01-31")
target_idx = np.where(dates == target_date)[0][0]

# 检查窗口内是否有缺失数据
start_idx = max(0, target_idx - 134)
window_data = df.slice(start_idx, target_idx - start_idx + 1)

print(f"窗口范围: {start_idx} 到 {target_idx}")
print(f"窗口天数: {len(window_data)}")
print(f"窗口起始日期: {window_data['date'].min()}")
print(f"窗口结束日期: {window_data['date'].max()}")

# 检查是否有重复日期
date_counts = window_data.group_by("date").count()
duplicates = date_counts.filter(pl.col("count") > 1)
print(f"\n重复日期数量: {len(duplicates)}")

# 检查是否有缺失日期
expected_dates = np.arange(window_data['date'].min(), window_data['date'].max() + np.timedelta64(1, 'D'), np.timedelta64(1, 'D'))
actual_dates = window_data['date'].to_numpy()
missing_dates = [d for d in expected_dates if d not in actual_dates and np.is_busday(d)]
print(f"缺失交易日数量: {len(missing_dates)}")
if len(missing_dates) > 0:
    print(f"缺失的日期: {missing_dates[:10]}...")

# 尝试不同的窗口范围
print("\n尝试不同的窗口范围:")
for offset in [-2, -1, 0, 1, 2]:
    test_start = max(0, target_idx - 134 + offset)
    test_end = target_idx + offset
    if test_end >= len(df):
        continue
    test_window = df.slice(test_start, test_end - test_start + 1)
    ma_val = np.mean(test_window["close"].to_numpy())
    print(f"窗口偏移 {offset}: {test_start}到{test_end}, MA={ma_val:.4f}, 差值={ma_val - 1631.17:.4f}")

# 检查数据是否有问题
print("\n窗口前5个close值:")
first_5 = window_data.head(5)
for row in first_5.iter_rows(named=True):
    print(f"  {row['date']}: {row['close']:.2f}")
