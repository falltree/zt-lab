"""调试MA135计算"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
import polars as pl
import numpy as np

from engines.factor.factor_debug_engine import FactorDebugEngine

fd = FactorDebugEngine()
df = fd.load_single_stock("600519")

# 找到2024-01-31的位置
dates = df["date"].to_numpy()
target_date = np.datetime64("2024-01-31")
target_idx = np.where(dates == target_date)[0][0]

print(f"目标日期索引: {target_idx}")
print(f"总行数: {len(df)}")

# 获取用于计算MA135的窗口数据
start_idx = max(0, target_idx - 134)
window_data = df.slice(start_idx, target_idx - start_idx + 1)

print(f"\nMA135窗口范围: {start_idx} 到 {target_idx}")
print(f"窗口天数: {len(window_data)}")
print(f"窗口起始日期: {window_data['date'].min()}")
print(f"窗口结束日期: {window_data['date'].max()}")

# 手动计算MA135
close_values = window_data["close"].to_numpy()
manual_ma135 = np.mean(close_values)
print(f"\n手动计算MA135: {manual_ma135:.4f}")
print(f"正确值: 1631.17")
print(f"差值: {manual_ma135 - 1631.17:.4f}")

# 检查最后几个close值
print("\n窗口最后10个close值:")
last_10 = window_data.tail(10)
for i, row in enumerate(last_10.iter_rows(named=True)):
    print(f"  {row['date']}: {row['close']:.2f}")
    
# 计算一下从2023-07-03到2024-01-31有多少个交易日
start_date_202307 = np.datetime64("2023-07-03")
start_idx_202307 = np.where(dates == start_date_202307)[0][0]
print(f"\n2023-07-03索引: {start_idx_202307}")
print(f"从2023-07-03到2024-01-31的天数: {target_idx - start_idx_202307 + 1}")

# 手动计算从2023-07-03开始的135天MA
window_data_202307 = df.slice(start_idx_202307, 135)
close_values_202307 = window_data_202307["close"].to_numpy()
manual_ma135_202307 = np.mean(close_values_202307)
print(f"从2023-07-03开始的135天MA: {manual_ma135_202307:.4f}")
