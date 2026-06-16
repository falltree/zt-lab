
"""学习和理解datahub和各个引擎的功能"""
import sys
import os
sys.path.insert(0, os.getcwd())
from utils.config import load_config
from datahub import DataHub

print("="*80)
print("学习DataHub")
print("="*80)

# Step 1: 加载配置
config = load_config()
print(f"✓ 配置加载成功")
print(f"  raw_path: {config['storage']['raw_path']}")
print(f"  factors_path: {config['storage']['factors_path']}")
print(f"  cs_path: {config['storage']['cs_path']}")

# Step 2: 初始化DataHub
dh = DataHub(config)
print(f"✓ DataHub初始化成功")

# Step 3: 检查数据情况
print("\n" + "="*80)
print("检查数据情况")
print("="*80)

# min60 raw数据
print("\n--- min60原始数据 ---")
raw_data = dh.load_raw_data('min60', restore_symbols=True)
if raw_data:
    print(f"✓ 找到 {len(raw_data)} 个股票")
    first_stock = list(raw_data.keys())[0]
    df_sample = raw_data[first_stock]
    print(f"  股票 {first_stock} 有 {len(df_sample)} 条记录")
    print(f"  日期范围: {df_sample['date'].min()} ~ {df_sample['date'].max()}")
    print(f"  列: {list(df_sample.columns)}")
else:
    print("✗ 未找到原始数据")

# min60 factor数据
print("\n--- min60因子数据 ---")
factor_data = dh.load_factor_data('min60', restore_symbols=True)
if factor_data is not None:
    print(f"✓ 找到 {len(factor_data)} 条因子记录")
    print(f"  列: {list(factor_data.columns)}")
    print(f"  日期范围: {factor_data['date'].min()} ~ {factor_data['date'].max()}")
    print(f"  股票数: {factor_data['stock_code'].nunique()}")
else:
    print("✗ 未找到因子数据")

# min60 cs数据
print("\n--- min60横截面数据 ---")
cs_data = dh.load_cs_data('min60', restore_symbols=True)
if cs_data is not None:
    print(f"✓ 找到 {len(cs_data)} 条横截面记录")
    print(f"  列: {list(cs_data.columns)}")
else:
    print("✗ 未找到横截面数据")

print("\n" + "="*80)
print("学习完成！")
print("="*80)
