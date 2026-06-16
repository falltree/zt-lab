
"""学习和理解各个引擎的API接口"""
import sys
import os
sys.path.insert(0, os.getcwd())
from utils.config import load_config

print("="*80)
print("学习DataHub和各个引擎的API")
print("="*80)

config = load_config()

print("\n--- 1. DataHub主要接口 ---")
print("""
DataHub主要方法：
- rebuild(target, data_type, confirm): 重建数据
  target: 'raw', 'factors', 'cs', 'all'
  data_type: 'daily', 'min60'
  confirm: 确认执行
- repair(target, date_range, data_type, confirm): 修复指定范围
- update(target, data_type, confirm): 增量更新
- load_raw_data(data_type, restore_symbols): 加载原始数据
- load_factor_data(data_type, restore_symbols): 加载因子数据
- load_cs_data(data_type, restore_symbols): 加载横截面数据
""")

print("\n--- 2. RawEngine主要接口 ---")
print("""
- load_all_stocks(data_type, restore_symbols, force_reload): 加载所有股票
- rebuild_raw(): 重建原始数据
- repair(date_range, data_type, confirm): 修复
- update(data_type, confirm): 增量更新
""")

print("\n--- 3. FactorEngine主要接口 ---")
print("""
- rebuild_factors(data_type, confirm): 重建因子（推荐使用！）
  内部使用: compute_all_factors_parallel(df, data_type, n_jobs=2)
- repair(date_range, data_type, confirm): 修复
- update(data_type, confirm): 增量更新
- load_factors(data_type, restore_symbols): 加载因子
- calculate_factors(stock_data_dict): 兼容旧接口
""")

print("\n--- 4. CSEngine主要接口 ---")
print("""
- rebuild_cs_efficient(data_type, confirm): 重建横截面（推荐！分年处理）
- repair(date_range, data_type, confirm): 修复
- update(data_type, confirm): 增量更新
- load_cross_sections(data_type, restore_symbols): 加载横截面
- build_all_cross_sections(factor_df): 构建横截面
""")

print("\n--- 5. factors_46主要接口 ---")
print("""
- compute_all_factors(df, data_type): 计算所有因子（串行）
- compute_all_factors_parallel(df, data_type, n_jobs): 并行计算（推荐！）
  内部流程：
  1. 按股票分组
  2. 每个股票单独计算因子（时间序列）
  3. 合并结果
- compute_factors_for_group(df): 为单组（单股票）计算因子
- 还有46个单个因子计算函数：
  compute_ma(), compute_macd(), compute_rsi(), etc.
""")

print("\n" + "="*80)
print("标准操作流程：")
print("1. 重建全部: dh.rebuild('all', 'min60', confirm=True)")
print("2. 只重建因子: dh.rebuild('factors', 'min60', confirm=True)")
print("3. 只重建横截面: dh.rebuild('cs', 'min60', confirm=True)")
print("4. 修复指定月份: dh.repair('factors', '202201-202309', 'min60', confirm=True)")
print("="*80)
