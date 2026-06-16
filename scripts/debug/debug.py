#!/usr/bin/env python3
import json
from pathlib import Path
from utils.config import load_config
from engines.stock_filter import StockFilter

# 1. 读取 symbol_map
print("=== Symbol Map 前10个 ===")
with open('storage/raw/symbol_map.json', 'r') as f:
    symbol_map = json.load(f)
for i in range(10):
    print(f"{i}: {symbol_map['index_to_symbol'][str(i)]}")

# 2. 看看 stock_filter 中的数据
print("\n=== 初始化 StockFilter ===")
config = load_config()
stock_filter = StockFilter(config)
stock_filter.load_stock_info()

print("\n=== Stock Filter 中的前10个键 ===")
keys = list(stock_filter.stock_info_cache.keys())[:20]
for key in keys:
    info = stock_filter.stock_info_cache[key]
    print(f"{key}: {info.get('stock_code')}, {info.get('stock_name')}")

# 3. 测试匹配
print("\n=== 测试匹配 ===")
test_code = symbol_map['index_to_symbol']['0']
print(f"测试代码: {test_code}")
print(f"直接查找: {stock_filter.get_stock_info(test_code)}")
print(f"带SH前缀: {stock_filter.get_stock_info(f'SH{test_code}')}")
print(f"带SZ前缀: {stock_filter.get_stock_info(f'SZ{test_code}')}")
