#!/usr/bin/env python3
"""
测试通达信公式导出引擎
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.tdx_export_engine import export_tdx_formula, list_tdx_formulas


print("=" * 80)
print(" " * 30 + "TDX Export Engine 测试")
print("=" * 80)
print()

# 列出所有可导出的因子
print("【所有可导出的因子列表】")
print("-" * 80)
all_factors = list_tdx_formulas()
print(", ".join(all_factors))
print()

# 导出布林极限宽度
print()
export_tdx_formula('BB_WIDTH')

# 导出布林极限
print()
export_tdx_formula('BB_LIMIT')

# 导出布林带主图
print()
export_tdx_formula('BOLL')
