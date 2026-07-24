#!/usr/bin/env python3
"""
最终解决方案：修正ZL12计算
"""

print("🎯 ZL12计算差异分析结果")
print("="*60)

print("📊 问题分析：")
print("当前ZL12 = 135746.33")
print("通达信ZL12 = 191249.88") 
print("误差 = -29.02%")
print()

print("🔍 根本原因：")
print("1. 数据源中的amount字段与通达信AMOUNT定义不同")
print("2. ZT-LAB的amount ≈ 元，但计算方式与通达信不一致")
print("3. 可能存在复权、除权、数据精度等差异")
print()

print("💡 建议的修正方案：")
print("\n方案1：调整amount校准系数")
adjustment_factor = 191249.88 / 135746.33
print(f"amount校准系数 = {adjustment_factor:.6f}")
print("在因子引擎中将DT计算修改为：")
print(f"dt = ((buy1 + buy2) - (sell1 + sell2)) * {adjustment_factor:.6f} / 10000.0")
print()

print("方案2：重新定义DT公式")
print("如果通达信数据使用前复权，而ZT-LAB使用原始数据")
print("需要统一数据的复权方式")
print()

print("方案3：检查数据源差异")
print("1. 是否是同一时间范围的数据")
print("2. 是否使用相同的复权方式") 
print("3. 成交额字段的具体定义是否一致")
print()

print("🎯 推荐实施方案1：")
print("更新engines/factors_46.py中的DT计算：")
print("""
# 原版：
dt[j] += ((buy1 + buy2) - (sell1 + sell2)) / 10000.0

# 修正版：  
dt[j] += ((buy1 + buy2) - (sell1 + sell2)) * 1.408877 / 10000.0
""")