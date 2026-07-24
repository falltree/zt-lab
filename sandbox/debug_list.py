#!/usr/bin/env python3
"""快速调试"""

factor_cols = [
    'zl1', 'zl2', 'zl3', 'zl4', 'zl5', 'zl6', 'zl7', 'zl8', 'zl9', 'zl10', 'zl11', 'zl12',  # 12个
    'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',  # 6个
    'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma120', 'ma135', 'ma250',  # 8个
    'vol5', 'vol10', 'vol20', 'volume_ratio',  # 4个
    'dif', 'dea', 'macd_bar',  # 3个
    'bb_mid', 'bb_upper', 'bb_lower', 'bb_width',  # 4个
    'mtm1', 'mtm3', 'mtm6', 'mtm12',  # 4个
    'k_value', 'd_value', 'j_value',  # 3个
    'rsi1', 'rsi2', 'rsi3',  # 3个
    'cci',  # 1个
    'pdi', 'mdi', 'adx',  # 3个
    'br', 'ar',  # 2个
    'cr',  # 1个
    'vr',  # 1个
    'psy',  # 1个
    'adtm',  # 1个
]

print(f"因子数量: {len(factor_cols)}")
for i, f in enumerate(factor_cols):
    print(f"{i:2d}: {f}")