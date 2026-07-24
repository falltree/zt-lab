"""
测试ZLCC累计行为 - 加载足够的历史数据
"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

import polars as pl
from engines.factor.factor_debug_engine import FactorDebugEngine


def test_zlcc_accumulation():
    """测试ZLCC累计行为"""
    fd = FactorDebugEngine()

    symbol = "600519"

    # 加载2023年全年数据（需要足够的历史数据来验证250天窗口）
    print("加载2023年全年数据...")
    df = fd.load_single_stock(symbol, "2023-01-01", "2024-01-31")

    print(f"加载数据行数: {len(df)}")

    # 只计算ZLCC因子
    df = fd._compute_zlcc(df)

    print("\n检查ZLCC在不同窗口的行为：")
    print("-" * 80)

    # 显示前30行
    print("\n前30行 (zl1=22天窗口, zl2=44天窗口, zl12=250天窗口):")
    print(f"{'日期':<12} {'close':<10} {'dt':<15} {'zl1':<15} {'zl2':<15} {'zl12':<15}")
    print("-" * 80)

    for row in df.head(30).iter_rows(named=True):
        date = str(row['date'])[:10]
        close = row.get('close', 0)
        dt = row.get('dt', 0)
        zl1 = row.get('zl1', None)
        zl2 = row.get('zl2', None)
        zl12 = row.get('zl12', None)

        dt_str = f"{dt:.2f}" if dt is not None else "None"
        zl1_str = f"{zl1:.2f}" if zl1 is not None else "None"
        zl2_str = f"{zl2:.2f}" if zl2 is not None else "None"
        zl12_str = f"{zl12:.2f}" if zl12 is not None else "None"

        print(f"{date:<12} {close:<10.2f} {dt_str:<15} {zl1_str:<15} {zl2_str:<15} {zl12_str:<15}")

    # 显示第20-25行（zl1窗口刚好达到22天）
    print("\n第20-25行 (zl1窗口刚好达到22天，开始固定窗口模式):")
    print(f"{'日期':<12} {'close':<10} {'dt':<15} {'zl1':<15} {'zl2':<15} {'zl12':<15}")
    print("-" * 80)

    for row in df.slice(19, 6).iter_rows(named=True):
        date = str(row['date'])[:10]
        close = row.get('close', 0)
        dt = row.get('dt', 0)
        zl1 = row.get('zl1', None)
        zl2 = row.get('zl2', None)
        zl12 = row.get('zl12', None)

        dt_str = f"{dt:.2f}" if dt is not None else "None"
        zl1_str = f"{zl1:.2f}" if zl1 is not None else "None"
        zl2_str = f"{zl2:.2f}" if zl2 is not None else "None"
        zl12_str = f"{zl12:.2f}" if zl12 is not None else "None"

        print(f"{date:<12} {close:<10.2f} {dt_str:<15} {zl1_str:<15} {zl2_str:<15} {zl12_str:<15}")

    # 显示最后5行
    print("\n最后5行:")
    print(f"{'日期':<12} {'close':<10} {'dt':<15} {'zl1':<15} {'zl2':<15} {'zl12':<15}")
    print("-" * 80)

    for row in df.tail(5).iter_rows(named=True):
        date = str(row['date'])[:10]
        close = row.get('close', 0)
        dt = row.get('dt', 0)
        zl1 = row.get('zl1', None)
        zl2 = row.get('zl2', None)
        zl12 = row.get('zl12', None)

        dt_str = f"{dt:.2f}" if dt is not None else "None"
        zl1_str = f"{zl1:.2f}" if zl1 is not None else "None"
        zl2_str = f"{zl2:.2f}" if zl2 is not None else "None"
        zl12_str = f"{zl12:.2f}" if zl12 is not None else "None"

        print(f"{date:<12} {close:<10.2f} {dt_str:<15} {zl1_str:<15} {zl2_str:<15} {zl12_str:<15}")

    # 验证zl1的行为：第22行开始应该是固定22天窗口
    print("\n验证zl1窗口行为 (前22天累计，第23天开始固定窗口):")
    print("-" * 80)

    zl1_values = df.select(['date', 'close', 'dt', 'zl1']).to_series(3)
    print(f"第21行 zl1: {zl1_values[20]:.2f} (窗口刚好21天，继续累计)")
    print(f"第22行 zl1: {zl1_values[21]:.2f} (窗口刚好22天，继续累计)")
    print(f"第23行 zl1: {zl1_values[22]:.2f} (窗口23天，如果是固定窗口则与22天相同)")
    print(f"第24行 zl1: {zl1_values[23]:.2f} (窗口24天，如果是固定窗口则与22天差一个dt值)")
    print(f"第25行 zl1: {zl1_values[24]:.2f} (窗口25天，如果是固定窗口则与22天差两个dt值)")


if __name__ == "__main__":
    test_zlcc_accumulation()
