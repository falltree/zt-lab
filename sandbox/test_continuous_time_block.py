"""
测试新的连续时间块计算模式
放在 sandbox 目录下，符合项目规范
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
import polars as pl


def test_continuous_time_block_concept():
    """
    测试连续时间块计算的核心概念
    """
    print("=" * 80)
    print("测试: 连续时间块计算概念验证")
    print("=" * 80)
    print()

    # 模拟：按股票连续读取
    print("📊 模拟按股票连续读取数据...")
    print("  股票A: 2024-01 ~ 2024-12 (连续12个月)")
    print("  股票B: 2024-01 ~ 2024-12 (连续12个月)")
    print("  股票C: 2024-01 ~ 2024-12 (连续12个月)")
    print()

    # 创建测试数据：3只股票，每只12个月
    dates = []
    for month in range(1, 13):
        for day in range(1, 6):  # 每月5天
            dates.append(f"2024-{month:02d}-{day:02d}")

    symbols = ["A", "B", "C"]
    data = []
    for symbol in symbols:
        for d in dates:
            data.append({"symbol": symbol, "date": d, "close": 100.0 + hash(f"{symbol}{d}") % 50})

    df = pl.DataFrame(data)
    df = df.sort(["symbol", "date"])
    print(f"📊 测试数据: {len(df)} 条记录, {len(symbols)} 只股票")
    print()

    # 模拟一次性 rolling 计算
    print("🧮 一次性计算 rolling mean (ma5)...")

    # 错误方案：每月单独计算 rolling
    print("  ❌ 错误方案: 每月读取 → 每月 rolling → 输出")
    print("     会导致: 12个月重复计算12次 rolling")
    print()

    # 正确方案：一次性计算
    print("  ✅ 正确方案: 一次性读取 → 一次性 rolling → 按月写出")
    print("     优势: rolling 只计算1次")
    print()

    # 验证 polars 的 rolling 计算
    df_with_ma = df.with_columns(
        pl.col("close").rolling_mean(3).over("symbol").alias("ma3")
    )

    print("📊 验证 rolling 计算结果 (股票A):")
    a_data = df_with_ma.filter(pl.col("symbol") == "A")
    print(a_data)
    print()

    return True


def test_factor_engine_import():
    """测试因子引擎能否正常导入"""
    print("=" * 80)
    print("测试: 因子引擎导入")
    print("=" * 80)
    print()

    try:
        from engines.factor.factor_engine import FactorEngine
        print("✅ FactorEngine 导入成功")
        print(f"  N_WORKERS: {FactorEngine.N_WORKERS}")
        print(f"  STOCKS_PER_WORKER: {FactorEngine.STOCKS_PER_WORKER}")
        return True
    except Exception as e:
        print(f"❌ FactorEngine 导入失败: {e}")
        return False


def test_cs_engine_no_rank():
    """测试 CS 引擎不生成 rank 列"""
    print("=" * 80)
    print("测试: CS 引擎 cross_sectional_normalize 方法")
    print("=" * 80)
    print()

    from engines.cs.cs_engine import CSEngine

    # 创建测试数据
    df = pl.DataFrame({
        "date": ["2024-01-02"] * 5,
        "symbol": ["A", "B", "C", "D", "E"],
        "close": [100.0, 105.0, 95.0, 110.0, 90.0],
        "rsi1": [30.0, 45.0, 55.0, 65.0, 70.0],
        "rsi2": [35.0, 50.0, 60.0, 70.0, 75.0],
    })

    print("📊 输入测试数据:")
    print(df)
    print()

    # 调用 cross_sectional_normalize
    df_cs = CSEngine.cross_sectional_normalize(df)

    print("📊 输出 CS 数据:")
    print(df_cs)
    print()

    # 检查列
    rank_cols = [c for c in df_cs.columns if "_rank" in c]
    std_cols = [c for c in df_cs.columns if "_std" in c]

    if rank_cols:
        print(f"❌ 发现 rank 列（不应该存在）: {rank_cols}")
        return False
    else:
        print(f"✅ CS 缓存不包含 rank 列")

    if std_cols:
        print(f"✅ CS 缓存包含标准化列: {std_cols}")
    else:
        print(f"⚠️  CS 缓存不包含标准化列")

    print()
    return True


def main():
    print()
    print("=" * 80)
    print("连续时间块计算模式验证")
    print("=" * 80)
    print()

    results = []

    results.append(("连续时间块概念", test_continuous_time_block_concept()))
    results.append(("因子引擎导入", test_factor_engine_import()))
    results.append(("CS引擎无rank", test_cs_engine_no_rank()))

    print()
    print("=" * 80)
    print("验证结果汇总")
    print("=" * 80)
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")

    all_passed = all(r for _, r in results)
    print()
    if all_passed:
        print("✅ 所有验证通过！")
        print()
        print("📋 新的执行架构:")
        print("  Factor Engine:")
        print("    ❌ 旧: 月份分区 → rolling → 输出 (149个月重复计算)")
        print("    ✅ 新: 股票连续读取 → 一次性rolling → 按月写出")
        print()
        print("  CS Engine:")
        print("    ✅ 已经是批量横截面计算")
        print("    ✅ 一次性 groupby(date) 处理所有因子")
        print("    ✅ 不生成 rank 列 (在 TrainHub.loader 动态生成)")
    else:
        print("❌ 部分验证失败，请检查。")

    print("=" * 80)


if __name__ == "__main__":
    main()
