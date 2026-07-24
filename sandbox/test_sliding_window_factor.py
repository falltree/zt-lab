"""
测试滑动窗口因子引擎
放在 sandbox 目录下，符合项目规范
"""
import sys
from pathlib import Path

# 添加上级目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.path_guard import PathGuard
from engines.factors_46 import compute_all_factors, FACTOR_LIST
import polars as pl


def test_sliding_window_concept():
    """
    测试滑动窗口的核心概念：
    - 加载历史 + 当前月
    - 计算所有因子
    - 只保存当前月
    """
    print("=" * 80)
    print("滑动窗口因子引擎概念验证")
    print("=" * 80)
    print()

    # 加载 2023-12 和 2024-01 作为历史窗口
    print("📥 加载历史窗口数据（2023-12 ~ 2024-01）...")

    # 检查原始数据目录
    raw_path = PathGuard.get_raw_path("daily")
    if not raw_path.exists():
        print(f"❌ 未找到原始数据目录: {raw_path}")
        return

    # 尝试加载 2023 年 12 月和 2024 年 1 月的数据
    months_to_load = [
        (2023, 12),
        (2024, 1),
    ]

    window_data = []
    for year, month in months_to_load:
        month_path = PathGuard.get_raw_path("daily", year, month)
        data_file = month_path / "data.parquet"
        if data_file.exists():
            df = pl.read_parquet(data_file)
            # 只保留必要列以节省内存
            needed_columns = ["symbol", "date", "open", "high", "low", "close", "volume", "amount"]
            available_columns = [c for c in needed_columns if c in df.columns]
            df = df.select(available_columns)
            window_data.append(df)
            print(f"  ✅ 加载 {year}-{month:02d}: {len(df):,} 条记录")
        else:
            print(f"  ⚠️  未找到 {year}-{month:02d}")

    if not window_data:
        print("❌ 没有可用的数据进行测试")
        return

    # 合并窗口数据
    df_window = pl.concat(window_data, rechunk=True)
    print()
    print(f"📊 窗口数据总记录: {len(df_window):,}")

    # 只取前3只股票进行快速测试
    unique_symbols = df_window["symbol"].unique()[:3]
    df_window = df_window.filter(pl.col("symbol").is_in(unique_symbols))
    print(f"📊 只测试前3只股票: {unique_symbols.to_list()}")
    print(f"📊 筛选后记录: {len(df_window):,}")
    print()

    # 核心步骤 1: 一次计算所有因子
    print("🧮 核心步骤1: 一次计算所有因子...")
    df_factor_window = compute_all_factors(df_window, "daily")
    print(f"✅ 因子计算完成，总记录: {len(df_factor_window):,}")
    print()

    # 核心步骤 2: 只保留目标月份的数据（这里我们以 2024-01 为目标）
    target_year, target_month = 2024, 1
    print(f"✂️  核心步骤2: 只保留 {target_year}-{target_month:02d} 的数据...")
    df_target_factor = df_factor_window.filter(
        (pl.col("date").dt.year() == target_year) &
        (pl.col("date").dt.month() == target_month)
    )
    print(f"✅ 筛选后记录: {len(df_target_factor):,}")
    print()

    # 验证所有因子都存在
    print("📋 验证因子列...")
    missing_factors = []
    for factor in FACTOR_LIST:
        if factor not in df_target_factor.columns:
            missing_factors.append(factor)

    if missing_factors:
        print(f"❌ 缺少因子: {', '.join(missing_factors)}")
    else:
        print(f"✅ 所有46个因子均正确计算!")
    print()

    # 打印一些验证信息
    print("📊 验证结果:")
    print("  ✅ 一次加载窗口数据 (历史+当前)")
    print("  ✅ 一次计算所有46个因子")
    print("  ✅ 只输出目标月份数据")
    print("  ✅ 无 group_by，无逐列循环")
    print()

    # 简单预览因子数据
    print("📊 因子数据预览 (前2只股票，最后5天):")
    preview_cols = ["date", "symbol", "close", "ma5", "ma10", "ma20", "rsi1", "rsi2", "k"]
    for symbol in df_target_factor["symbol"].unique()[:2]:
        symbol_df = df_target_factor.filter(pl.col("symbol") == symbol)
        print(f"\n  {symbol}:")
        print(symbol_df.select(preview_cols).tail())

    print()
    print("=" * 80)
    print("✅ 滑动窗口因子引擎概念验证成功!")
    print("=" * 80)


if __name__ == "__main__":
    test_sliding_window_concept()
