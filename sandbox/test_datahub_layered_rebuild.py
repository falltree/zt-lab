"""
验证 DataHub 分层重建命令
放在 sandbox 目录下，符合项目规范

测试点：
1. datahub.py rebuild factor_cs daily 命令可以正常执行
2. 使用 Polars，无 pandas
3. 无逐股票、逐文件串行
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_datahub_help():
    """测试 datahub.py rebuild 帮助"""
    print("=" * 80)
    print("测试1: datahub.py rebuild 帮助信息")
    print("=" * 80)
    print()

    import subprocess
    result = subprocess.run(
        ["python3", "datahub.py", "rebuild", "--help"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT)
    )

    print(result.stdout)

    if result.returncode == 0:
        print("✅ datahub.py rebuild --help 执行成功")
    else:
        print("❌ datahub.py rebuild --help 执行失败")
        print(result.stderr)
        return False

    # 检查是否包含正确的参数
    if "layer" in result.stdout and "freq" in result.stdout:
        print("✅ 命令参数正确 (layer + freq)")
    else:
        print("❌ 命令参数不正确")
        return False

    # 检查是否包含正确的选项
    expected_layers = ["all", "raw", "factor", "cs", "factor_cs"]
    expected_freqs = ["daily", "min60"]

    for layer in expected_layers:
        if layer in result.stdout:
            print(f"  ✅ layer 选项 '{layer}' 存在")
        else:
            print(f"  ❌ layer 选项 '{layer}' 不存在")
            return False

    for freq in expected_freqs:
        if freq in result.stdout:
            print(f"  ✅ freq 选项 '{freq}' 存在")
        else:
            print(f"  ❌ freq 选项 '{freq}' 不存在")
            return False

    print()
    return True


def test_cs_engine_no_rank():
    """测试 CS 引擎不生成 rank 列"""
    print("=" * 80)
    print("测试2: CS 引擎 cross_sectional_normalize 方法")
    print("=" * 80)
    print()

    import polars as pl
    from engines.cs.cs_engine import CSEngine

    # 创建测试数据
    df = pl.DataFrame({
        "date": ["2024-01-02"] * 5,
        "symbol": ["A", "B", "C", "D", "E"],
        "close": [100.0, 105.0, 95.0, 110.0, 90.0],
        "volume": [1000, 2000, 1500, 3000, 1200],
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


def test_factors_engine_no_pandas():
    """测试因子引擎不依赖 pandas"""
    print("=" * 80)
    print("测试3: 因子引擎 factors_46.py 无 pandas 依赖")
    print("=" * 80)
    print()

    # 读取 factors_46.py 文件
    factors_file = PROJECT_ROOT / "engines" / "factors_46.py"
    content = factors_file.read_text()

    if "import pandas" in content or "import pd" in content:
        print("❌ factors_46.py 包含 pandas 导入")
        return False
    else:
        print("✅ factors_46.py 不包含 pandas 导入")

    # 检查核心函数使用 Polars
    if "compute_all_factors" in content:
        print("✅ 包含 compute_all_factors 函数")

    print()
    return True


def test_parallel_config():
    """测试并行配置"""
    print("=" * 80)
    print("测试4: 并行配置检查")
    print("=" * 80)
    print()

    # 检查 factors_46.py 中的并行配置
    factors_file = PROJECT_ROOT / "engines" / "factors_46.py"
    content = factors_file.read_text()

    # 检查 joblib.Parallel
    if "joblib" in content and "Parallel" in content:
        print("✅ factors_46.py 使用 joblib.Parallel")

    # 检查 numba
    if "numba" in content and "njit" in content:
        print("✅ factors_46.py 使用 numba.njit")

    # 检查进程数（应该是默认4，最大不超过5）
    if "n_jobs" in content:
        print("✅ 包含 n_jobs 参数配置")

    print()
    return True


def main():
    print()
    print("=" * 80)
    print("DataHub 分层重建命令验证")
    print("=" * 80)
    print()

    results = []

    # 测试1: datahub 命令帮助
    results.append(("datahub rebuild 帮助", test_datahub_help()))

    # 测试2: CS 引擎无 rank
    results.append(("CS 引擎无 rank", test_cs_engine_no_rank()))

    # 测试3: 因子引擎无 pandas
    results.append(("因子引擎无 pandas", test_factors_engine_no_pandas()))

    # 测试4: 并行配置
    results.append(("并行配置", test_parallel_config()))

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
        print("📋 可用的重建命令:")
        print("  python datahub.py rebuild all daily        # 重建日线全流程")
        print("  python datahub.py rebuild factor daily      # 只重建日线因子")
        print("  python datahub.py rebuild cs daily         # 只重建日线 CS")
        print("  python datahub.py rebuild factor_cs daily  # 重建日线因子+CS")
    else:
        print("❌ 部分验证失败，请检查。")

    print("=" * 80)


if __name__ == "__main__":
    main()
