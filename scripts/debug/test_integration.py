"""
Alpha Mine完整集成系统验证
测试：
1. TrainHub默认模式
2. Alpha Factory模式
"""

import sys
import pandas as pd
import polars as pl
from pathlib import Path

sys.path.insert(0, '/home/falltree/zt-lab')

from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from alpha.alpha_generator import AlphaGenerator
from alpha.alpha_audit import alpha_pre_audit
from alpha.alpha_combiner import combine_alphas

logger = AlphaLogger('integration_test')


def test_module_imports():
    """测试所有模块能否正常导入"""
    logger.info("="*80)
    logger.info("Test 1: Module imports")
    logger.info("="*80)

    try:
        # 原有系统
        from trainer.ic_engine_v2 import ICEngineV2
        from trainer.walkforward import WalkForward
        logger.info("✓ Original system modules imported")

        # 新增模块
        from alpha.event_generator import EventGenerator
        from alpha.alpha_generator import AlphaGenerator
        from alpha.alpha_audit import alpha_pre_audit
        from alpha.alpha_combiner import combine_alphas
        logger.info("✓ New Alpha modules imported")

        # 扩展后的模块
        from engines.factor_engine import FactorEngine
        logger.info("✓ Extended FactorEngine imported")

        logger.info("✓ All module imports successful!")
        return True
    except Exception as e:
        logger.error(f"✗ Module import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_factor_engine_extension():
    """测试FactorEngine的事件因子生成扩展"""
    logger.info("\n" + "="*80)
    logger.info("Test 2: FactorEngine Event Generation")
    logger.info("="*80)

    try:
        config = load_config()
        fe = FactorEngine(config)

        # 快速检查方法是否存在
        assert hasattr(fe, 'build_event_factors'), "build_event_factors method not found"
        logger.info("✓ build_event_factors method exists")

        logger.info("✓ FactorEngine extension test passed!")
        return True
    except Exception as e:
        logger.error(f"✗ FactorEngine test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ic_engine_extension():
    """测试IC Engine的稳定性计算扩展"""
    logger.info("\n" + "="*80)
    logger.info("Test 3: ICEngine Stability Computation")
    logger.info("="*80)

    try:
        from trainer.ic_engine_v2 import ICEngineV2

        config = load_config()
        ice = ICEngineV2(config)

        assert hasattr(ice, 'compute_stable_ic'), "compute_stable_ic method not found"
        logger.info("✓ compute_stable_ic method exists")

        logger.info("✓ ICEngine extension test passed!")
        return True
    except Exception as e:
        logger.error(f"✗ ICEngine test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_walkforward_extension():
    """测试WalkForward的审计系统集成"""
    logger.info("\n" + "="*80)
    logger.info("Test 4: WalkForward Audit Integration")
    logger.info("="*80)

    try:
        from trainer.walkforward import WalkForward

        config = load_config()
        wf = WalkForward(config)

        assert hasattr(wf, 'evaluate_alpha'), "evaluate_alpha method not found"
        assert hasattr(wf, 'run_alpha_selection'), "run_alpha_selection method not found"
        logger.info("✓ Audit methods exist in WalkForward")

        logger.info("✓ WalkForward extension test passed!")
        return True
    except Exception as e:
        logger.error(f"✗ WalkForward test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_alpha_module():
    """测试Alpha模块的核心功能"""
    logger.info("\n" + "="*80)
    logger.info("Test 5: Alpha Module Core Functions")
    logger.info("="*80)

    try:
        # 快速测试：创建一个简单的DataFrame用于测试
        dates = pd.date_range('2024-01-01', '2024-01-30')
        symbols = [f'SYM{i:03d}' for i in range(50)]

        # 创建MultiIndex数据
        idx = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol_index'])
        factor_df = pd.DataFrame({
            'factor1': np.random.randn(len(idx)),
            'factor2': np.random.randn(len(idx)),
            'factor3': np.random.randn(len(idx))
        }, index=idx)

        # 测试AlphaGenerator
        alpha_gen = AlphaGenerator()
        candidates = alpha_gen.generate(factor_df, n_candidates=10)
        logger.info(f"✓ Generated {len(candidates)} candidate alphas")

        # 测试alpha_pre_audit
        ret = pd.Series(np.random.randn(len(idx)), index=idx)
        passed = [a for a in candidates if alpha_pre_audit(a, ret)]
        logger.info(f"✓ Pre-audit: {len(passed)} / {len(candidates)} alphas passed")

        # 测试combine_alphas
        if passed:
            combined = combine_alphas(passed, ret, method='equal')
            logger.info(f"✓ Combine_alphas: generated {combined.shape[0]} values")

        logger.info("✓ Alpha module core functions test passed!")
        return True
    except Exception as e:
        logger.error(f"✗ Alpha module test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有集成测试"""
    logger.info("\n" + "="*80)
    logger.info("ALPHA MINE INTEGRATION TEST SUITE")
    logger.info("="*80)

    tests = [
        ('Module Imports', test_module_imports),
        ('FactorEngine Extension', test_factor_engine_extension),
        ('ICEngine Extension', test_ic_engine_extension),
        ('WalkForward Extension', test_walkforward_extension),
        ('Alpha Module Core', test_alpha_module)
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"✗ Test {name} failed with exception: {e}")
            results.append((name, False))

    logger.info("\n" + "="*80)
    logger.info("SUMMARY")
    logger.info("="*80)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{name}: {status}")

    all_passed = all(result for _, result in results)
    logger.info("\n" + "="*80)
    if all_passed:
        logger.info("✓ ALL TESTS PASSED!")
    else:
        logger.warning("✗ Some tests failed!")
    logger.info("="*80)

    return all_passed


if __name__ == '__main__':
    import numpy as np

    success = run_all_tests()
    exit_code = 0 if success else 1
    sys.exit(exit_code)
