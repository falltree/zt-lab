import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.factor_engine import FactorEngine
from utils.logger import AlphaLogger

logger = AlphaLogger('test_sliding_window')

def test_partition_discovery():
    """测试分区发现"""
    print('=' * 80)
    print('测试分区发现')
    print('=' * 80)

    config = load_config()
    engine = FactorEngine(config)

    partitions = engine._get_month_partitions('daily')
    print(f'\n发现 {len(partitions)} 个月份分区')

    if partitions:
        print(f'\n前5个分区:')
        for i, (y, m, p) in enumerate(partitions[:5]):
            print(f'  {i+1}. {y}-{m:02d}: {p}')

        print(f'\n后5个分区:')
        for i, (y, m, p) in enumerate(partitions[-5:]):
            print(f'  {len(partitions)-4+i}. {y}-{m:02d}: {p}')

    return partitions

def test_warmup_partition():
    """测试warmup分区获取"""
    print('\n' + '=' * 80)
    print('测试warmup分区获取')
    print('=' * 80)

    config = load_config()
    engine = FactorEngine(config)

    partitions = engine._get_month_partitions('daily')
    if not partitions:
        print('没有找到分区')
        return

    # 测试中间某个分区
    test_idx = len(partitions) // 2
    test_year, test_month, _ = partitions[test_idx]

    print(f'\n测试分区: {test_year}-{test_month:02d} (索引: {test_idx})')

    warmup_paths = engine._get_history_warmup_paths('daily', test_year, test_month)
    print(f'Warmup路径数量: {len(warmup_paths)}')

    if warmup_paths:
        print(f'\nWarmup分区:')
        for i, (y, m, p) in enumerate(warmup_paths):
            marker = ' <-- current' if y == test_year and m == test_month else ''
            print(f'  {i+1}. {y}-{m:02d}{marker}')

def test_single_month_processing():
    """测试单个月份处理"""
    print('\n' + '=' * 80)
    print('测试单个月份处理')
    print('=' * 80)

    config = load_config()
    engine = FactorEngine(config)

    partitions = engine._get_month_partitions('daily')
    if not partitions:
        print('没有找到分区')
        return

    # 选择第一个有足够历史的分区
    test_idx = engine.warmup_months + 1
    if test_idx >= len(partitions):
        test_idx = len(partitions) - 1

    test_year, test_month, _ = partitions[test_idx]
    print(f'\n测试分区: {test_year}-{test_month:02d}')

    warmup_paths = engine._get_history_warmup_paths('daily', test_year, test_month)
    print(f'Warmup路径数量: {len(warmup_paths)}')

    # 加载数据
    print('\n加载数据...')
    df = engine._load_month_data(warmup_paths, 'daily')
    if df is not None:
        print(f'加载成功！数据行数: {len(df)}')
        print(f'列: {df.columns}')

        # 转换为pandas预览
        print(f'\n数据预览:')
        print(df.to_pandas().head())

        # 计算因子
        print('\n计算因子...')
        result = engine._process_month_partition(
            ('daily', test_year, test_month, warmup_paths)
        )
        print(f'计算结果: {result}')
    else:
        print('数据加载失败')

def test_factor_quality():
    """测试因子质量"""
    print('\n' + '=' * 80)
    print('测试因子质量')
    print('=' * 80)

    config = load_config()
    engine = FactorEngine(config)

    # 先处理单个月份
    partitions = engine._get_month_partitions('daily')
    if not partitions:
        print('没有找到分区')
        return

    test_idx = engine.warmup_months + 1
    if test_idx >= len(partitions):
        test_idx = len(partitions) - 1

    test_year, test_month, _ = partitions[test_idx]
    warmup_paths = engine._get_history_warmup_paths('daily', test_year, test_month)

    print(f'\n处理测试分区: {test_year}-{test_month:02d}')
    engine._process_month_partition(('daily', test_year, test_month, warmup_paths))

    # 读取保存的因子数据
    factor_file = engine.factors_path / 'daily' / f'year={test_year}' / f'month={test_month:02d}' / 'data.parquet'
    if factor_file.exists():
        df = pd.read_parquet(factor_file)
        print(f'\n读取因子数据成功！')
        print(f'总记录数: {len(df)}')
        print(f'列数: {len(df.columns)}')
        print(f'列名: {sorted(df.columns.tolist())}')

        # 检查因子缺失情况
        factor_names = [
            'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
            'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
            'mb', 'ub', 'lb', 'bb', 'band_width',
            'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
            'vol', 'mavol5', 'mavol35',
            'dif', 'dea', 'macd',
            'mtm', 'mtmma',
            'cci',
            'pdi', 'mdi', 'adx',
            'br', 'ar',
            'cr',
            'vr',
            'psy',
            'adtm',
            'k', 'd', 'j',
            'rsi1', 'rsi2', 'rsi3',
        ]

        print('\n因子缺失值统计:')
        nan_stats = []
        for factor in factor_names:
            if factor in df.columns:
                nan_count = df[factor].isna().sum()
                nan_ratio = nan_count / len(df) * 100
                nan_stats.append((factor, nan_count, nan_ratio))

        nan_stats.sort(key=lambda x: x[2], reverse=True)

        for factor, nan_count, nan_ratio in nan_stats[:10]:
            print(f'  {factor}: {nan_count} ({nan_ratio:.2f}%)')

        # 检查数据预览
        print('\n数据预览（前5行）:')
        preview_cols = ['date', 'symbol_index', 'close', 'ma5', 'ma20', 'dif', 'dea', 'macd', 'k', 'd', 'j']
        preview_cols = [c for c in preview_cols if c in df.columns]
        print(df[preview_cols].head().to_string())
    else:
        print(f'因子文件不存在: {factor_file}')

def main():
    print('\n' + '=' * 80)
    print('滑动窗口模式因子计算测试')
    print('=' * 80)

    # 测试1: 分区发现
    test_partition_discovery()

    # 测试2: Warmup分区
    test_warmup_partition()

    # 测试3: 单月处理
    test_single_month_processing()

    # 测试4: 因子质量
    test_factor_quality()

    print('\n' + '=' * 80)
    print('测试完成！')
    print('=' * 80)

if __name__ == '__main__':
    main()