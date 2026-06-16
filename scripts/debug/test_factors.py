import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
from engines.factors_46 import Factors46, TRADING_DAYS_WARMUP
from utils.logger import AlphaLogger

logger = AlphaLogger('test_factors')

def test_single_stock_factor_calculation():
    """测试单只股票的因子计算"""
    print('=' * 80)
    print('测试单只股票的因子计算')
    print('=' * 80)
    
    config = load_config()
    engine = RawEngine(config)
    
    # 加载单只股票数据
    raw_data = engine.load_all_stocks(restore_symbols=True)
    if not raw_data:
        print('没有找到数据')
        return
    
    # 获取第一只股票
    first_stock_code = list(raw_data.keys())[0]
    df_stock = raw_data[first_stock_code].copy()
    df_stock = df_stock.sort_values('date').reset_index(drop=True)
    
    print('\n股票代码:', first_stock_code)
    print('数据行数:', len(df_stock))
    print('日期范围:', df_stock['date'].min(), '-', df_stock['date'].max())
    print('数据列:', list(df_stock.columns))
    
    print('\nTRADING_DAYS_WARMUP:', TRADING_DAYS_WARMUP)
    print('最小需要数据:', TRADING_DAYS_WARMUP + 30)
    
    # 计算因子
    factors_calculator = Factors46()
    print('\n开始计算因子...')
    df_factors = factors_calculator.calculate_all(df_stock)
    
    if df_factors is None:
        print('因子计算失败')
        return
    
    print('计算完成！')
    print('结果行数:', len(df_factors))
    print('结果列数:', len(df_factors.columns))
    all_factor_names = factors_calculator.get_all_factor_names()
    available_factors = sorted([col for col in df_factors.columns if col in all_factor_names])
    print('可用因子:', available_factors)
    
    # 分析因子数据
    print('\n' + '=' * 80)
    print('因子数据分析')
    print('=' * 80)
    
    nan_stats = []
    
    for factor in all_factor_names:
        if factor in df_factors.columns:
            nan_count = df_factors[factor].isna().sum()
            nan_ratio = nan_count / len(df_factors)
            nan_stats.append({
                'factor': factor,
                'nan_count': nan_count,
                'nan_ratio': nan_ratio
            })
    
    # 按照nan_ratio排序
    nan_stats.sort(key=lambda x: x['nan_ratio'], reverse=True)
    
    print('\n因子缺失值排名（前20）:')
    for stat in nan_stats[:20]:
        print(f'  {stat["factor"]}: {stat["nan_count"]} ({stat["nan_ratio"]:.2%})')
    
    # 找出第一个有效数据点
    print('\n第一个有效数据点的位置:')
    for factor in sorted(available_factors):
        valid_indices = df_factors[factor].notna()
        if valid_indices.any():
            first_valid_idx = valid_indices.idxmax()
            print(f'  {factor}: 第{first_valid_idx}行（共{len(df_factors)}行）')
            break
    
    # 绘制简单示例
    print('\n数据预览（前10行）:')
    preview_cols = ['date', 'close', 'ma5', 'ma20', 'dif', 'dea', 'macd', 'rsi1']
    preview_cols = [col for col in preview_cols if col in df_factors.columns]
    print(df_factors[preview_cols].head(10).to_string())
    
    return df_factors

def test_warmup_issue():
    """测试warmup问题"""
    print('\n' + '=' * 80)
    print('测试warmup问题')
    print('=' * 80)
    
    config = load_config()
    engine = RawEngine(config)
    
    raw_data = engine.load_all_stocks(restore_symbols=True)
    if not raw_data:
        print('没有找到数据')
        return
    
    first_stock_code = list(raw_data.keys())[0]
    df_stock = raw_data[first_stock_code].copy()
    df_stock = df_stock.sort_values('date').reset_index(drop=True)
    
    # 尝试用不同长度的数据计算因子
    print('\n测试不同数据长度的因子计算:')
    
    test_lengths = [60, 120, 200, 270, 300, 400, len(df_stock)]
    
    factors_calculator = Factors46()
    
    for length in test_lengths:
        if length > len(df_stock):
            break
            
        df_test = df_stock.iloc[:length].copy()
        print('\n数据长度:', length)
        
        df_factors = factors_calculator.calculate_all(df_test)
        
        if df_factors is not None and len(df_factors) > 0:
            # 检查因子列
            all_factor_names = factors_calculator.get_all_factor_names()
            available_factors = [col for col in all_factor_names if col in df_factors.columns]
            print(f'  可用因子: {len(available_factors)}')
            
            # 检查第一个有效因子
            for factor in sorted(available_factors):
                valid_idx = df_factors[factor].notna()
                if valid_idx.any():
                    first_valid = valid_idx.idxmax()
                    print(f'  {factor}: 第一个有效值在第{first_valid}行')
                    break
        else:
            print(f'  因子计算失败或无结果')

def main():
    # 测试单只股票因子计算
    df_factors = test_single_stock_factor_calculation()
    
    # 测试warmup问题
    test_warmup_issue()

if __name__ == '__main__':
    main()