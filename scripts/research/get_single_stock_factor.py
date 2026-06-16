import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from utils.config import load_config
from engines.raw_engine import RawEngine
from engines.factors_46 import FACTOR_LIST
from engines.symbol_map_manager import SymbolMapManager
from utils.logger import AlphaLogger

logger = AlphaLogger('single_stock_factor')

def get_stock_factor_on_date(target_date_str, symbol_index=0):
    config = load_config()
    raw_engine = RawEngine(config)
    symbol_manager = SymbolMapManager(config)
    
    # 加载数据（不还原symbol）
    raw_data = raw_engine.load_all_stocks(restore_symbols=False)
    if not raw_data or symbol_index not in raw_data:
        print(f"Error: Stock index {symbol_index} not found")
        return None
    
    df = raw_data[symbol_index].copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # 添加stock_code列（方便因子计算）
    stock_code = symbol_manager.get_symbol(symbol_index)
    df['stock_code'] = stock_code
    
    # 临时保存为polars格式
    import polars as pl
    df_polars = pl.from_pandas(df)
    
    # 直接调用factors_46计算
    from engines.factors_46 import compute_all_factors
    df_factors_polars = compute_all_factors(df_polars)
    df_factors = df_factors_polars.to_pandas()
    
    # 筛选目标日期
    target_date = pd.to_datetime(target_date_str)
    result = df_factors[df_factors['date'] == target_date].copy()
    
    if len(result) == 0:
        print(f"No data found for {target_date_str}")
        return None, None, None
    
    # 获取所有因子值
    factor_values = {}
    for factor in FACTOR_LIST:
        if factor in result.columns:
            val = result[factor].iloc[0]
            if isinstance(val, float) and np.isnan(val):
                factor_values[factor] = 'NaN'
            else:
                factor_values[factor] = val
        else:
            factor_values[factor] = 'N/A'
    
    return stock_code, result, factor_values

def main():
    print("=" * 80)
    print("单股票因子计算")
    print("=" * 80)
    
    target_date = '2025-12-31'
    symbol_index = 0
    
    stock_code, df_result, factor_values = get_stock_factor_on_date(target_date, symbol_index)
    
    if stock_code:
        print(f"\n股票代码: {stock_code} (symbol_index: {symbol_index})")
        print(f"目标日期: {target_date}")
        print(f"\n原始数据预览:")
        print(df_result[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']])
        
        print(f"\n" + "=" * 80)
        print(f"全部46个因子数值 ({target_date}):")
        print("=" * 80)
        
        for i, (factor, value) in enumerate(factor_values.items(), 1):
            if isinstance(value, float):
                print(f"{i:2d}. {factor:15s}: {value:12.4f}")
            else:
                print(f"{i:2d}. {factor:15s}: {value:12}")
        
        print(f"\n总计: {len([v for v in factor_values.values() if v != 'N/A'])} 个因子有值")

if __name__ == '__main__':
    main()