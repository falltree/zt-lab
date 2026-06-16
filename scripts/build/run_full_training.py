"""
完整的多周期Alpha训练和输出脚本
功能：
- 使用多周期Alpha Factory训练
- 计算IC
- 输出过滤后的Top10股票（不含ST、停牌、北交所）
"""

import sys
import pandas as pd
import numpy as np
import polars as pl
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import AlphaLogger
from utils.config import load_config
from trainhub import TrainHub
from engines.stock_filter import StockFilter
from engines.symbol_map_manager import SymbolMapManager

logger = AlphaLogger('full_train_and_output')


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("Starting Multi-Frequency Alpha Training and Output")
    logger.info("=" * 80)
    
    # 加载配置
    config = load_config()
    
    # 初始化股票过滤器
    logger.info("Initializing stock filter...")
    stock_filter = StockFilter(config)
    stock_filter.load_stock_info()
    logger.info(f"Loaded {len(stock_filter.stock_info_cache)} stock info entries")
    
    # 初始化TrainHub
    logger.info("Initializing TrainHub...")
    th = TrainHub(config)
    
    # 运行多周期Alpha Factory
    logger.info("Running Multi-Frequency Alpha Factory...")
    result = th.run(mode='alpha_factory_multi')
    
    if result is None:
        logger.error("Alpha Factory failed!")
        return False
    
    logger.info("Alpha Factory completed successfully!")
    logger.info(f"Final alpha IC: {result.get('ic', 'N/A')}")
    logger.info(f"Final alpha IR: {result.get('ir', 'N/A')}")
    
    # 获取最终Alpha数据
    final_alpha = result.get('final_alpha')
    if final_alpha is None:
        logger.error("No final alpha data found!")
        return False
    
    # 加载原始CS数据用于对齐
    logger.info("Loading CS data for alignment...")
    cs_data = th.loader.load_cs_data(periods=['daily'])
    daily_df = cs_data.get('daily')
    
    if daily_df is None:
        logger.error("No daily CS data found!")
        return False
    
    # 转换为pandas并确保有必要的列
    df = daily_df.to_pandas()
    
    if 'date' not in df.columns:
        logger.error("No date column found in CS data!")
        return False
    
    # 获取最新日期
    latest_date = df['date'].max()
    logger.info(f"Latest date in data: {latest_date}")
    
    # 准备Alpha数据用于输出
    logger.info("Preparing alpha output...")
    
    # 获取最终Alpha的最新日期数据
    alpha_df = final_alpha.reset_index()
    if not {'date', 'symbol_index'}.issubset(alpha_df.columns):
        # 尝试恢复索引
        if isinstance(final_alpha.index, pd.MultiIndex):
            alpha_df = final_alpha.reset_index()
        else:
            logger.error("Invalid alpha index format!")
            return False
    
    # 从symbol_index获取股票代码
    logger.info("Mapping symbol indices to stock codes...")
    symbol_manager = SymbolMapManager(config)
    
    if len(symbol_manager.index_to_symbol) == 0:
        logger.warning("Symbol map is empty, trying to build...")
        # 尝试从CS数据中获取股票代码
        if 'stock_code' in df.columns:
            unique_codes = df['stock_code'].unique()
            symbol_manager.register_symbols(unique_codes)
        else:
            logger.error("Cannot build symbol map!")
            return False
    
    # 添加股票代码列
    alpha_df['stock_code'] = alpha_df['symbol_index'].apply(
        lambda idx: symbol_manager.get_symbol(idx)
    )
    
    # 过滤最新日期
    latest_alpha = alpha_df[alpha_df['date'] == latest_date].copy()
    logger.info(f"Latest alpha data shape: {latest_alpha.shape}")
    
    if len(latest_alpha) == 0:
        logger.warning("No data for latest date, using all data...")
        latest_alpha = alpha_df.copy()
    
    # 应用股票过滤
    logger.info("Applying stock filter...")
    
    # 添加股票名称
    latest_alpha['stock_name'] = latest_alpha['stock_code'].apply(
        stock_filter.get_stock_name
    )
    
    # 添加过滤标志
    latest_alpha['should_keep'] = latest_alpha['stock_code'].apply(
        stock_filter.should_keep_stock
    )
    
    # 过滤
    filtered_alpha = latest_alpha[latest_alpha['should_keep']].copy()
    logger.info(f"After filtering: {len(latest_alpha)} -> {len(filtered_alpha)} stocks")
    
    # 确保有alpha_score列
    if 'alpha_score' not in filtered_alpha.columns and len(filtered_alpha.columns) > 2:
        # 假设最后一列是alpha
        filtered_alpha['alpha_score'] = filtered_alpha.iloc[:, -1]
    
    # 排序并选择Top10
    if 'alpha_score' in filtered_alpha.columns:
        filtered_alpha_sorted = filtered_alpha.sort_values('alpha_score', ascending=False).head(10).copy()
    else:
        logger.warning("No alpha_score column found, using default sorting...")
        filtered_alpha_sorted = filtered_alpha.head(10).copy()
    
    # 添加权重（等权）
    filtered_alpha_sorted['weight'] = 1.0 / len(filtered_alpha_sorted)
    
    # 准备输出
    output_columns = [
        'date',
        'stock_code',
        'stock_name',
        'alpha_score',
        'weight',
        'symbol_index'
    ]
    
    # 只保留存在的列
    available_columns = [c for c in output_columns if c in filtered_alpha_sorted.columns]
    top10_stocks = filtered_alpha_sorted[available_columns].copy()
    
    # 输出Top10到控制台
    logger.info("=" * 80)
    logger.info("Top 10 Stocks (Filtered)")
    logger.info("=" * 80)
    print("\n" + top10_stocks.to_string(index=False))
    print()
    
    # 保存到文件
    output_dir = Path('storage/models/output/daily/stocks')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = output_dir / f"top10_stocks_filtered_{timestamp}.csv"
    
    top10_stocks.to_csv(output_file, index=False, encoding='utf-8-sig')
    logger.info(f"Top 10 stocks saved to: {output_file}")
    
    # 保存完整的过滤后Alpha
    full_output_file = output_dir / f"alpha_filtered_{timestamp}.csv"
    filtered_alpha.to_csv(full_output_file, index=False, encoding='utf-8-sig')
    logger.info(f"Full filtered alpha saved to: {full_output_file}")
    
    # 打印统计信息
    logger.info("=" * 80)
    logger.info("Training Summary")
    logger.info("=" * 80)
    logger.info(f"Total stocks in data: {len(latest_alpha)}")
    logger.info(f"Filtered out: {len(latest_alpha) - len(filtered_alpha)} stocks")
    logger.info(f"Valid stocks: {len(filtered_alpha)}")
    logger.info(f"Top10 saved: {len(top10_stocks)}")
    logger.info(f"Final IC: {result.get('ic', 'N/A')}")
    logger.info(f"Final IR: {result.get('ir', 'N/A')}")
    
    logger.info("=" * 80)
    logger.info("All tasks completed successfully!")
    logger.info("=" * 80)
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
