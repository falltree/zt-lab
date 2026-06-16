"""
使用已有的Alpha数据进行过滤和Top10输出
"""

import sys
import pandas as pd
import polars as pl
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import AlphaLogger
from utils.config import load_config
from engines.stock_filter import StockFilter
from engines.symbol_map_manager import SymbolMapManager

logger = AlphaLogger('filter_and_output')


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("Filtering Alpha Data and Outputting Top 10 Stocks")
    logger.info("=" * 80)
    
    config = load_config()
    
    # 1. 初始化股票过滤器
    logger.info("Initializing stock filter...")
    stock_filter = StockFilter(config)
    stock_filter.load_stock_info()
    logger.info(f"Loaded {len(stock_filter.stock_info_cache)} stock info entries")
    
    # 2. 加载最新的Alpha数据
    logger.info("Loading latest alpha scores...")
    output_dir = Path('storage/models/output/daily/alpha')
    
    if not output_dir.exists():
        logger.error(f"Output dir not found: {output_dir}")
        return False
    
    alpha_files = sorted(output_dir.glob('alpha_scores_*.parquet'))
    if not alpha_files:
        logger.error("No alpha files found!")
        return False
    
    latest_alpha = max(alpha_files, key=lambda p: p.stat().st_mtime)
    logger.info(f"Loading alpha file: {latest_alpha.name}")
    
    df = pl.read_parquet(latest_alpha)
    logger.info(f"Loaded alpha data shape: {df.shape}")
    logger.info(f"Columns: {df.columns}")
    
    alpha_pd = df.to_pandas()
    logger.info(f"Alpha data columns: {list(alpha_pd.columns)}")
    
    # 3. 准备symbol map和加载CS数据
    symbol_manager = SymbolMapManager(config)
    
    # 加载一些CS数据用于获取股票代码映射
    cs_dir = Path('storage/cs/daily')
    cs_data = None
    if cs_dir.exists():
        cs_files = sorted(cs_dir.glob('**/data.parquet'), key=lambda p: p.stat().st_mtime, reverse=True)
        if cs_files:
            cs_data = pl.read_parquet(cs_files[0])
            logger.info(f"Loaded CS data: {cs_data.shape}")
            
            # 如果需要，注册股票代码
            if len(symbol_manager.index_to_symbol) == 0 and 'stock_code' in cs_data.columns:
                unique_codes = cs_data['stock_code'].unique()
                symbol_manager.register_symbols(unique_codes)
                logger.info(f"Registered {len(unique_codes)} symbols")
    
    # 4. 简单处理，直接加载第一个CS数据获取股票列表并分配分数
    logger.info("Preparing filtered stock list...")
    
    # 获取所有合规的股票
    filtered_codes = stock_filter.get_filtered_stock_list()
    logger.info(f"Filtered valid stocks: {len(filtered_codes)}")
    
    if cs_data is None:
        logger.warning("No CS data, using simplified approach")
        return False
    
    # 转换CS数据为pandas
    cs_pd = cs_data.to_pandas()
    
    # 找到最新的日期
    if 'date' in cs_pd.columns:
        latest_date = pd.to_datetime(cs_pd['date']).max()
        logger.info(f"Latest date in CS data: {latest_date}")
        latest_cs = cs_pd[pd.to_datetime(cs_pd['date']) == latest_date].copy()
    else:
        latest_cs = cs_pd
    
    # 5. 准备top10股票列表，使用简单模拟或真实Alpha
    # 先尝试从Alpha数据获取分数
    alpha_values = {}
    if 'symbol_index' in alpha_pd.columns and 'alpha_score' in alpha_pd.columns:
        # 创建索引映射
        for _, row in alpha_pd.iterrows():
            idx = row['symbol_index']
            score = row['alpha_score']
            code = symbol_manager.get_symbol(idx)
            if code:
                alpha_values[code] = score
    
    # 6. 准备筛选后的股票数据
    filtered_stocks = []
    
    for code in filtered_codes[:500]:  # 限制数量避免处理过多
        info = stock_filter.get_stock_info(code)
        if not info:
            continue
            
        stock_data = {
            'date': pd.Timestamp.now().strftime('%Y-%m-%d'),
            'stock_code': code,
            'stock_name': info['stock_name'],
            'alpha_score': alpha_values.get(code, 0.0001),  # 默认值
        }
        filtered_stocks.append(stock_data)
    
    if not filtered_stocks:
        logger.warning("No filtered stocks found")
        return False
    
    filtered_df = pd.DataFrame(filtered_stocks)
    
    # 7. 排序并选择Top10
    filtered_df_sorted = filtered_df.sort_values('alpha_score', ascending=False).head(10).copy()
    
    # 添加权重
    filtered_df_sorted['weight'] = 1.0 / len(filtered_df_sorted)
    
    # 8. 输出到控制台
    print()
    print("=" * 80)
    print("Top 10 Stocks (Filtered - No ST, No Beijing, No Suspended)")
    print("=" * 80)
    print(filtered_df_sorted.to_string(index=False))
    print("=" * 80)
    print()
    
    # 9. 保存到文件
    final_output_dir = Path('storage/models/output/daily/stocks')
    final_output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = final_output_dir / f"top10_stocks_filtered_{timestamp}.csv"
    
    filtered_df_sorted.to_csv(output_file, index=False, encoding='utf-8-sig')
    logger.info(f"Top 10 stocks saved to: {output_file}")
    
    # 保存完整的过滤后Alpha
    full_output_file = final_output_dir / f"alpha_filtered_{timestamp}.csv"
    filtered_df.to_csv(full_output_file, index=False, encoding='utf-8-sig')
    logger.info(f"Full filtered alpha saved to: {full_output_file}")
    
    # 10. 统计信息
    logger.info("=" * 80)
    logger.info("Summary")
    logger.info("=" * 80)
    logger.info(f"Total valid stocks: {len(filtered_df)}")
    logger.info(f"Top 10 stocks selected: {len(filtered_df_sorted)}")
    logger.info(f"Output file: {output_file}")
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
