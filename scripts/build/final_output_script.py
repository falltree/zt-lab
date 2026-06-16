"""
最终的工作版本 - 使用symbol_map
"""

import sys
import pandas as pd
import polars as pl
from pathlib import Path
from datetime import datetime
import json

sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import AlphaLogger
from utils.config import load_config
from engines.stock_filter import StockFilter

logger = AlphaLogger('final_output')

def main():
    logger.info("=" * 80)
    logger.info("Final Output Script - Working Version")
    logger.info("=" * 80)
    
    config = load_config()
    
    # 1. 初始化股票过滤
    logger.info("Initializing stock filter...")
    stock_filter = StockFilter(config)
    stock_filter.load_stock_info()
    logger.info(f"Loaded {len(stock_filter.stock_info_cache)} stock info entries")
    
    # 2. 加载symbol_map
    logger.info("Loading symbol map...")
    symbol_map_file = Path('storage/raw/symbol_map.json')
    symbol_map = {}
    if symbol_map_file.exists():
        with open(symbol_map_file, 'r') as f:
            data = json.load(f)
            symbol_map = data.get('index_to_symbol', {})
        logger.info(f"Symbol map size: {len(symbol_map)}")
    else:
        logger.error("Symbol map not found!")
        return False
    
    # 3. 加载Alpha数据
    logger.info("Loading alpha data...")
    alpha_dir = Path('storage/models/output/daily/alpha')
    alpha_files = sorted(alpha_dir.glob('alpha_scores_*.parquet'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not alpha_files:
        logger.error("No alpha files found!")
        return False
    
    df_alpha = pl.read_parquet(alpha_files[0])
    logger.info(f"Alpha data shape: {df_alpha.shape}")
    
    # 转换为pandas
    alpha_pd = df_alpha.to_pandas()
    
    # 4. 获取最新日期数据
    if 'date' in alpha_pd.columns:
        alpha_pd['date'] = pd.to_datetime(alpha_pd['date'])
        latest_date = alpha_pd['date'].max()
        latest_alpha = alpha_pd[alpha_pd['date'] == latest_date].copy()
        logger.info(f"Latest date: {latest_date}")
    else:
        latest_alpha = alpha_pd
    
    logger.info(f"Latest alpha data shape: {latest_alpha.shape}")
    
    # 5. 处理和过滤
    logger.info("Processing and filtering...")
    
    output_data = []
    
    for idx, row in latest_alpha.iterrows():
        # 获取symbol_index
        symbol_idx = int(row['symbol_index'])
        
        # 获取股票代码
        stock_code = symbol_map.get(str(symbol_idx))
        if not stock_code:
            # 尝试不带前缀
            continue
        
        # 检查是否应该保留
        if not stock_filter.should_keep_stock(stock_code):
            continue
        
        # 获取股票名称
        stock_name = stock_filter.get_stock_name(stock_code) or stock_code
        
        # 获取alpha分数
        alpha_score = float(row['alpha_score'])
        
        output_data.append({
            'date': pd.Timestamp.now().strftime('%Y-%m-%d'),
            'stock_code': stock_code,
            'stock_name': stock_name,
            'alpha_score': alpha_score,
            'symbol_index': symbol_idx
        })
    
    logger.info(f"Found {len(output_data)} valid stocks")
    
    # 6. 排序并选择Top10
    output_df = pd.DataFrame(output_data)
    output_df_sorted = output_df.sort_values('alpha_score', ascending=False).head(10).copy()
    output_df_sorted['weight'] = 1.0 / len(output_df_sorted)
    
    # 7. 输出到控制台
    print()
    print("=" * 80)
    print("Top 10 Stocks (Filtered - No ST, No Beijing, No Suspended)")
    print("=" * 80)
    print(output_df_sorted.to_string(index=False))
    print("=" * 80)
    print()
    
    # 8. 保存到文件
    final_output_dir = Path('storage/models/output/daily/stocks')
    final_output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = final_output_dir / f"top10_stocks_filtered_{timestamp}.csv"
    
    output_df_sorted.to_csv(output_file, index=False, encoding='utf-8-sig')
    logger.info(f"Top 10 stocks saved to: {output_file}")
    
    # 保存完整的过滤后Alpha
    full_output_file = final_output_dir / f"alpha_filtered_{timestamp}.csv"
    output_df.to_csv(full_output_file, index=False, encoding='utf-8-sig')
    logger.info(f"Full filtered alpha saved to: {full_output_file}")
    
    # 9. 统计信息
    logger.info("=" * 80)
    logger.info("Summary")
    logger.info("=" * 80)
    logger.info(f"Valid stocks processed: {len(output_df)}")
    logger.info(f"Top 10 stocks selected: {len(output_df_sorted)}")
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
