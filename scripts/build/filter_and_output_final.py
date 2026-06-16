"""
直接使用CS数据中的stock_code的版本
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

logger = AlphaLogger('filter_and_output_final')


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("Filtering Alpha Data and Outputting Top 10 Stocks (Final)")
    logger.info("=" * 80)
    
    config = load_config()
    
    # 1. 初始化股票过滤器
    logger.info("Initializing stock filter...")
    stock_filter = StockFilter(config)
    stock_filter.load_stock_info()
    logger.info(f"Loaded {len(stock_filter.stock_info_cache)} stock info entries")
    
    # 2. 加载最新的CS数据
    logger.info("Loading latest CS data...")
    cs_dir = Path('storage/cs/daily')
    cs_files = sorted(cs_dir.glob('**/data.parquet'), key=lambda p: p.stat().st_mtime, reverse=True)
    
    if not cs_files:
        logger.error("No CS data found!")
        return False
    
    latest_cs = cs_files[0]
    logger.info(f"Loading CS file: {latest_cs}")
    
    df_cs = pl.read_parquet(latest_cs)
    logger.info(f"CS data shape: {df_cs.shape}")
    
    # 3. 加载最新的Alpha数据
    logger.info("Loading latest alpha scores...")
    alpha_dir = Path('storage/models/output/daily/alpha')
    alpha_files = sorted(alpha_dir.glob('alpha_scores_*.parquet'), key=lambda p: p.stat().st_mtime, reverse=True)
    
    if not alpha_files:
        logger.error("No alpha files found!")
        return False
    
    df_alpha = pl.read_parquet(alpha_files[0])
    logger.info(f"Alpha data shape: {df_alpha.shape}")
    
    # 4. 将两者都转为pandas
    cs_pd = df_cs.to_pandas()
    alpha_pd = df_alpha.to_pandas()
    
    # 5. 获取最新日期
    if 'date' in cs_pd.columns:
        cs_pd['date'] = pd.to_datetime(cs_pd['date'])
        latest_date = cs_pd['date'].max()
        cs_latest = cs_pd[cs_pd['date'] == latest_date].copy()
        logger.info(f"Latest date in CS: {latest_date}")
    else:
        cs_latest = cs_pd
    
    if 'date' in alpha_pd.columns:
        alpha_pd['date'] = pd.to_datetime(alpha_pd['date'])
        latest_date_alpha = alpha_pd['date'].max()
        alpha_latest = alpha_pd[alpha_pd['date'] == latest_date_alpha].copy()
        logger.info(f"Latest date in alpha: {latest_date_alpha}")
    else:
        alpha_latest = alpha_pd
    
    # 6. 创建symbol_index到alpha_score的映射
    logger.info("Creating alpha score map...")
    alpha_map = {}
    if 'symbol_index' in alpha_latest.columns and 'alpha_score' in alpha_latest.columns:
        for _, row in alpha_latest.iterrows():
            idx = int(row['symbol_index'])
            score = float(row['alpha_score'])
            alpha_map[idx] = score
    
    logger.info(f"Alpha map size: {len(alpha_map)}")
    
    # 7. 处理CS数据中的每个股票
    logger.info("Processing and filtering stocks...")
    
    output_data = []
    
    for _, row in cs_latest.iterrows():
        stock_code = row.get('stock_code')
        
        if not stock_code:
            continue
            
        # 检查是否应该过滤
        if not stock_filter.should_keep_stock(stock_code):
            continue
        
        # 获取股票名称
        stock_name = stock_filter.get_stock_name(stock_code) or stock_code
        
        # 获取alpha分数
        alpha_score = 0.0001
        if 'symbol_index' in row:
            idx = int(row['symbol_index'])
            if idx in alpha_map:
                alpha_score = alpha_map[idx]
        
        output_data.append({
            'date': pd.Timestamp.now().strftime('%Y-%m-%d'),
            'stock_code': stock_code,
            'stock_name': stock_name,
            'alpha_score': alpha_score,
        })
    
    if not output_data:
        logger.error("No valid stocks found!")
        return False
    
    # 8. 排序并选择Top10
    output_df = pd.DataFrame(output_data)
    output_df_sorted = output_df.sort_values('alpha_score', ascending=False).head(10).copy()
    output_df_sorted['weight'] = 1.0 / len(output_df_sorted)
    
    # 9. 输出到控制台
    print()
    print("=" * 80)
    print("Top 10 Stocks (Filtered - No ST, No Beijing, No Suspended)")
    print("=" * 80)
    print(output_df_sorted.to_string(index=False))
    print("=" * 80)
    print()
    
    # 10. 保存到文件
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
    
    # 11. 统计信息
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
