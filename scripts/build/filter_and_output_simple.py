"""
简化版本的Top10输出脚本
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

logger = AlphaLogger('filter_and_output_simple')


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("Filtering Alpha Data and Outputting Top 10 Stocks (Simplified)")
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
    
    alpha_files = sorted(output_dir.glob('alpha_scores_*.parquet'))
    latest_alpha = max(alpha_files, key=lambda p: p.stat().st_mtime)
    logger.info(f"Loading alpha file: {latest_alpha.name}")
    
    # 读取数据
    df = pl.read_parquet(latest_alpha)
    logger.info(f"Loaded alpha data shape: {df.shape}")
    
    # 3. 获取最新日期的数据
    logger.info("Processing data...")
    if 'date' in df.columns:
        # 分组找每个symbol的最新日期
        pass
    
    # 获取alpha列名
    alpha_col = 'alpha_score'
    if alpha_col not in df.columns:
        logger.error(f"Column {alpha_col} not found!")
        return False
    
    # 4. 获取所有合规的股票代码
    filtered_codes = set(stock_filter.get_filtered_stock_list())
    logger.info(f"Filtered valid stocks: {len(filtered_codes)}")
    
    # 5. 直接处理，先创建一个从symbol_index到stock_code的快速映射
    # 先找symbol_map文件
    map_file = Path('storage/raw/symbol_map.json')
    symbol_map = {}
    if map_file.exists():
        import json
        with open(map_file, 'r') as f:
            map_data = json.load(f)
            symbol_map = map_data.get('index_to_symbol', {})
    logger.info(f"Symbol map size: {len(symbol_map)}")
    
    # 6. 处理数据，获取最新日期的记录
    logger.info("Extracting latest records...")
    # 先转换为pandas
    df_pd = df.to_pandas()
    
    # 找到最新日期
    if 'date' in df_pd.columns:
        df_pd['date'] = pd.to_datetime(df_pd['date'])
        latest_date = df_pd['date'].max()
        latest_df = df_pd[df_pd['date'] == latest_date].copy()
        logger.info(f"Latest date: {latest_date}, data shape: {latest_df.shape}")
    else:
        latest_df = df_pd
    
    # 7. 准备输出列表
    output_data = []
    
    for _, row in latest_df.iterrows():
        idx = int(row['symbol_index'])
        score = float(row['alpha_score'])
        
        # 尝试获取股票代码
        code = None
        if idx in symbol_map:
            code = symbol_map[str(idx)]
        else:
            # 尝试从stock_filter中找到匹配的
            pass
        
        if not code:
            # 跳过
            continue
        
        # 检查是否应该保留
        if not stock_filter.should_keep_stock(code):
            continue
        
        # 获取股票名称
        name = stock_filter.get_stock_name(code) or code
        
        output_data.append({
            'date': pd.Timestamp.now().strftime('%Y-%m-%d'),
            'stock_code': code,
            'stock_name': name,
            'alpha_score': score,
        })
        
        # 限制数量
        if len(output_data) >= 2000:
            break
    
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
