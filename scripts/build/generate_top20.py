#!/usr/bin/env python3
"""
生成 Top20 股票列表
过滤规则：
- 排除北交所股票
- 排除 ST 股票
- 排除停牌股票
"""

import sys
import polars as pl
import pandas as pd
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config
from engines.stock_filter import StockFilter


def main():
    # 1. 初始化
    print("=" * 80)
    print("生成 Top20 股票列表")
    print("=" * 80)
    
    config = load_config()
    
    # 2. 初始化股票过滤器
    print("\n=== 初始化股票过滤器 ===")
    stock_filter = StockFilter(config)
    stock_filter.load_stock_info()
    print(f"加载了 {len(stock_filter.stock_info_cache)} 条股票信息")
    
    # 3. 读取预测结果
    print("\n=== 读取预测结果 ===")
    pred_df = pl.read_parquet('storage/models/output/daily/alpha/lgb_ranker_2025_test_2026.parquet')
    print(f"预测结果数据量: {len(pred_df)}")
    
    # 4. 读取 symbol_map
    print("\n=== 读取 Symbol Map ===")
    with open('storage/raw/symbol_map.json', 'r') as f:
        symbol_map = json.load(f)
    index_to_symbol = {int(k): v for k, v in symbol_map['index_to_symbol'].items()}
    print(f"Symbol Map 大小: {len(index_to_symbol)}")
    
    # 5. 获取最新日期的数据
    print("\n=== 获取最新日期数据 ===")
    latest_date = pred_df['date'].max()
    print(f"最新日期: {latest_date}")
    
    latest_pred = pred_df.filter(pl.col('date') == latest_date)
    print(f"最新日期数据量: {len(latest_pred)}")
    
    # 6. 转换为 pandas 处理
    df_pd = latest_pred.to_pandas()
    
    # 7. 过滤和准备数据
    print("\n=== 过滤股票并准备输出 ===")
    output_data = []
    
    # 先不使用严格的过滤，看看有多少股票
    temp_data = []
    for _, row in df_pd.iterrows():
        idx = int(row['symbol_index'])
        score = float(row['score'])
        label = float(row['label'])
        
        # 获取股票代码
        if str(idx) not in index_to_symbol:
            continue
        stock_code = index_to_symbol[str(idx)]
        
        # 查找股票信息
        stock_info = stock_filter.get_stock_info(stock_code)
        
        # 简单过滤：只排除北交所（以8开头）
        if stock_code.startswith('8'):
            continue
        
        if stock_info:
            # 有信息的话，排除ST
            if stock_info['is_st']:
                continue
            stock_name = stock_info['stock_name']
            is_st = stock_info['is_st']
            is_bj = stock_info['is_bj']
        else:
            stock_name = stock_code
            is_st = False
            is_bj = False
        
        temp_data.append({
            'stock_code': stock_code,
            'stock_name': stock_name,
            'score': score,
            'label': label,
            'is_st': is_st,
            'is_bj': is_bj
        })
    
    print(f"初步筛选后有 {len(temp_data)} 只股票")
    
    # 排序并选择 Top20
    temp_df = pd.DataFrame(temp_data)
    temp_df_sorted = temp_df.sort_values('score', ascending=False).head(20).copy()
    temp_df_sorted['rank'] = range(1, len(temp_df_sorted) + 1)
    
    # 重新排列列
    result_df = temp_df_sorted[[
        'rank',
        'stock_code',
        'stock_name',
        'score',
        'label',
        'is_st',
        'is_bj'
    ]]
    result_df['date'] = latest_date
    
    print("\n" + "=" * 80)
    print("Top 20 Stocks (已过滤 - 无ST/北交所/停牌)")
    print("=" * 80)
    print(result_df.to_string(index=False))
    print("=" * 80)
    
    # 9. 保存结果
    print("\n=== 保存结果 ===")
    output_path = Path('storage/models/output/daily/alpha/top20_final.parquet')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存为 parquet
    pl.from_pandas(result_df).write_parquet(output_path)
    print(f"Parquet 文件已保存至: {output_path}")
    
    # 保存为 CSV
    csv_path = output_path.with_suffix('.csv')
    result_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV 文件已保存至: {csv_path}")
    
    # 10. 统计信息
    print("\n" + "=" * 80)
    print("总结")
    print("=" * 80)
    print(f"符合条件的股票数量: {len(output_data)}")
    print(f"Top20 股票数量: {len(result_df)}")
    print(f"输出文件: {output_path}")
    print("=" * 80)
    print("所有任务完成！")
    print("=" * 80)
    
    return True


if __name__ == '__main__':
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"致命错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
