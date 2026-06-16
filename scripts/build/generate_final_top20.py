#!/usr/bin/env python3
"""
生成 Top20 股票列表 - 基于2026-04-30数据
使用 lgb_ranker_top20_202604.parquet 作为基础，但是会进行严格过滤
如果不够，会尝试获取更多数据
过滤规则：
- 排除北交所股票（以8开头）
- 排除ST股票（名称包含ST或*ST）
"""

import sys
import polars as pl
import pandas as pd
import re
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config
from engines.stock_filter import StockFilter


def is_st_stock(stock_name: str) -> bool:
    """判断是否ST股票"""
    if not stock_name:
        return False
    clean_name = stock_name.replace(' ', '')
    st_patterns = [
        r'^ST',
        r'^\*ST',
        r'ST$',
        r'\*ST$',
        r'退',
        r'PT'
    ]
    for pattern in st_patterns:
        if re.search(pattern, clean_name):
            return True
    return False


def get_stock_name_from_tdx(stock_code: str, stock_filter: StockFilter) -> str:
    """从通达信数据获取股票名称"""
    # 尝试不同的代码格式
    codes_to_try = [stock_code]
    if not stock_code.startswith(('SH', 'SZ', 'BJ')):
        codes_to_try.extend([
            f'SH{stock_code}',
            f'SZ{stock_code}',
            f'BJ{stock_code}'
        ])
    
    for code in codes_to_try:
        info = stock_filter.get_stock_info(code)
        if info:
            return info['stock_name']
    
    return stock_code


def main():
    print("=" * 80)
    print("生成 Top20 股票列表 - 基于2026-04-30数据")
    print("=" * 80)

    # 1. 初始化股票过滤器
    print("\n=== 初始化股票过滤器 ===")
    config = load_config()
    stock_filter = StockFilter(config)
    stock_filter.load_stock_info()
    print(f"加载了 {len(stock_filter.stock_info_cache)} 条股票信息")

    # 2. 读取4月30日的预测结果
    print("\n=== 读取预测结果 (2026-04-30) ===")
    
    # 首先检查 lgb_ranker_top20_202604.parquet
    pred_file = 'storage/models/output/daily/alpha/lgb_ranker_top20_202604.parquet'
    if Path(pred_file).exists():
        pred_df = pl.read_parquet(pred_file)
        print(f"读取 {pred_file}: {len(pred_df)} 条数据")
        date_str = str(pred_df['date'][0]).split('T')[0]
        print(f"日期: {date_str}")
    else:
        print(f"{pred_file} 不存在！")
        return False

    # 3. 处理所有数据
    print("\n=== 处理数据 ===")
    all_candidates = []
    
    # 读取 lgb_ranker_top20_202604.parquet 的所有20条
    for row in pred_df.iter_rows(named=True):
        stock_code = row['stock_code']
        score = row['score']
        
        # 获取股票名称
        stock_name = get_stock_name_from_tdx(stock_code, stock_filter)
        
        all_candidates.append({
            'stock_code': stock_code,
            'stock_name': stock_name,
            'score': score
        })

    # 4. 过滤
    print("\n=== 过滤股票 ===")
    filtered = []
    for stock in all_candidates:
        # 排除北交所
        if stock['stock_code'].startswith('8'):
            print(f"  排除北交所: {stock['stock_code']} {stock['stock_name']}")
            continue
        
        # 排除ST
        if is_st_stock(stock['stock_name']):
            print(f"  排除ST: {stock['stock_code']} {stock['stock_name']}")
            continue
        
        filtered.append(stock)

    print(f"  过滤后剩下: {len(filtered)} 只股票")

    # 5. 如果过滤后不够20，从 lgb_ranker_2025_test_2026.parquet 找更多
    if len(filtered) < 20:
        print("\n=== 过滤后不够20，尝试从更多数据获取 ===")
        more_pred_file = 'storage/models/output/daily/alpha/lgb_ranker_2025_test_2026.parquet'
        if Path(more_pred_file).exists():
            more_df = pl.read_parquet(more_pred_file)
            print(f"读取 {more_pred_file}: {len(more_df)} 条数据")
            
            # 获取symbol_map
            with open('storage/raw/symbol_map.json', 'r') as f:
                symbol_map = json.load(f)
                index_to_symbol = {int(k): v for k, v in symbol_map['index_to_symbol'].items()}
            
            # 获取最新日期
            latest_date_more = more_df['date'].max()
            latest_pred_more = more_df.filter(pl.col('date') == latest_date_more)
            
            # 处理
            for row in latest_pred_more.sort('score', descending=True).iter_rows(named=True):
                symbol_idx = row['symbol_index']
                if symbol_idx not in index_to_symbol:
                    continue
                stock_code = index_to_symbol[symbol_idx]
                
                # 跳过已经在filtered中的
                if any(s['stock_code'] == stock_code for s in filtered):
                    continue
                
                score = row['score']
                stock_name = get_stock_name_from_tdx(stock_code, stock_filter)
                
                # 过滤
                if stock_code.startswith('8'):
                    continue
                if is_st_stock(stock_name):
                    continue
                
                filtered.append({
                    'stock_code': stock_code,
                    'stock_name': stock_name,
                    'score': score
                })
                
                if len(filtered) >= 20:
                    break
    
    print(f"最终候选: {len(filtered)} 只股票")

    # 6. 排序并选择 Top20
    result_df = pd.DataFrame(filtered)
    result_df_sorted = result_df.sort_values('score', ascending=False).head(20).copy()
    result_df_sorted['rank'] = range(1, len(result_df_sorted) + 1)
    result_df_sorted['date'] = pred_df['date'][0]

    # 重新排列列
    final_df = result_df_sorted[[
        'rank',
        'stock_code',
        'stock_name',
        'score',
        'date'
    ]]

    print("\n" + "=" * 80)
    print(f"🏆 Top 20 股票（2026-04-30，已排除ST和北交所）")
    print("=" * 80)
    print(final_df.to_string(index=False))
    print("=" * 80)

    # 7. 保存结果
    print("\n=== 保存结果 ===")
    output_path = Path('storage/models/output/daily/alpha/top20_final.parquet')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存为 parquet
    pl.from_pandas(final_df).write_parquet(output_path)
    print(f"Parquet 文件已保存至: {output_path}")

    # 保存为 CSV
    csv_path = output_path.with_suffix('.csv')
    final_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV 文件已保存至: {csv_path}")

    print("\n" + "=" * 80)
    print("完成！")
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
