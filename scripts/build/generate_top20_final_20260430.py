#!/usr/bin/env python3
"""
生成 Top20 股票列表 - 基于2026-04-30最新数据
使用 lgb_ranker_top20_202604.parquet
过滤规则：
- 排除北交所股票（以8开头）
- 排除ST股票（名称包含ST或*ST）
"""

import sys
import polars as pl
import pandas as pd
import re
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
    pred_df = pl.read_parquet('storage/models/output/daily/alpha/lgb_ranker_top20_202604.parquet')
    print(f"预测结果数据量: {len(pred_df)}")
    print(f"日期范围: {pred_df['date'].min()} 到 {pred_df['date'].max()}")

    # 3. 处理每一行数据
    print("\n=== 处理数据 ===")
    result_data = []
    for row in pred_df.iter_rows(named=True):
        stock_code = row['stock_code']
        score = row['score']

        # 排除北交所
        if stock_code.startswith('8'):
            continue

        # 获取股票信息
        stock_info = stock_filter.get_stock_info(stock_code)
        
        if stock_info:
            stock_name = stock_info['stock_name']
            is_st = stock_info['is_st']
            is_bj = stock_info['is_bj']
        else:
            # 如果StockFilter找不到，尝试其他方式
            # 先尝试带前缀的代码
            for prefix in ['SH', 'SZ', 'BJ']:
                full_code = f"{prefix}{stock_code}"
                if full_code in stock_filter.stock_info_cache:
                    stock_info = stock_filter.stock_info_cache[full_code]
                    stock_name = stock_info['stock_name']
                    is_st = stock_info['is_st']
                    is_bj = stock_info['is_bj']
                    break
            else:
                # 都找不到，默认使用股票代码作为名称
                stock_name = stock_code
                is_st = False
                is_bj = False

        # 双重检查ST：StockFilter的判断 + 名称判断
        is_st_final = is_st or is_st_stock(stock_name) or is_st_stock(row.get('stock_name', ''))

        if is_st_final:
            continue

        result_data.append({
            'stock_code': stock_code,
            'stock_name': stock_name,
            'score': score,
            'is_st': is_st_final,
            'is_bj': is_bj
        })

    print(f"筛选后有 {len(result_data)} 只股票")

    # 4. 排序并选择 Top20
    result_df = pd.DataFrame(result_data)
    result_df_sorted = result_df.sort_values('score', ascending=False).head(20).copy()
    result_df_sorted['rank'] = range(1, len(result_df_sorted) + 1)
    result_df_sorted['date'] = pred_df['date'][0]

    # 重新排列列
    final_df = result_df_sorted[[
        'rank',
        'stock_code',
        'stock_name',
        'score',
        'is_st',
        'is_bj',
        'date'
    ]]

    print("\n" + "=" * 80)
    print(f"Top 20 Stocks (已过滤 - 无ST/北交所, 日期: {pred_df['date'][0]})")
    print("=" * 80)
    print(final_df.to_string(index=False))
    print("=" * 80)

    # 5. 保存结果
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
