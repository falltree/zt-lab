#!/usr/bin/env python3
"""
生成 Top20 股票列表 - 基于2026-04-30最新数据
过滤规则：
- 排除北交所股票（以8开头）
- 排除ST股票
"""

import sys
import polars as pl
import pandas as pd
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.config import load_config
from engines.stock_filter import StockFilter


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

    # 2. 读取预测结果
    print("\n=== 读取预测结果 ===")
    pred_df = pl.read_parquet('storage/models/output/daily/alpha/lgb_ranker_2025_test_2026.parquet')
    print(f"预测结果数据量: {len(pred_df)}")
    
    # 查看所有可用日期
    print(f"\n所有可用日期:")
    all_dates = pred_df['date'].unique().sort()
    for date in all_dates:
        print(f"  {date}")
    
    # 3. 读取 symbol_map
    print("\n=== 读取 Symbol Map ===")
    with open('storage/raw/symbol_map.json', 'r') as f:
        symbol_map = json.load(f)
    index_to_symbol = {int(k): v for k, v in symbol_map['index_to_symbol'].items()}
    print(f"Symbol Map 大小: {len(index_to_symbol)}")

    # 4. 获取最新日期（2026-04-30）的数据
    print("\n=== 获取最新日期数据 ===")
    latest_date = pred_df['date'].max()
    print(f"最新日期: {latest_date}")
    latest_pred = pred_df.filter(pl.col('date') == latest_date)
    print(f"最新日期数据量: {len(latest_pred)}")

    # 5. 处理每一行数据
    print("\n=== 处理数据 ===")
    result_data = []
    for row in latest_pred.iter_rows(named=True):
        idx = row['symbol_index']
        score = row['score']

        # 获取股票代码
        stock_code = index_to_symbol[idx]

        # 排除北交所
        if stock_code.startswith('8'):
            continue

        # 获取股票信息并排除ST
        stock_info = stock_filter.get_stock_info(stock_code)
        if stock_info and stock_info['is_st']:
            continue

        # 获取股票名称
        if stock_info:
            stock_name = stock_info['stock_name']
            is_st = stock_info['is_st']
            is_bj = stock_info['is_bj']
        else:
            stock_name = stock_code
            is_st = False
            is_bj = False

        result_data.append({
            'stock_code': stock_code,
            'stock_name': stock_name,
            'score': score,
            'is_st': is_st,
            'is_bj': is_bj
        })

    print(f"筛选后有 {len(result_data)} 只股票")

    # 6. 排序并选择 Top20
    result_df = pd.DataFrame(result_data)
    result_df_sorted = result_df.sort_values('score', ascending=False).head(20).copy()
    result_df_sorted['rank'] = range(1, len(result_df_sorted) + 1)
    result_df_sorted['date'] = latest_date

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
    print(f"Top 20 Stocks (已过滤 - 无ST/北交所, 日期: {latest_date})")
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
