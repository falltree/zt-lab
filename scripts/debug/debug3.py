#!/usr/bin/env python3
import polars as pl
import json

# 1. 读取预测结果
pred_df = pl.read_parquet('storage/models/output/daily/alpha/lgb_ranker_2025_test_2026.parquet')
latest_date = pred_df['date'].max()
print(f"最新日期: {latest_date}")

latest_pred = pred_df.filter(pl.col('date') == latest_date)
print(f"最新日期数据量: {len(latest_pred)}")

# 2. 读取 symbol_map
with open('storage/raw/symbol_map.json', 'r') as f:
    symbol_map = json.load(f)

# 3. 看看前20个股票代码
print("\n=== 前20个股票代码 ===")
count_8 = 0
for i, row in enumerate(latest_pred.head(20).iter_rows(named=True)):
    idx = row['symbol_index']
    code = symbol_map['index_to_symbol'][str(idx)]
    starts_8 = code.startswith('8')
    if starts_8:
        count_8 += 1
    print(f"{i}: {code} {'(北交所)' if starts_8 else ''}, score: {row['score']}")

print(f"\n前20个中有 {count_8} 个是北交所")
