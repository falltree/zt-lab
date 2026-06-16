#!/usr/bin/env python3
import polars as pl
import json

# 1. 读取预测结果
print("=== 预测结果前10行 ===")
pred_df = pl.read_parquet('storage/models/output/daily/alpha/lgb_ranker_2025_test_2026.parquet')
print(pred_df.head(10))
print(f"\n列: {pred_df.columns}")

# 2. 读取 symbol_map
print("\n=== Symbol Map ===")
with open('storage/raw/symbol_map.json', 'r') as f:
    symbol_map = json.load(f)

# 3. 试试前10个 symbol_index
print("\n=== 测试前10个 ===")
latest_pred = pred_df.filter(pl.col('date') == pred_df['date'].max())
test_rows = latest_pred.head(10)
for row in test_rows.iter_rows(named=True):
    idx = row['symbol_index']
    print(f"idx: {idx}, type: {type(idx)}")
    code = symbol_map['index_to_symbol'].get(str(idx), 'NOT FOUND')
    print(f"  -> code: {code}")
