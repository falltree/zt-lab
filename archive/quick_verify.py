#!/usr/bin/env python3
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from utils.config import load_config
import pandas as pd
from pathlib import Path
import json

config = load_config()

print("=" * 100)
print("快速验证：原始txt vs 转换后parquet")
print("=" * 100)
print()

stock_file = "SH#688021.txt"
txt_path = Path(config["data_source"]["tdx_path"]) / stock_file

with open(txt_path, encoding="gbk") as f:
    lines = f.readlines()

last_data_line = None
for line in reversed(lines):
    line = line.strip()
    if line and len(line.split()) >=7:
        last_data_line = line
        break

if last_data_line:
    fields = last_data_line.split()
    orig_date = pd.to_datetime(fields[0]).date()
    orig_open = float(fields[1])
    orig_high = float(fields[2])
    orig_low = float(fields[3])
    orig_close = float(fields[4])
    orig_volume = int(fields[5]) * 100
    orig_amount = float(fields[6])
    
    print("原始txt最后一条:")
    print(f"  日期: {orig_date}")
    print(f"  open:  {orig_open:.2f}")
    print(f"  high:  {orig_high:.2f}")
    print(f"  low:   {orig_low:.2f}")
    print(f"  close: {orig_close:.2f}")
    print(f"  vol:   {orig_volume}")
    print(f"  amt:   {orig_amount:.2f}")
    print()

symbol_map_file = Path(config["storage"]["raw_path"]) / "symbol_map.json"
with open(symbol_map_file, "r") as f:
    sm_data = json.load(f)
sym_index = sm_data["symbol_to_index"]["688021"]

print(f"688021 -> symbol_index: {sym_index}")
print()

parquet_file = f"storage/raw/daily/year={orig_date.year}/month={orig_date.month:02d}/data.parquet"
df_parq = pd.read_parquet(parquet_file)

df_target = df_parq[
    (df_parq["symbol_index"] == sym_index) & 
    (df_parq["date"].dt.date == orig_date)
]

conv = df_target.iloc[0]
print("转换后parquet数据:")
print(f"  open:  {conv.open:.2f}")
print(f"  high:  {conv.high:.2f}")
print(f"  low:   {conv.low:.2f}")
print(f"  close: {conv.close:.2f}")
print(f"  vol:   {int(conv.volume)}")
print(f"  amt:   {conv.amount:.2f}")
print()

print("=" * 100)
ok = (
    abs(orig_open - conv.open) < 0.001 and
    abs(orig_high - conv.high) < 0.001 and
    abs(orig_low - conv.low) < 0.001 and
    abs(orig_close - conv.close) < 0.001 and
    orig_volume == int(conv.volume) and
    abs(orig_amount - conv.amount) < 0.001
)
if ok:
    print("结论: 完全一致!")
else:
    print("结论: 存在不一致")
print("=" * 100)
