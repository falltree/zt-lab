#!/usr/bin/env python3

import os
from pathlib import Path

TDX_MIN5 = Path("/home/falltree/tdxraw/5min")

def find_highest_price(symbol):
    # Find file
    candidates = []
    for f in TDX_MIN5.iterdir():
        if f.name.endswith(".txt") and symbol in f.name:
            candidates.append(f)
    
    if not candidates:
        print(f"Not found: {symbol}")
        return
    
    target_file = candidates[0]
    print(f"Processing: {target_file}")
    
    max_high = 0
    max_date = None
    max_time = None
    
    with open(target_file, 'r', encoding='gbk', errors='ignore') as f:
        lines = f.readlines()
    
    # Skip header
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split('\t')
        if len(parts) >= 8:
            try:
                date = parts[0]
                time = parts[1]
                high = float(parts[3])
                
                if high > max_high:
                    max_high = high
                    max_date = date
                    max_time = time
            
            except Exception as e:
                pass
    
    print(f"MAX HIGH: {max_high}")
    print(f"At: {max_date} {max_time}")
    print()
    
    # Find 2025-06-23
    print("=== 2025-06-23 ===")
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split('\t')
        if len(parts) >= 8:
            if '2025/06/23' == parts[0]:
                print(f"{parts[0]} {parts[1]} | O={parts[2]} H={parts[3]} L={parts[4]} C={parts[5]}")

if __name__ == "__main__":
    for sym in ['600009', '600007', '600025']:
        print("\n" + "="*80)
        find_highest_price(sym)
