#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TDX数据读取模块
"""
import struct
import os
import glob
import polars as pl
from pathlib import Path
from datetime import datetime
from engines.raw_modules.config_loader import get_config
from engines.symbol_map_manager import SymbolMapManager


def register():
    return {
        "name": "tdx_reader",
        "priority": 10,
        "run": run
    }


def read_tdx_file(file_path):
    """读取单个TDX文件"""
    file_size = os.path.getsize(file_path)
    num_records = file_size // 32
    
    data = []
    with open(file_path, 'rb') as f:
        for _ in range(num_records):
            record = f.read(32)
            if len(record) < 32:
                break
                
            # 解析TDX格式
            date = struct.unpack('I', record[0:4])[0]
            open_price = struct.unpack('I', record[4:8])[0] / 100.0
            high = struct.unpack('I', record[8:12])[0] / 100.0
            low = struct.unpack('I', record[12:16])[0] / 100.0
            close = struct.unpack('I', record[16:20])[0] / 100.0
            amount = struct.unpack('f', record[20:24])[0]
            volume = struct.unpack('I', record[24:28])[0]
            
            # 转换日期
            year = date // 10000
            month = (date % 10000) // 100
            day = date % 100
            
            try:
                dt = datetime(year, month, day)
                data.append({
                    'date': dt.date(),
                    'open': open_price,
                    'high': high,
                    'low': low,
                    'close': close,
                    'volume': volume,
                    'amount': amount
                })
            except:
                continue
    
    return data


def run(config=None):
    """读取所有TDX数据"""
    if config is None:
        config = get_config()
    
    tdx_path = config.get('data_source', {}).get('tdx_path', '.')
    tdx_daily_path = config.get('data_source', {}).get('tdx_daily_path', 
                                                         os.path.join(tdx_path, 'daily'))
    
    symbol_manager = SymbolMapManager(config)
    
    all_data = []
    
    # 查找所有txt文件
    pattern = os.path.join(tdx_daily_path, '**', '*.txt')
    files = glob.glob(pattern, recursive=True)
    
    print(f"[TDX_READER] Found {len(files)} files")
    
    for file_path in files:
        # 提取股票代码
        filename = os.path.basename(file_path)
        symbol_code = filename.replace('.txt', '')
        
        # 获取symbol_index
        symbol_index = symbol_manager.get_or_create_index(symbol_code)
        
        # 读取数据
        stock_data = read_tdx_file(file_path)
        
        # 添加symbol_index
        for record in stock_data:
            record['symbol_index'] = symbol_index
            record['symbol_code'] = symbol_code
        
        all_data.extend(stock_data)
    
    if all_data:
        df = pl.DataFrame(all_data)
        print(f"[TDX_READER] Loaded {len(df)} records from {len(files)} stocks")
        return df
    else:
        print("[TDX_READER] No data loaded")
        return None
