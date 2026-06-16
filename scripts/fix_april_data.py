#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复 2026年4月数据的脚本
"""

import os
import pandas as pd
import glob
from datetime import datetime
import yaml

# 加载配置
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 导入模块
sys.path.insert(0, '.')
from engines.symbol_map_manager import SymbolMapManager

# 初始化 SymbolMapManager
symbol_manager = SymbolMapManager(config)

# 找到所有通达信日线文件
tdx_daily_path = config['data_source']['tdx_daily_path']
files = glob.glob(os.path.join(tdx_daily_path, '*.txt'))
print(f'找到 {len(files)} 个文件')

def parse_txt_file(file_path):
    """解析单个通达信TXT文件"""
    try:
        with open(file_path, 'r', encoding='gbk') as f:
            lines = f.readlines()
        
        if len(lines) < 3:
            return None
        
        filename = os.path.basename(file_path)
        if '#' in filename:
            parts = filename.split('#')
            exchange = parts[0]
            stock_code = parts[1].replace('.txt', '')
        else:
            stock_code = filename.replace('.txt', '')
            exchange = None
        
        # 排除北交所
        if exchange == 'BJ':
            return None
        
        data = []
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            
            fields = line.split()
            if len(fields) < 7:
                continue
            
            date_str = fields[0]
            try:
                date = datetime.strptime(date_str, '%Y/%m/%d')
            except:
                try:
                    date = datetime.strptime(date_str, '%Y-%m-%d')
                except:
                    continue
            
            # 只保留2026年4月的数据
            if not (date.year == 2026 and date.month == 4):
                continue
            
            try:
                open_price = float(fields[1])
                high_price = float(fields[2])
                low_price = float(fields[3])
                close_price = float(fields[4])
                volume = int(fields[5]) * 100
                amount = float(fields[6])
            except:
                continue
            
            data.append({
                'date': date,
                'open': open_price,
                'high': high_price,
                'low': low_price,
                'close': close_price,
                'volume': volume,
                'amount': amount,
                'stock_code': stock_code
            })
        
        if not data:
            return None
        
        return pd.DataFrame(data)
    except Exception as e:
        print(f'解析 {file_path} 错误: {e}')
        return None

# 读取所有文件，只保留2026年4月
all_data = []
stock_codes = []

print('开始解析文件...')
for idx, file_path in enumerate(files):
    if idx % 100 == 0:
        print(f'已处理 {idx}/{len(files)}...')
    
    df = parse_txt_file(file_path)
    if df is not None and len(df) > 0:
        all_data.append(df)
        stock_codes.append(df['stock_code'].iloc[0])

print(f'解析完成，共获取 {len(all_data)} 支股票的4月数据')

if all_data:
    # 合并所有数据
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # 注册股票
    if stock_codes:
        symbol_manager.register_symbols(stock_codes)
    
    # 转换为 symbol_index
    combined_df = symbol_manager.add_index_to_dataframe(combined_df)
    
    # 保存
    output_dir = os.path.join(config['storage']['raw_path'], 'daily', 'year=2026', 'month=04')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'data.parquet')
    
    combined_df.to_parquet(output_path, compression='gzip')
    
    print(f'保存成功！')
    print(f'文件路径: {output_path}')
    print(f'总记录数: {len(combined_df)}')
    print(f'唯一股票数: {combined_df["symbol_index"].nunique()}')
    print(f'日期范围: {combined_df["date"].min()} to {combined_df["date"].max()}')
    
    # 检查300755
    df_300755 = combined_df[combined_df['stock_code'] == '300755']
    print(f'\n300755 记录数: {len(df_300755)}')
    print(f'300755 日期: {sorted(df_300755["date"].tolist())}')
else:
    print('没有获取到任何数据！')

