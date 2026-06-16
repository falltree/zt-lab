"""
TDX Parser - 通达信数据解析器
解析通达信TXT格式数据
"""
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("parser_tdx", "datahub")


def parse_daily_txt_file(file_path: Path) -> Optional[pl.DataFrame]:
    """
    解析日线TXT文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        Polars DataFrame
    """
    try:
        with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        if len(lines) < 3:
            return None
        
        # 提取股票代码和名称
        first_line = lines[0].strip()
        code_match = re.search(r'(\d{6})', first_line)
        if not code_match:
            return None
        
        stock_code = code_match.group(1)
        
        # 解析数据
        data = []
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            
            if ',' in line:
                fields = line.split(',')
            else:
                fields = line.split()
            if len(fields) < 7:
                continue
            
            try:
                date_str = fields[0]
                date_parts = date_str.split('/')
                if len(date_parts) != 3:
                    continue
                
                year = int(date_parts[0])
                month = int(date_parts[1])
                day = int(date_parts[2])
                dt = datetime(year, month, day)
                
                open_price = float(fields[1])
                high_price = float(fields[2])
                low_price = float(fields[3])
                close_price = float(fields[4])
                volume = int(fields[5]) * 100  # 手转股
                amount = float(fields[6])
                
                data.append({
                    'date': dt.date(),
                    'symbol': stock_code,
                    'open': open_price,
                    'high': high_price,
                    'low': low_price,
                    'close': close_price,
                    'volume': volume,
                    'amount': amount
                })
            except (ValueError, IndexError):
                continue
        
        if not data:
            return None
        
        return pl.DataFrame(data)
    
    except Exception as e:
        logger.error(f"Error parsing daily TXT file {file_path}: {e}")
        return None


def parse_min5_txt_file(file_path: Path) -> Optional[pl.DataFrame]:
    """
    解析5分钟TXT文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        Polars DataFrame
    """
    try:
        with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        if len(lines) < 3:
            return None
        
        # 提取股票代码
        first_line = lines[0].strip()
        code_match = re.search(r'(\d{6})', first_line)
        if not code_match:
            return None
        
        stock_code = code_match.group(1)
        
        # 解析数据
        data = []
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            
            if ',' in line:
                fields = line.split(',')
            else:
                fields = line.split()
            if len(fields) < 8:
                continue
            
            try:
                date_str = fields[0]
                time_str = fields[1]
                
                date_parts = date_str.split('/')
                if len(date_parts) != 3:
                    continue
                
                year = int(date_parts[0])
                month = int(date_parts[1])
                day = int(date_parts[2])
                
                if len(time_str) == 4:
                    hour = int(time_str[:2])
                    minute = int(time_str[2:])
                elif ':' in time_str:
                    time_parts = time_str.split(':')
                    hour = int(time_parts[0])
                    minute = int(time_parts[1])
                else:
                    continue
                
                dt = datetime(year, month, day, hour, minute)
                
                open_price = float(fields[2])
                high_price = float(fields[3])
                low_price = float(fields[4])
                close_price = float(fields[5])
                volume = int(fields[6]) * 100
                amount = float(fields[7])
                
                data.append({
                    'datetime': dt,
                    'symbol': stock_code,
                    'open': open_price,
                    'high': high_price,
                    'low': low_price,
                    'close': close_price,
                    'volume': volume,
                    'amount': amount
                })
            except (ValueError, IndexError):
                continue
        
        if not data:
            return None
        
        return pl.DataFrame(data)
    
    except Exception as e:
        logger.error(f"Error parsing min5 TXT file {file_path}: {e}")
        return None


def extract_stock_info(filename: str) -> Tuple[Optional[str], Optional[str]]:
    """
    从文件名提取股票代码和交易所
    
    Args:
        filename: 文件名，如 SH#600519.txt
        
    Returns:
        (exchange, symbol_code)
    """
    try:
        name = filename.replace('.txt', '')
        if '#' in name:
            exchange, symbol_code = name.split('#', 1)
            return exchange.upper(), symbol_code
        else:
            # 尝试推断交易所
            symbol_code = name
            if symbol_code.startswith('6'):
                return 'SH', symbol_code
            elif symbol_code.startswith(('0', '3')):
                return 'SZ', symbol_code
            elif symbol_code.startswith(('8', '4')):
                return 'BJ', symbol_code
            else:
                return None, symbol_code
    except Exception as e:
        logger.error(f"Error extracting stock info from {filename}: {e}")
        return None, None
