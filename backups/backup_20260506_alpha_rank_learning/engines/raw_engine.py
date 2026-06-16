import struct
import os
import glob
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from utils.logger import AlphaLogger
from utils.retry import retry
from engines.symbol_map_manager import SymbolMapManager

logger = AlphaLogger('raw_engine')

TRADING_SESSIONS = [
    ('09:35', '10:30'),
    ('10:35', '11:30'),
    ('13:05', '14:00'),
    ('14:05', '15:00'),
]

class RawEngine:
    def __init__(self, config):
        self.config = config
        self.raw_path = config['storage']['raw_path']
        self.tdx_path = config.get('data_source', {}).get('tdx_path', '.')
        self.file_pattern = config.get('data_source', {}).get('file_pattern', '*.txt')
        self.recursive = config.get('data_source', {}).get('recursive', True)
        self.trading_calendar = self._build_trading_calendar()
        
        # 初始化符号映射管理器
        self.symbol_manager = SymbolMapManager(config)
    
    def _get_latest_date_quick(self, data_type='daily'):
        """
        快速获取已处理数据的最新日期（不加载所有数据）
        """
        base_path = os.path.join(self.raw_path, data_type)
        
        if not os.path.exists(base_path):
            return None
        
        # 找到所有年份目录
        year_dirs = []
        for name in os.listdir(base_path):
            if name.startswith('year=') and os.path.isdir(os.path.join(base_path, name)):
                try:
                    year = int(name.split('=')[1])
                    year_dirs.append(year)
                except ValueError:
                    continue
        
        if not year_dirs:
            return None
        
        # 按年份降序排序，从最新的年份开始找
        year_dirs = sorted(year_dirs, reverse=True)
        
        for year in year_dirs:
            year_path = os.path.join(base_path, f'year={year}')
            
            # 在该年份目录中找到所有月份目录
            month_dirs = []
            for name in os.listdir(year_path):
                if name.startswith('month=') and os.path.isdir(os.path.join(year_path, name)):
                    try:
                        month = int(name.split('=')[1])
                        month_dirs.append(month)
                    except ValueError:
                        continue
            
            if not month_dirs:
                continue
            
            # 按月份降序排序，从最新的月份开始
            month_dirs = sorted(month_dirs, reverse=True)
            
            for month in month_dirs:
                month_file = os.path.join(year_path, f'month={month:02d}', 'data.parquet')
                
                if os.path.exists(month_file):
                    try:
                        # 只加载这个月份的文件，取里面的最大日期
                        df = pd.read_parquet(month_file, columns=['date'])
                        if len(df) > 0:
                            return df['date'].max()
                    except Exception as e:
                        logger.warning(f"Error reading {month_file}: {e}")
        
        return None
    
    def _build_trading_calendar(self):
        """构建工作日交易日历（扩展到2030年）"""
        start_date = datetime(2014, 1, 1)
        end_date = datetime(2030, 12, 31)
        calendar = set()
        current = start_date
        while current <= end_date:
            if current.weekday() < 5:
                calendar.add(current.date())
            current += timedelta(days=1)
        return calendar
    
    def _is_trading_day(self, date):
        """检查是否为交易日"""
        if isinstance(date, datetime):
            date = date.date()
        return date in self.trading_calendar
    
    def _get_trading_sessions(self):
        """获取A股交易时段"""
        return [
            ('09:35', '10:30'),
            ('10:35', '11:30'),
            ('13:05', '14:00'),
            ('14:05', '15:00'),
        ]
    
    def parse_day_file(self, file_path):
        """解析通达信日线数据文件(.day)"""
        data = []
        try:
            with open(file_path, 'rb') as f:
                while True:
                    chunk = f.read(32)
                    if len(chunk) < 32:
                        break
                    
                    unpacked = struct.unpack('<IIIIIIff', chunk)
                    date_int = unpacked[0]
                    open_price = unpacked[4] / 100.0
                    high_price = unpacked[5] / 100.0
                    low_price = unpacked[6] / 100.0
                    close_price = unpacked[7] / 100.0
                    volume = unpacked[2]
                    amount = unpacked[3]
                    
                    year = date_int // 10000
                    month = (date_int // 100) % 100
                    day = date_int % 100
                    
                    data.append({
                        'date': datetime(year, month, day),
                        'open': open_price,
                        'high': high_price,
                        'low': low_price,
                        'close': close_price,
                        'volume': volume,
                        'amount': amount
                    })
            
            df = pd.DataFrame(data)
            df = df.sort_values('date').reset_index(drop=True)
            return df
        
        except Exception as e:
            logger.error(f"Error parsing day file {file_path}: {e}")
            return None
    
    def parse_minute_file(self, file_path):
        """解析通达信分钟数据文件"""
        data = []
        try:
            with open(file_path, 'rb') as f:
                while True:
                    chunk = f.read(32)
                    if len(chunk) < 32:
                        break
                    
                    unpacked = struct.unpack('<IIIIIIff', chunk)
                    date_int = unpacked[0]
                    time_int = unpacked[1]
                    open_price = unpacked[4] / 100.0
                    high_price = unpacked[5] / 100.0
                    low_price = unpacked[6] / 100.0
                    close_price = unpacked[7] / 100.0
                    volume = unpacked[2]
                    amount = unpacked[3]
                    
                    year = date_int // 10000
                    month = (date_int // 100) % 100
                    day = date_int % 100
                    hour = time_int // 100
                    minute = time_int % 100
                    
                    data.append({
                        'datetime': datetime(year, month, day, hour, minute),
                        'open': open_price,
                        'high': high_price,
                        'low': low_price,
                        'close': close_price,
                        'volume': volume,
                        'amount': amount
                    })
            
            df = pd.DataFrame(data)
            df = df.sort_values('datetime').reset_index(drop=True)
            return df
        
        except Exception as e:
            logger.error(f"Error parsing minute file {file_path}: {e}")
            return None
    
    def parse_txt_file(self, file_path):
        """解析通达信导出的TXT文件（前复权日线格式）"""
        try:
            with open(file_path, 'r', encoding='gbk') as f:
                lines = f.readlines()
            
            if len(lines) < 3:
                logger.warning(f"File {file_path} has insufficient lines")
                return None
            
            first_line = lines[0].strip()
            parts = first_line.split()
            stock_code = parts[0]
            stock_name = parts[1] if len(parts) > 1 else ''
            data_cycle = parts[2] if len(parts) > 2 else ''
            adj_type = parts[3] if len(parts) > 3 else ''
            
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
                except ValueError:
                    date = datetime.strptime(date_str, '%Y-%m-%d')
                
                try:
                    open_price = float(fields[1])
                    high_price = float(fields[2])
                    low_price = float(fields[3])
                    close_price = float(fields[4])
                    volume = int(fields[5]) * 100
                    amount = float(fields[6])
                except (ValueError, IndexError):
                    continue
                
                data.append({
                    'date': date,
                    'open': open_price,
                    'high': high_price,
                    'low': low_price,
                    'close': close_price,
                    'volume': volume,
                    'amount': amount
                })
            
            df = pd.DataFrame(data)
            df = df.sort_values('date').reset_index(drop=True)
            df['stock_code'] = stock_code
            df['stock_name'] = stock_name
            df['data_cycle'] = data_cycle
            df['adj_type'] = adj_type
            
            df = df[df['date'].apply(lambda x: self._is_trading_day(x))]
            
            logger.info(f"Parsed TXT file {file_path}: {len(df)} records")
            return df
        
        except Exception as e:
            logger.error(f"Error parsing TXT file {file_path}: {e}")
            return None
    
    def parse_minute5_txt_file(self, file_path):
        """解析通达信5分钟TXT文件"""
        try:
            with open(file_path, 'r', encoding='gbk') as f:
                lines = f.readlines()
            
            if len(lines) < 3:
                logger.warning(f"File {file_path} has insufficient lines")
                return None
            
            first_line = lines[0].strip()
            parts = first_line.split()
            stock_code = parts[0]
            stock_name = parts[1] if len(parts) > 1 else ''
            data_cycle = parts[2] if len(parts) > 2 else ''
            
            data = []
            for line in lines[2:]:
                line = line.strip()
                if not line:
                    continue
                
                fields = line.split()
                if len(fields) < 8:
                    continue
                
                date_str = fields[0]
                time_str = fields[1]
                
                try:
                    date = datetime.strptime(date_str, '%Y/%m/%d')
                    time_parts = time_str.split(':')
                    hour = int(time_parts[0])
                    minute = int(time_parts[1])
                    dt = date.replace(hour=hour, minute=minute)
                except (ValueError, IndexError):
                    continue
                
                if not self._is_trading_day(dt):
                    continue
                
                try:
                    open_price = float(fields[2])
                    high_price = float(fields[3])
                    low_price = float(fields[4])
                    close_price = float(fields[5])
                    volume = int(fields[6]) * 100
                    amount = float(fields[7])
                except (ValueError, IndexError):
                    continue
                
                data.append({
                    'datetime': dt,
                    'open': open_price,
                    'high': high_price,
                    'low': low_price,
                    'close': close_price,
                    'volume': volume,
                    'amount': amount
                })
            
            df = pd.DataFrame(data)
            df = df.sort_values('datetime').reset_index(drop=True)
            df['stock_code'] = stock_code
            df['stock_name'] = stock_name
            df['data_cycle'] = data_cycle
            
            logger.info(f"Parsed 5min TXT {file_path}: {len(df)} records")
            return df
        
        except Exception as e:
            logger.error(f"Error parsing 5min TXT file {file_path}: {e}")
            return None
    
    def minute5_to_minute60(self, minute5_df):
        """
        将5分钟DataFrame转换为60分钟DataFrame
        
        A股每天4根60分钟K线：
        1. 09:35-10:30（9:35-10:30的5分钟K线合并）
        2. 10:35-11:30（10:35-11:30的5分钟K线合并）
        3. 13:05-14:00（13:05-14:00的5分钟K线合并）
        4. 14:05-15:00（14:05-15:00的5分钟K线合并）
        
        关键点：
        - 按交易日历过滤周末和节假日
        - 按A股特定时间段拼接
        - 跨交易日的5分钟K线不能合并
        """
        if minute5_df is None or minute5_df.empty:
            return None
        
        if 'datetime' not in minute5_df.columns:
            logger.error("DataFrame must have 'datetime' column")
            return None
        
        df = minute5_df.copy().sort_values('datetime').reset_index(drop=True)
        
        df['date'] = df['datetime'].dt.date
        df['time'] = df['datetime'].dt.strftime('%H:%M')
        
        df = df[df['date'].apply(self._is_trading_day)]
        
        result_bars = []
        
        for date in df['date'].unique():
            day_data = df[df['date'] == date].copy()
            
            for start_time, end_time in self._get_trading_sessions():
                session_data = day_data[
                    (day_data['time'] >= start_time) & 
                    (day_data['time'] <= end_time)
                ]
                
                if session_data.empty:
                    continue
                
                bar_start_dt = session_data['datetime'].iloc[0]
                bar_end_dt = session_data['datetime'].iloc[-1]
                
                bar = {
                    'datetime': bar_end_dt,
                    'date': date,
                    'open': session_data['open'].iloc[0],
                    'high': session_data['high'].max(),
                    'low': session_data['low'].min(),
                    'close': session_data['close'].iloc[-1],
                    'volume': session_data['volume'].sum(),
                    'amount': session_data['amount'].sum(),
                    'stock_code': session_data['stock_code'].iloc[0],
                    'bar_start': bar_start_dt,
                    'bar_end': bar_end_dt
                }
                result_bars.append(bar)
        
        if not result_bars:
            return None
        
        result_df = pd.DataFrame(result_bars)
        result_df = result_df.sort_values('datetime').reset_index(drop=True)
        
        result_df = result_df.drop(['bar_start', 'bar_end'], axis=1)
        
        if 'stock_name' in minute5_df.columns:
            result_df['stock_name'] = minute5_df['stock_name'].iloc[0]
        if 'data_cycle' in minute5_df.columns:
            result_df['data_cycle'] = '60分钟'
        
        logger.info(f"Converted 5min to 60min: {len(minute5_df)} -> {len(result_df)} bars ({len(result_df)//4} trading days)")
        return result_df
    
    def minute60_to_daily(self, minute60_df):
        """
        将60分钟DataFrame转换为日线DataFrame
        
        按交易日聚合，而非自然日
        """
        if minute60_df is None or minute60_df.empty:
            return None
        
        df = minute60_df.copy()
        
        if 'date' not in df.columns:
            df['date'] = df['datetime'].dt.date
        
        daily_df = df.groupby('date').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'amount': 'sum',
            'stock_code': 'first'
        }).reset_index()
        
        daily_df['date'] = pd.to_datetime(daily_df['date'])
        daily_df = daily_df[daily_df['date'].apply(lambda x: self._is_trading_day(x))]
        daily_df = daily_df.sort_values('date').reset_index(drop=True)
        
        if 'stock_name' in df.columns:
            daily_df['stock_name'] = df['stock_name'].iloc[0]
        
        logger.info(f"Converted 60min to daily: {len(minute60_df)} bars -> {len(daily_df)} days")
        return daily_df
    
    def _parse_stock_code_from_filename(self, filename):
        """从文件名解析股票代码和交易所"""
        if '#' in filename:
            parts = filename.split('#')
            exchange = parts[0]
            code_part = parts[1].replace('.txt', '').replace('.day', '').replace('.min', '')
            stock_code = code_part[:6]
            return exchange, stock_code
        else:
            code_part = filename.replace('.txt', '').replace('.day', '').replace('.min', '')
            stock_code = code_part[:6]
            return None, stock_code
    
    def _find_tdx_files(self, data_type='daily'):
        """查找通达信原始文件"""
        files = []
        
        if data_type == 'min60':
            patterns = ['*5min*.txt', '*5分钟*.txt']
        else:
            patterns = [self.file_pattern]
        
        for pattern in patterns:
            if self.recursive:
                search_pattern = os.path.join(self.tdx_path, '**', pattern)
                files.extend(glob.glob(search_pattern, recursive=True))
            else:
                search_pattern = os.path.join(self.tdx_path, pattern)
                files.extend(glob.glob(search_pattern))
        
        files = list(set(files))
        logger.info(f"Found {len(files)} TDX files for {data_type}")
        return files
    
    def _has_converted_data(self, data_type='daily'):
        """检查是否已有转换后的Parquet数据"""
        parquet_dir = os.path.join(self.raw_path, data_type)
        if os.path.exists(parquet_dir):
            parquet_files = glob.glob(os.path.join(parquet_dir, '**', 'data.parquet'), recursive=True)
            if parquet_files:
                return True
        return False
    
    def _load_from_parquet(self, data_type='daily', restore_symbols=False):
        """
        从Parquet加载已转换的数据
        
        Args:
            data_type: 'daily' 或 'min60'
            restore_symbols: 计算轨（False）vs 观测轨（True）
        """
        all_data = {}
        parquet_dir = os.path.join(self.raw_path, data_type)
        
        parquet_files = glob.glob(os.path.join(parquet_dir, '**', 'data.parquet'), recursive=True)
        
        for parquet_file in parquet_files:
            try:
                df = pd.read_parquet(parquet_file)
                
                # 观测轨：还原股票代码
                if restore_symbols and 'symbol_index' in df.columns:
                    df = self.symbol_manager.restore_symbols_in_dataframe(df)
                
                # 确定使用哪个列作为字典的键
                if restore_symbols and 'stock_code' in df.columns:
                    # 观测轨：使用stock_code作为键
                    identifiers = df['stock_code'].unique()
                    for identifier in identifiers:
                        stock_df = df[df['stock_code'] == identifier].copy()
                        if identifier in all_data:
                            all_data[identifier] = pd.concat([all_data[identifier], stock_df], ignore_index=True)
                        else:
                            all_data[identifier] = stock_df
                elif 'symbol_index' in df.columns:
                    # 计算轨：使用symbol_index作为键
                    identifiers = df['symbol_index'].unique()
                    for identifier in identifiers:
                        stock_df = df[df['symbol_index'] == identifier].copy()
                        if identifier in all_data:
                            all_data[identifier] = pd.concat([all_data[identifier], stock_df], ignore_index=True)
                        else:
                            all_data[identifier] = stock_df
            except Exception as e:
                logger.error(f"Error loading parquet file {parquet_file}: {e}")
        
        logger.info(f"Loaded {len(all_data)} stocks from Parquet")
        return all_data
    
    def _convert_and_save(self, data_type='daily'):
        """从通达信原始文件转换并保存为Parquet（计算轨格式）"""
        tdx_files = self._find_tdx_files(data_type)
        
        if not tdx_files:
            logger.warning(f"No TDX files found in {self.tdx_path}")
            return {}
        
        all_data = {}
        stock_codes = []
        
        for file_path in tdx_files:
            filename = os.path.basename(file_path)
            exchange, stock_code = self._parse_stock_code_from_filename(filename)
            
            # 排除北交所股票
            if exchange == 'BJ':
                logger.debug(f"Skipping BJ stock: {stock_code}")
                continue
            
            if data_type == 'min60':
                df = self.parse_minute5_txt_file(file_path)
                if df is not None and len(df) > 0:
                    df = self.minute5_to_minute60(df)
            elif filename.endswith('.txt'):
                df = self.parse_txt_file(file_path)
            elif filename.endswith('.day'):
                df = self.parse_day_file(file_path)
            elif filename.endswith('.min'):
                df = self.parse_minute_file(file_path)
            else:
                continue
            
            if df is not None and len(df) > 0:
                if 'stock_code' not in df.columns:
                    df['stock_code'] = stock_code
                if exchange and 'exchange' not in df.columns:
                    df['exchange'] = exchange
                
                all_data[stock_code] = df
                stock_codes.append(stock_code)
        
        # 第一步：注册所有股票
        if stock_codes:
            self.symbol_manager.register_symbols(stock_codes)
        
        if all_data:
            all_dfs = []
            for stock_code, df in all_data.items():
                df['stock_code'] = stock_code
                all_dfs.append(df)
            
            combined_df = pd.concat(all_dfs, ignore_index=True)
            
            if not combined_df.empty:
                # 计算轨：转换为symbol_index，移除冗余列
                combined_df = self.symbol_manager.add_index_to_dataframe(combined_df)
                
                combined_df['year'] = combined_df['date'].dt.year
                combined_df['month'] = combined_df['date'].dt.month
                
                for (year_val, month_val), group in combined_df.groupby(['year', 'month']):
                    output_dir = os.path.join(self.raw_path, data_type, f'year={year_val}', f'month={month_val:02d}')
                    os.makedirs(output_dir, exist_ok=True)
                    
                    output_path = os.path.join(output_dir, 'data.parquet')
                    group.drop(['year', 'month'], axis=1).to_parquet(output_path, compression=self.config['storage']['compression'])
                    logger.info(f"Converted and saved {len(group)} records to {output_path}")
        
        return all_data
    
    @retry(times=3)
    def load_all_stocks(self, data_type='daily', force_reload=False, restore_symbols=False):
        """
        加载所有股票数据（双轨系统）
        
        Args:
            data_type: 'daily' 或 'min60'
            force_reload: 是否强制从原始文件重新转换
            restore_symbols: 计算轨（False）vs 观测轨（True）
        """
        if not force_reload and self._has_converted_data(data_type):
            logger.info(f"Loading existing Parquet data for {data_type} (restore_symbols: {restore_symbols})")
            return self._load_from_parquet(data_type, restore_symbols)
        
        logger.info(f"Converting TDX files from {self.tdx_path}")
        return self._convert_and_save(data_type)
    
    def _parse_date_range(self, date_str):
        """
        解析日期区间字符串
        支持格式:
        - 202504 (一年某一月)
        - 202504-202506 (两个月份之间)
        - 2025-04-01 (具体某一天)
        - 2025-04-01,2025-04-03 (多个指定日期)
        """
        if '-' in date_str and len(date_str.split('-')) == 3:
            # 单个日期：2025-04-01
            dt = datetime.strptime(date_str, '%Y-%m-%d')
            return {'type': 'single', 'date': dt}
        elif '-' in date_str and len(date_str.split('-')) == 2:
            # 月份区间：202504-202506
            start_str, end_str = date_str.split('-', 1)
            if len(start_str) == 6 and len(end_str) == 6:
                start_dt = datetime(int(start_str[:4]), int(start_str[4:6]), 1)
                end_dt = datetime(int(end_str[:4]), int(end_str[4:6]), 1)
                return {'type': 'range', 'start': start_dt, 'end': end_dt}
        elif ',' in date_str:
            # 多个日期：2025-04-01,2025-04-03
            dates = [datetime.strptime(d.strip(), '%Y-%m-%d') for d in date_str.split(',')]
            return {'type': 'list', 'dates': dates}
        elif len(date_str) == 6:
            # 单个月份：202504
            dt = datetime(int(date_str[:4]), int(date_str[4:6]), 1)
            return {'type': 'month', 'year': dt.year, 'month': dt.month}
        elif len(date_str) == 4:
            # 整个年份：2025
            return {'type': 'year', 'year': int(date_str)}
        
        raise ValueError(f"无法解析的日期格式: {date_str}")
    
    def repair(self, date_range_str, data_type='daily', confirm=False):
        """
        指定日期/月份区间重建
        
        Args:
            date_range_str: 日期/月份区间 (例如 '202504', '202504-202506')
            data_type: 'daily' 或 'min60'
            confirm: 是否确认执行
        """
        if not confirm:
            logger.info(f"Would repair {date_range_str} for {data_type}")
            return True
        
        try:
            parsed = self._parse_date_range(date_range_str)
            logger.info(f"开始修复日期区间: {date_range_str}, 类型: {parsed['type']}")
            
            # 先加载所有原始数据
            all_data = self._convert_and_save(data_type)
            
            if not all_data:
                logger.warning("没有数据可保存")
                return False
            
            # 根据日期范围过滤数据
            all_dfs = []
            for stock_code, df in all_data.items():
                df['stock_code'] = stock_code
                all_dfs.append(df)
            
            combined_df = pd.concat(all_dfs, ignore_index=True)
            combined_df = self.symbol_manager.add_index_to_dataframe(combined_df)
            combined_df['year'] = combined_df['date'].dt.year
            combined_df['month'] = combined_df['date'].dt.month
            
            # 过滤日期范围
            if parsed['type'] == 'single':
                combined_df = combined_df[combined_df['date'] == parsed['date']]
            elif parsed['type'] == 'range':
                combined_df = combined_df[
                    (combined_df['date'] >= parsed['start']) & 
                    (combined_df['date'] <= parsed['end'])
                ]
            elif parsed['type'] == 'list':
                combined_df = combined_df[combined_df['date'].isin(parsed['dates'])]
            elif parsed['type'] == 'month':
                combined_df = combined_df[
                    (combined_df['year'] == parsed['year']) & 
                    (combined_df['month'] == parsed['month'])
                ]
            elif parsed['type'] == 'year':
                combined_df = combined_df[combined_df['year'] == parsed['year']]
            
            # 保存过滤后的数据
            if len(combined_df) > 0:
                for (year_val, month_val), group in combined_df.groupby(['year', 'month']):
                    output_dir = os.path.join(self.raw_path, data_type, f'year={year_val}', f'month={month_val:02d}')
                    os.makedirs(output_dir, exist_ok=True)
                    output_path = os.path.join(output_dir, 'data.parquet')
                    group.drop(['year', 'month'], axis=1).to_parquet(output_path, compression=self.config['storage']['compression'])
                    logger.info(f"修复完成: {year_val}/{month_val:02d}, 共 {len(group)} 条记录")
            
            logger.info(f"✅ 修复 {date_range_str} 完成！")
            return True
            
        except Exception as e:
            logger.error(f"修复失败: {e}")
            return False
    
    def update(self, data_type='daily', confirm=False):
        """
        增量更新：只处理新的通达信数据
        检查原始通达信数据的最新日期，只生成缺失的新数据
        
        Args:
            data_type: 'daily' or 'min60'
            confirm: 是否确认执行
        """
        logger.info(f"开始增量更新检查 {data_type}")
        
        # ============ 第一部分：先快速扫描原始通达信数据找最新日期 ============
        tdx_files = self._find_tdx_files(data_type)
        if not tdx_files:
            logger.warning(f"No TDX files found in {self.tdx_path}")
            return False
        
        logger.info("快速扫描原始通达信数据的最新日期...")
        latest_tdx_date = None
        
        # 备份原始的 tdx_files 列表，避免扫描顺序影响完整解析
        tdx_files_original = tdx_files.copy()
        
        # 扫描前100个文件（随机打乱顺序，找最新日期）
        import random
        scan_files = tdx_files.copy()
        random.shuffle(scan_files)
        scan_count = 0
        max_scan = 100
        
        for file_path in scan_files:
            scan_count += 1
            if scan_count > max_scan:
                break
            filename = os.path.basename(file_path)
            if filename.endswith('.txt'):
                try:
                    df = self.parse_txt_file(file_path)
                    if df is not None and len(df) > 0:
                        file_latest = df['date'].max()
                        if latest_tdx_date is None or file_latest > latest_tdx_date:
                            latest_tdx_date = file_latest
                except Exception as e:
                    continue
        
        if latest_tdx_date is None:
            logger.warning("无法从通达信数据中提取日期信息")
            return False
        
        logger.info(f"✅ 原始通达信数据最新日期: {latest_tdx_date}")
        
        # ============ 第二部分：快速检查已处理的raw数据的最新日期 ============
        latest_existing_date = self._get_latest_date_quick(data_type)
        if latest_existing_date is not None:
            logger.info(f"✅ 现有 raw 数据最新日期: {latest_existing_date}")
        
        # ============ 第三部分：检查是否需要更新 ============
        if latest_existing_date is not None and latest_existing_date >= latest_tdx_date:
            logger.info("没有新增的通达信数据，无需更新！")
            return True
        
        if not confirm:
            logger.info(f"检测到新的通达信数据，如需更新请运行 dh.update(\"{data_type}\", confirm=True)")
            return True
        
        logger.info("检测到新的通达信数据，开始转换...")
        
        # ============ 第四部分：加载并转换所有原始数据 ============
        logger.info("开始解析原始通达信数据...")
        
        # 用原始顺序的 tdx_files_original 进行完整解析
        all_data = {}
        for file_path in tdx_files_original:
            filename = os.path.basename(file_path)
            exchange, stock_code = self._parse_stock_code_from_filename(filename)
            
            # 排除北交所股票
            if exchange == 'BJ':
                logger.debug(f"Skipping BJ stock: {stock_code}")
                continue
            
            if data_type == 'min60':
                df = self.parse_minute5_txt_file(file_path)
                if df is not None and len(df) > 0:
                    df = self.minute5_to_minute60(df)
            elif filename.endswith('.txt'):
                df = self.parse_txt_file(file_path)
            elif filename.endswith('.day'):
                df = self.parse_day_file(file_path)
            elif filename.endswith('.min'):
                df = self.parse_minute_file(file_path)
            else:
                continue
            
            if df is not None and len(df) > 0:
                if 'stock_code' not in df.columns:
                    df['stock_code'] = stock_code
                if exchange and 'exchange' not in df.columns:
                    df['exchange'] = exchange
                
                all_data[stock_code] = df
        
        if not all_data:
            logger.warning("没有数据可处理")
            return False
        
        # 第一步：注册所有股票
        self.symbol_manager.register_symbols(list(all_data.keys()))
        
        # ============ 第五部分：只保存比现有数据新的数据 ============
        all_dfs = []
        for stock_code, df in all_data.items():
            df['stock_code'] = stock_code
            all_dfs.append(df)
        
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df = self.symbol_manager.add_index_to_dataframe(combined_df)
        
        if latest_existing_date:
            # 只保留新增数据
            combined_df = combined_df[combined_df['date'] > latest_existing_date]
            
            if len(combined_df) == 0:
                logger.info("没有新增数据，无需更新！")
                return True
        
        # ============ 第六部分：保存数据 ============
        combined_df['year'] = combined_df['date'].dt.year
        combined_df['month'] = combined_df['date'].dt.month
        
        # 统计执行情况
        total_records = len(combined_df)
        month_count = len(combined_df[['year', 'month']].drop_duplicates())
        new_month_count = 0
        merge_month_count = 0
        
        for (year_val, month_val), group in combined_df.groupby(['year', 'month']):
            output_dir = os.path.join(self.raw_path, data_type, f'year={year_val}', f'month={month_val:02d}')
            os.makedirs(output_dir, exist_ok=True)
            
            output_path = os.path.join(output_dir, 'data.parquet')
            
            # 关键！如果已有这个月份的数据，需要合并旧数据和新数据，不是完全覆盖！
            if os.path.exists(output_path):
                merge_month_count += 1
                # 加载旧数据
                old_df = pd.read_parquet(output_path)
                # 合并
                combined_group = pd.concat([old_df, group], ignore_index=True)
                # 去重
                combined_group = combined_group.drop_duplicates(subset=['date', 'symbol_index'], keep='last')
                combined_group = combined_group.sort_values(['date', 'symbol_index'])
                # 保存
                combined_group.to_parquet(output_path, compression=self.config['storage']['compression'])
                logger.info(f"增量更新: {year_val}/{month_val:02d}, 合并 {len(group)} 条新数据到现有月份")
            else:
                new_month_count += 1
                # 新月份，直接保存
                group.drop(['year', 'month'], axis=1).to_parquet(output_path, compression=self.config['storage']['compression'])
                logger.info(f"增量更新: {year_val}/{month_val:02d}, 新增 {len(group)} 条记录（新月份）")
        
        logger.info("=" * 80)
        logger.info("✅ raw数据增量更新完成！")
        logger.info(f"- 新增记录数: {total_records:,}")
        logger.info(f"- 涉及月份数: {month_count}")
        logger.info(f"- 新增加月份: {new_month_count}")
        logger.info(f"- 合并更新月份: {merge_month_count}")
        logger.info("=" * 80)
        return True
    
    def save_to_parquet(self, data_dict, data_type='daily', year=None, month=None):
        """保存数据到Parquet格式（计算轨格式）"""
        if not data_dict:
            return
        
        all_dfs = []
        for stock_code, df in data_dict.items():
            df['stock_code'] = stock_code
            all_dfs.append(df)
        
        if not all_dfs:
            return
        
        combined_df = pd.concat(all_dfs, ignore_index=True)
        
        # 计算轨：转换为symbol_index
        combined_df = self.symbol_manager.add_index_to_dataframe(combined_df)
        
        combined_df['year'] = combined_df['date'].dt.year
        combined_df['month'] = combined_df['date'].dt.month
        
        for (year_val, month_val), group in combined_df.groupby(['year', 'month']):
            output_dir = os.path.join(self.raw_path, data_type, f'year={year_val}', f'month={month_val:02d}')
            os.makedirs(output_dir, exist_ok=True)
            
            output_path = os.path.join(output_dir, 'data.parquet')
            group.drop(['year', 'month'], axis=1).to_parquet(output_path, compression=self.config['storage']['compression'])
            logger.info(f'Saved {len(group)} records to {output_path}')
