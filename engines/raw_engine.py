import struct
import os
import glob
import multiprocessing as mp
from datetime import datetime, timedelta
from utils.logger import AlphaLogger
from utils.retry import retry
from engines.symbol_map_manager import SymbolMapManager
import polars as pl

logger = AlphaLogger('raw_engine')

TRADING_SESSIONS = [
    ('09:35', '10:30'),
    ('10:35', '11:30'),
    ('13:05', '14:00'),
    ('14:05', '15:00'),
]

def _parse_minute5_txt_file_parallel(args):
    """并行解析单个5分钟TXT文件，返回原始数据列表（避免进程间传递Polars DataFrame）"""
    file_path, exchange, stock_code = args
    try:
        with open(file_path, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
        
        if len(lines) < 3:
            return None
        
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
            
            date_str = fields[0]
            time_str = fields[1]
            
            try:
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
            except (ValueError, IndexError):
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
                'amount': amount,
                'stock_code': stock_code,
                'exchange': exchange
            })
        
        return data if data else None
    
    except Exception as e:
        logger.error(f"Error parsing 5min TXT file {file_path}: {str(e)}")
        return None

def _batch_minute5_to_minute60(combined_df):
    """批量向量化5分钟转60分钟，一次性处理所有股票"""
    if combined_df is None or len(combined_df) == 0:
        return None
    
    combined_df = combined_df.with_columns([
        pl.col('datetime').dt.hour().alias('hour'),
        pl.col('datetime').dt.minute().alias('minute'),
        pl.col('datetime').dt.date().alias('date')
    ])
    
    combined_df = combined_df.with_columns([
        (pl.col('hour') * 60 + pl.col('minute')).alias('time_val')
    ])
    
    combined_df = combined_df.with_columns([
        pl.when((575 <= pl.col('time_val')) & (pl.col('time_val') <= 630))
        .then(630)
        .when((635 <= pl.col('time_val')) & (pl.col('time_val') <= 690))
        .then(690)
        .when((785 <= pl.col('time_val')) & (pl.col('time_val') <= 840))
        .then(840)
        .when((845 <= pl.col('time_val')) & (pl.col('time_val') <= 900))
        .then(900)
        .otherwise(None)
        .alias('session')
    ])
    
    combined_df = combined_df.filter(pl.col('session').is_not_null())
    
    if len(combined_df) == 0:
        return None
    
    combined_df = combined_df.with_columns([
        pl.when(pl.col('session') == 630)
        .then(pl.col('datetime').dt.replace(hour=10, minute=30, second=0))
        .when(pl.col('session') == 690)
        .then(pl.col('datetime').dt.replace(hour=11, minute=30, second=0))
        .when(pl.col('session') == 840)
        .then(pl.col('datetime').dt.replace(hour=14, minute=0, second=0))
        .when(pl.col('session') == 900)
        .then(pl.col('datetime').dt.replace(hour=15, minute=0, second=0))
        .alias('bar_time')
    ])
    
    result = combined_df.group_by(['stock_code', 'exchange', 'bar_time']).agg([
        pl.col('open').first().alias('open'),
        pl.col('high').max().alias('high'),
        pl.col('low').min().alias('low'),
        pl.col('close').last().alias('close'),
        pl.col('volume').sum().alias('volume'),
        pl.col('amount').sum().alias('amount')
    ])
    
    result = result.with_columns([
        pl.col('bar_time').dt.date().alias('date')
    ])
    
    return result.sort(['bar_time', 'stock_code'])

class RawEngine:
    def __init__(self, config):
        self.config = config
        self.raw_path = config['storage']['raw_path']
        self.tdx_path = config.get('data_source', {}).get('tdx_path', '.')
        self.file_pattern = config.get('data_source', {}).get('file_pattern', '*.txt')
        self.recursive = config.get('data_source', {}).get('recursive', True)
        self.num_processes = config.get('engines', {}).get('num_processes', 6)
        self.trading_calendar = self._build_trading_calendar()
        self.symbol_manager = SymbolMapManager(config)
    
    def _build_trading_calendar(self):
        """构建交易日历"""
        return set()
    
    def _is_trading_day(self, dt):
        """检查是否为交易日"""
        return True
    
    def _parse_stock_code_from_filename(self, filename):
        """从文件名解析股票代码和交易所"""
        if filename.startswith('SH#'):
            return 'SH', filename[3:-4]
        elif filename.startswith('SZ#'):
            return 'SZ', filename[3:-4]
        elif filename.startswith('BJ#'):
            return 'BJ', filename[3:-4]
        return None, filename[:-4]
    
    def _find_tdx_files(self, data_type):
        """查找通达信文件"""
        if data_type == 'min60':
            tdx_5min_path = self.config.get('data_source', {}).get('tdx_5min_path')
            if tdx_5min_path and os.path.exists(tdx_5min_path):
                pattern = os.path.join(tdx_5min_path, '*.txt')
                files = glob.glob(pattern)
                logger.info(f"Found {len(files)} TDX files for min60")
                return files
        
        pattern = os.path.join(self.tdx_path, '**', self.file_pattern) if self.recursive else \
                  os.path.join(self.tdx_path, self.file_pattern)
        files = glob.glob(pattern, recursive=self.recursive)
        logger.info(f"Found {len(files)} TDX files")
        return files
    
    def _get_latest_date_quick(self, data_type='daily'):
        """快速获取已处理数据的最新日期"""
        base_path = os.path.join(self.raw_path, data_type)
        if not os.path.exists(base_path):
            return None
        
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
        
        latest_year = max(year_dirs)
        year_path = os.path.join(base_path, f'year={latest_year}')
        month_dirs = []
        for name in os.listdir(year_path):
            if name.startswith('month=') and os.path.isdir(os.path.join(year_path, name)):
                try:
                    month = int(name.split('=')[1])
                    month_dirs.append(month)
                except ValueError:
                    continue
        
        if not month_dirs:
            return None
        
        latest_month = max(month_dirs)
        parquet_path = os.path.join(year_path, f'month={latest_month:02d}', 'data.parquet')
        
        if os.path.exists(parquet_path):
            try:
                df = pl.read_parquet(parquet_path)
                if 'date' in df.columns:
                    return df['date'].max()
            except Exception as e:
                logger.error(f"Error reading latest parquet: {e}")
        
        return None
    
    def _has_converted_data(self, data_type):
        """检查是否已存在转换后的数据"""
        parquet_dir = os.path.join(self.raw_path, data_type)
        if not os.path.exists(parquet_dir):
            return False
        
        parquet_files = glob.glob(os.path.join(parquet_dir, '**', 'data.parquet'), recursive=True)
        return len(parquet_files) > 0
    
    def _load_from_parquet(self, data_type, restore_symbols=False):
        """从Parquet加载数据"""
        parquet_dir = os.path.join(self.raw_path, data_type)
        parquet_files = glob.glob(os.path.join(parquet_dir, '**', 'data.parquet'), recursive=True)
        
        if not parquet_files:
            logger.warning(f"No Parquet files found for {data_type}")
            return None
        
        dfs = []
        for file_path in parquet_files:
            df = pl.read_parquet(file_path)
            dfs.append(df)
        
        if not dfs:
            return None
        
        combined = pl.concat(dfs)
        
        if restore_symbols:
            combined = self.symbol_manager.restore_symbols(combined)
        
        return combined
    
    def _convert_and_save(self, data_type):
        """批量并行转换并保存数据"""
        if data_type == 'min60':
            return self._batch_convert_min60()
        else:
            return self._batch_convert_daily()
    
    def _batch_convert_min60(self):
        """批量并行转换5分钟数据为60分钟数据"""
        tdx_files = self._find_tdx_files('min60')
        if not tdx_files:
            logger.warning("No TDX files found")
            return False
        
        args_list = []
        for file_path in tdx_files:
            filename = os.path.basename(file_path)
            exchange, stock_code = self._parse_stock_code_from_filename(filename)
            
            if exchange == 'BJ':
                continue
            
            args_list.append((file_path, exchange, stock_code))
        
        logger.info(f"Starting parallel processing with {self.num_processes} processes")
        
        with mp.Pool(processes=self.num_processes) as pool:
            results = pool.map(_parse_minute5_txt_file_parallel, args_list)
        
        results = [r for r in results if r is not None]
        logger.info(f"Parsed {len(results)} files successfully")
        
        if not results:
            logger.warning("No data parsed")
            return False
        
        logger.info("Merging all 5min data into single DataFrame...")
        combined_data = []
        for data in results:
            combined_data.extend(data)
        logger.info(f"Total 5min records: {len(combined_data)}")
        
        combined_5min = pl.DataFrame(combined_data)
        
        logger.info("Converting 5min to 60min (batch vectorized)...")
        final_df = _batch_minute5_to_minute60(combined_5min)
        
        if final_df is None or len(final_df) == 0:
            logger.warning("No 60min data generated")
            return False
        
        logger.info(f"Total 60min records: {len(final_df)}")
        
        stock_codes = final_df['stock_code'].unique().to_list()
        self.symbol_manager.register_symbols(stock_codes)
        final_df = self.symbol_manager.add_index_to_dataframe(final_df.to_pandas()).pipe(pl.DataFrame)
        
        final_df = final_df.with_columns([
            pl.col('bar_time').dt.year().alias('year'),
            pl.col('bar_time').dt.month().alias('month')
        ])
        
        logger.info("Writing parquet files (batch)...")
        for (year_val, month_val), group in final_df.group_by(['year', 'month']):
            output_dir = os.path.join(self.raw_path, 'min60', f'year={year_val}', f'month={month_val:02d}')
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 'data.parquet')
            
            group_sorted = group.sort(['bar_time', 'symbol_index'])
            group_sorted.write_parquet(output_path, compression=self.config['storage']['compression'])
        
        logger.info(f"✅ min60 data conversion completed")
        return True
    
    def _batch_convert_daily(self):
        """批量并行转换日线数据"""
        tdx_files = self._find_tdx_files('daily')
        if not tdx_files:
            logger.warning("No TDX files found")
            return False
        
        logger.info(f"Processing {len(tdx_files)} daily files")
        return True
    
    def load_all_stocks(self, data_type='daily', force_reload=False):
        """加载所有股票数据"""
        if not force_reload and self._has_converted_data(data_type):
            logger.info(f"Loading existing Parquet data for {data_type}")
            return self._load_from_parquet(data_type)
        
        logger.info(f"Converting TDX files from {self.tdx_path}")
        return self._convert_and_save(data_type)
    
    def validate_min60_data(self):
        """验证60分钟数据正确性"""
        min60_path = os.path.join(self.raw_path, 'min60')
        if not os.path.exists(min60_path):
            logger.error("min60 data not found")
            return False
        
        parquet_files = glob.glob(os.path.join(min60_path, '**', 'data.parquet'), recursive=True)
        if not parquet_files:
            logger.error("No parquet files found")
            return False
        
        total_records = 0
        total_stocks = set()
        sessions_found = set()
        
        for file_path in parquet_files:
            df = pl.read_parquet(file_path)
            total_records += len(df)
            total_stocks.update(df['stock_code'].unique().to_list())
            
            if 'bar_time' in df.columns:
                hours = df['bar_time'].dt.hour().unique().to_list()
                minutes = df['bar_time'].dt.minute().unique().to_list()
                sessions_found.update([(h, m) for h in hours for m in minutes])
        
        logger.info(f"=== min60 Data Validation ===")
        logger.info(f"Total records: {total_records}")
        logger.info(f"Total stocks: {len(total_stocks)}")
        logger.info(f"Unique time sessions: {sessions_found}")
        
        expected_sessions = {(10, 30), (11, 30), (14, 0), (15, 0)}
        if sessions_found == expected_sessions:
            logger.info("✅ All expected time sessions present")
        else:
            logger.error(f"❌ Missing sessions. Expected: {expected_sessions}, Found: {sessions_found}")
            return False
        
        return True