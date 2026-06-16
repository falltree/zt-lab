import pandas as pd
import numpy as np
from datetime import datetime
from utils.logger import AlphaLogger

logger = AlphaLogger('resampler')

class Resampler:
    def __init__(self, config):
        self.config = config
        self.dividend_data = None
    
    def minute_to_daily(self, minute_df):
        """将分钟数据重采样为日线数据"""
        if 'datetime' not in minute_df.columns:
            logger.error("Minute data must have 'datetime' column")
            return None
        
        df = minute_df.copy()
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
        return daily_df
    
    def resample_minute(self, minute_df, freq='60T'):
        """将分钟数据重采样为指定频率"""
        if 'datetime' not in minute_df.columns:
            logger.error("Minute data must have 'datetime' column")
            return None
        
        df = minute_df.copy().set_index('datetime')
        
        resampled = df.resample(freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'amount': 'sum'
        }).reset_index()
        
        resampled['stock_code'] = minute_df['stock_code'].iloc[0]
        return resampled.dropna()
    
    def minute5_to_minute60(self, minute5_df):
        """
        将5分钟数据转换为60分钟数据
        
        Args:
            minute5_df: 5分钟K线数据，包含datetime, open, high, low, close, volume, amount
        
        Returns:
            60分钟K线数据
        """
        if 'datetime' not in minute5_df.columns:
            logger.error("Minute data must have 'datetime' column")
            return None
        
        df = minute5_df.copy().set_index('datetime')
        
        # 按60分钟重采样
        resampled = df.resample('60T').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'amount': 'sum',
            'stock_code': 'first'
        }).reset_index()
        
        # 移除只有部分数据的时段（如开盘前和收盘后的数据）
        resampled = resampled.dropna()
        
        # 过滤掉不完整的60分钟Bar（如09:35, 10:35等不是整点开始的）
        if not resampled.empty:
            resampled['minute'] = resampled['datetime'].dt.minute
            resampled['hour'] = resampled['datetime'].dt.hour
            
            # A股交易时段：09:30-11:30, 13:00-15:00
            # 60分钟K线应该是从09:30, 10:30, 11:30, 13:00, 14:00开始
            valid_hours = [9, 10, 11, 13, 14]
            resampled = resampled[
                (resampled['minute'] == 30) | 
                ((resampled['hour'] == 13) & (resampled['minute'] == 0)) |
                ((resampled['hour'] == 14) & (resampled['minute'] == 0))
            ]
            
            resampled = resampled.drop(['minute', 'hour'], axis=1)
        
        logger.info(f"Converted 5min to 60min: {len(minute5_df)} -> {len(resampled)} bars")
        return resampled
    
    def parse_minute5_txt(self, file_path):
        """
        解析通达信5分钟TXT文件
        
        文件格式（与日线TXT类似，但时间精确到分钟）：
        第一行：股票代码、名称、数据周期（5分钟线）
        第二行：表头（日期 时间 开盘 最高 最低 收盘 成交量 成交额）
        第三行开始：数据
        """
        try:
            with open(file_path, 'r', encoding='gbk') as f:
                lines = f.readlines()
            
            if len(lines) < 3:
                logger.warning(f"File {file_path} has insufficient lines")
                return None
            
            # 解析第一行
            first_line = lines[0].strip()
            parts = first_line.split()
            stock_code = parts[0]
            stock_name = parts[1] if len(parts) > 1 else ''
            data_cycle = parts[2] if len(parts) > 2 else ''
            
            logger.debug(f"Parsed 5min TXT: {stock_code} {stock_name} {data_cycle}")
            
            # 解析数据行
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
                
                # 解析日期和时间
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
                
                try:
                    open_price = float(fields[2])
                    high_price = float(fields[3])
                    low_price = float(fields[4])
                    close_price = float(fields[5])
                    volume = int(fields[6]) * 100  # 手 -> 股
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
    
    def align_to_market_hours(self, minute_df):
        """对齐到市场交易时间"""
        df = minute_df.copy()
        df['time'] = df['datetime'].dt.time
        
        market_open = pd.Timestamp('09:30:00').time()
        market_close = pd.Timestamp('15:00:00').time()
        
        df = df[(df['time'] >= market_open) & (df['time'] <= market_close)]
        return df
    
    def fill_missing_minutes(self, minute_df):
        """填充缺失的分钟数据"""
        df = minute_df.copy()
        df = df.set_index('datetime')
        
        full_index = pd.date_range(
            start=df.index.min(),
            end=df.index.max(),
            freq='1T'
        )
        
        df = df.reindex(full_index)
        df['volume'] = df['volume'].fillna(0)
        df['amount'] = df['amount'].fillna(0)
        df['open'] = df['open'].fillna(method='ffill')
        df['high'] = df['high'].fillna(df['open'])
        df['low'] = df['low'].fillna(df['open'])
        df['close'] = df['close'].fillna(method='ffill')
        df['stock_code'] = df['stock_code'].fillna(method='ffill')
        
        return df.reset_index().rename(columns={'index': 'datetime'})
    
    def adjust_prices(self, df, adjust_type='forward'):
        """价格复权处理"""
        df = df.copy().sort_values('date' if 'date' in df.columns else 'datetime').reset_index(drop=True)
        
        if len(df) < 2:
            logger.warning("Not enough data for adjustment")
            return df
        
        df['return'] = df['close'].pct_change().fillna(0)
        
        if adjust_type == 'forward':
            df['adjust_factor'] = (1 + df['return']).iloc[::-1].cumprod().iloc[::-1]
            if df['adjust_factor'].iloc[0] != 0:
                df['adjust_factor'] = df['adjust_factor'] / df['adjust_factor'].iloc[0]
        else:
            df['adjust_factor'] = (1 + df['return']).cumprod()
        
        df['adj_close'] = df['close'] * df['adjust_factor']
        df['adj_open'] = df['open'] * df['adjust_factor']
        df['adj_high'] = df['high'] * df['adjust_factor']
        df['adj_low'] = df['low'] * df['adjust_factor']
        
        logger.debug(f"Price adjustment completed")
        return df
    
    def set_dividend_data(self, dividend_data):
        """设置分红送股数据"""
        self.dividend_data = dividend_data
    
    def adjust_prices_with_dividend(self, df, adjust_type='forward'):
        """使用分红送股数据进行精确复权"""
        if self.dividend_data is None:
            logger.warning("No dividend data available, using simple adjustment")
            return self.adjust_prices(df, adjust_type)
        
        df = df.copy().sort_values('date' if 'date' in df.columns else 'datetime').reset_index(drop=True)
        stock_code = df['stock_code'].iloc[0]
        
        stock_dividends = self.dividend_data[
            self.dividend_data['stock_code'] == stock_code
        ].sort_values('ex_date')
        
        df['adjust_factor'] = 1.0
        current_factor = 1.0
        
        for i, row in df.iterrows():
            date = row['date'] if 'date' in df.columns else row['datetime']
            
            recent_dividends = stock_dividends[stock_dividends['ex_date'] <= date]
            
            for _, div_row in recent_dividends.iterrows():
                if div_row['bonus_shares'] > 0:
                    current_factor *= (1 + div_row['bonus_shares'] / 10)
                
                if div_row['rights_issue_price'] > 0 and div_row['rights_issue_ratio'] > 0:
                    current_factor *= (1 + div_row['rights_issue_ratio'] / 10)
            
            df.loc[i, 'adjust_factor'] = current_factor
        
        if adjust_type == 'forward':
            df['adjust_factor'] = df['adjust_factor'] / df['adjust_factor'].iloc[-1]
        
        df['adj_close'] = df['close'] * df['adjust_factor']
        df['adj_open'] = df['open'] * df['adjust_factor']
        df['adj_high'] = df['high'] * df['adjust_factor']
        df['adj_low'] = df['low'] * df['adjust_factor']
        
        logger.info(f"Precise price adjustment completed for {stock_code}")
        return df