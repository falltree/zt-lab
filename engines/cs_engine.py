import os
import polars as pl
import time
from pathlib import Path
from utils.logger import AlphaLogger
from engines.symbol_map_manager import SymbolMapManager

logger = AlphaLogger('cs_engine')

class CSEngine:
    """横截面数据处理引擎 - 双轨系统 - 优化版（分年处理，内存友好）"""

    def __init__(self, config):
        self.config = config
        self.symbol_manager = SymbolMapManager(config)

    def load_all_factors(self, freq):
        """加载所有年份的因子数据"""
        factor_path = Path(self.config['storage']['factors_path']) / freq
        if not factor_path.exists():
            return None

        dfs = []
        for year_dir in sorted(factor_path.glob("year=*")):
            for month_dir in sorted(year_dir.glob("month=*")):
                data_file = month_dir / "data.parquet"
                if data_file.exists():
                    df = pl.read_parquet(data_file)
                    dfs.append(df)

        if not dfs:
            return None

        combined = pl.concat(dfs, rechunk=True)
        time_col = 'datetime' if 'datetime' in combined.columns else 'date'
        combined = combined.sort([time_col, 'symbol_index'])
        return combined

    def load_factors_for_year(self, freq, year):
        """加载一年的因子数据"""
        factor_path = Path(self.config['storage']['factors_path']) / freq / f"year={year}"
        if not factor_path.exists():
            return None

        dfs = []
        for month_dir in sorted(factor_path.glob("month=*")):
            data_file = month_dir / "data.parquet"
            if data_file.exists():
                df = pl.read_parquet(data_file)
                dfs.append(df)

        if not dfs:
            return None

        combined = pl.concat(dfs, rechunk=True)
        time_col = 'datetime' if 'datetime' in combined.columns else 'date'
        combined = combined.sort([time_col, 'symbol_index'])
        return combined

    def rank_factors_by_date(self, factor_df):
        """对每个日期的横截面数据进行排名（高效向量版）"""
        time_col = 'datetime' if 'datetime' in factor_df.columns else 'date'
        exclude_cols = ['datetime', 'date', 'symbol_index', '__index_level_0__', 
                        'stock_code', 'open', 'high', 'low', 'close', 'volume', 'amount']
        factor_cols = [col for col in factor_df.columns if col not in exclude_cols]
        df_out = factor_df.clone()
        
        for col in factor_cols:
            df_out = df_out.with_columns(
                pl.col(col).rank().over(time_col).alias(f"{col}_rank")
            )
        return df_out

    def standardize_factors_by_date(self, factor_df):
        """对每个日期的横截面数据进行标准化（高效向量版，优化内存使用）
        
        注意：只对因子列进行z-score标准化，生成 *_std 列
        rank属于训练特征工程，不在这里生成
        """
        time_col = 'datetime' if 'datetime' in factor_df.columns else 'date'
        exclude_cols = ['datetime', 'date', 'symbol_index', '__index_level_0__',
                        'stock_code', 'open', 'high', 'low', 'close', 'volume', 'amount']
        factor_cols = [col for col in factor_df.columns if col not in exclude_cols]
        df_out = factor_df.clone()

        for col in factor_cols:
            df_out = df_out.with_columns([
                ((pl.col(col) - pl.col(col).mean().over(time_col)) /
                 pl.col(col).std().over(time_col)).alias(f"{col}_std")
            ])
        return df_out

    def build_all_cross_sections(self, factor_df):
        """构建所有日期的横截面数据（只做标准化，不生成rank）
        
        注意：rank属于训练特征工程，应该在TrainHub.loader中动态生成
        CS Engine只负责保存纯净的横截面标准化因子数据
        """
        cs_df = self.standardize_factors_by_date(factor_df)
        return cs_df

    def save_cross_sections(self, cs_df, data_type='daily'):
        """保存横截面数据，按月份分区"""
        if cs_df is None or len(cs_df) == 0:
            return

        time_col = 'datetime' if 'datetime' in cs_df.columns else 'date'
        cs_df = cs_df.with_columns([
            pl.col(time_col).dt.year().alias('year'),
            pl.col(time_col).dt.month().alias('month')
        ])
        
        partitions = cs_df.partition_by(['year', 'month'])
        for part in partitions:
            year_val = part['year'][0]
            month_val = part['month'][0]
            output_dir = Path(self.config['storage']['cs_path']) / data_type / f"year={year_val}" / f"month={month_val:02d}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            output_path = output_dir / "data.parquet"
            part_saved = part.drop(['year', 'month'])
            part_saved.write_parquet(output_path, compression=self.config['storage']['compression'])
            logger.info(f"Saved {len(part_saved)} records to year={year_val}/month={month_val:02d}")

    def rebuild_cs_efficient(self, freq='daily', confirm=False):
        """一站式重建全量CS缓存（分年处理，内存友好）"""
        if not confirm:
            logger.info(f"Would rebuild CS for {freq}")
            return True

        start_time = time.time()
        
        # 清理旧的CS数据
        cs_path = Path(self.config['storage']['cs_path']) / freq
        if cs_path.exists():
            import shutil
            shutil.rmtree(cs_path)
            logger.info(f"Cleaned old CS path: {cs_path}")

        # 获取年份列表
        factor_path = Path(self.config['storage']['factors_path']) / freq
        year_dirs = sorted([d for d in factor_path.glob("year=*") if d.is_dir()])
        years = [int(d.name.split("=")[1]) for d in year_dirs]
        
        logger.info(f"Found {len(years)} years of data to process")
        
        # 分年处理
        for year in years:
            logger.info(f"Processing year {year}...")
            factor_df = self.load_factors_for_year(freq, year)
            
            if factor_df is not None and len(factor_df) > 0:
                logger.info(f"  Loaded {len(factor_df)} records for year {year}")
                cs_df = self.build_all_cross_sections(factor_df)
                self.save_cross_sections(cs_df, freq)
            else:
                logger.warning(f"  No data for year {year}")

        # 结束计时
        end_time = time.time()
        total_time = end_time - start_time
        logger.info(f"✅ FULL CS Rebuild completed in {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
        return True

    def load_cross_sections(self, data_type='daily', restore_symbols=False):
        """
        加载横截面数据
        
        Args:
            data_type: 数据类型 ('daily', 'min60')
            restore_symbols: 观测轨=True，计算轨=False
        """
        all_data = []
        cs_dir = Path(self.config['storage']['cs_path']) / data_type

        if not cs_dir.exists():
            logger.warning(f"Cross-section directory not found: {cs_dir}")
            return None

        parquet_files = []
        for root, dirs, files in os.walk(cs_dir):
            for file in files:
                if file == 'data.parquet':
                    parquet_files.append(os.path.join(root, file))

        for parquet_file in sorted(parquet_files):
            try:
                df = pl.read_parquet(parquet_file)
                all_data.append(df)
            except Exception as e:
                logger.error(f"Error loading parquet file {parquet_file}: {e}")

        if all_data:
            cs_df = pl.concat(all_data, rechunk=True)
            cs_df = cs_df.sort(['date', 'symbol_index'])

            if restore_symbols:
                cs_df_pd = cs_df.to_pandas()
                cs_df_pd = self.symbol_manager.restore_symbols_in_dataframe(cs_df_pd)
                cs_df = pl.from_pandas(cs_df_pd)

            logger.info(f"Loaded {len(cs_df)} cross-section records")
            return cs_df

        return None
    
    def _parse_date_range(self, date_str):
        """解析日期区间字符串（与raw_engine一致）"""
        from datetime import datetime
        if '-' in date_str and len(date_str.split('-')) == 3:
            dt = datetime.strptime(date_str, '%Y-%m-%d')
            return {'type': 'single', 'date': dt}
        elif '-' in date_str and len(date_str.split('-')) == 2:
            start_str, end_str = date_str.split('-', 1)
            if len(start_str) == 6 and len(end_str) == 6:
                start_dt = datetime(int(start_str[:4]), int(start_str[4:6]), 1)
                end_dt = datetime(int(end_str[:4]), int(end_str[4:6]), 1)
                return {'type': 'range', 'start': start_dt, 'end': end_dt}
        elif ',' in date_str:
            from datetime import datetime
            dates = [datetime.strptime(d.strip(), '%Y-%m-%d') for d in date_str.split(',')]
            return {'type': 'list', 'dates': dates}
        elif len(date_str) == 6:
            from datetime import datetime
            dt = datetime(int(date_str[:4]), int(date_str[4:6]), 1)
            return {'type': 'month', 'year': dt.year, 'month': dt.month}
        elif len(date_str) == 4:
            return {'type': 'year', 'year': int(date_str)}
        raise ValueError(f"无法解析的日期格式: {date_str}")
    
    def repair(self, date_range_str, data_type='daily', confirm=False):
        """
        指定日期/月份区间重建横截面数据
        
        Args:
            date_range_str: 日期/月份区间
            data_type: 'daily' 或 'min60'
            confirm: 是否确认执行
        """
        if not confirm:
            logger.info(f"Would repair CS {date_range_str} for {data_type}")
            return True
        
        try:
            parsed = self._parse_date_range(date_range_str)
            logger.info(f"开始修复CS {date_range_str}, 类型: {parsed['type']}")
            
            # 加载所有因子数据
            logger.info("Step 1/3: 加载因子数据...")
            df_full = self.load_all_factors(data_type)
            if df_full is None or len(df_full) == 0:
                logger.error("无因子数据可处理")
                return False
            
            # 过滤只需要的数据
            time_col = 'datetime' if 'datetime' in df_full.columns else 'date'
            filtered_df = None
            if parsed['type'] == 'single':
                filtered_df = df_full.filter(pl.col(time_col) == parsed['date'])
            elif parsed['type'] == 'range':
                filtered_df = df_full.filter(
                    (pl.col(time_col) >= parsed['start']) & 
                    (pl.col(time_col) <= parsed['end'])
                )
            elif parsed['type'] == 'list':
                filtered_df = df_full.filter(pl.col(time_col).is_in(parsed['dates']))
            elif parsed['type'] == 'month':
                filtered_df = df_full.filter(
                    (pl.col(time_col).dt.year() == parsed['year']) & 
                    (pl.col(time_col).dt.month() == parsed['month'])
                )
            elif parsed['type'] == 'year':
                filtered_df = df_full.filter(pl.col(time_col).dt.year() == parsed['year'])
            
            if filtered_df is None or len(filtered_df) == 0:
                logger.warning("无数据可处理")
                return False
            
            # 构建横截面
            logger.info("Step 2/3: 构建横截面...")
            cs_df = self.build_all_cross_sections(filtered_df)
            
            # 保存
            logger.info("Step 3/3: 保存数据...")
            self.save_cross_sections(cs_df, data_type)
            
            logger.info(f"✅ CS修复 {date_range_str} 完成！")
            return True
            
        except Exception as e:
            logger.error(f"CS修复失败: {e}")
            return False
    
    def update(self, data_type='daily', confirm=False):
        """
        增量更新CS：只处理新的因子数据
        检查现有CS的最新日期，对比因子数据的最新日期，只处理新增的数据
        
        Args:
            data_type: 'daily' 或 'min60'
            confirm: 是否确认执行
        """
        from datetime import datetime
        
        logger.info(f"开始增量更新CS检查 {data_type}")
        
        # Step 1: 检查现有CS的最新日期
        latest_cs_date = None
        cs_path = Path(self.config['storage']['cs_path']) / data_type
        if cs_path.exists():
            # 找最新的一个月
            latest_year, latest_month = None, None
            for year_dir in sorted(cs_path.glob("year=*"), reverse=True):
                year = int(year_dir.name.split("=")[1])
                month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
                if month_dirs:
                    latest_month = int(month_dirs[0].name.split("=")[1])
                    latest_year = year
                    break
            
            if latest_year is not None and latest_month is not None:
                latest_file = cs_path / f"year={latest_year}" / f"month={latest_month:02d}" / "data.parquet"
                if latest_file.exists():
                    df = pl.read_parquet(latest_file)
                    if len(df) > 0:
                        time_col = 'datetime' if 'datetime' in df.columns else 'date'
                        latest_cs_date = df[time_col].max()
                        logger.info(f"现有CS最新日期: {latest_cs_date}")
        
        # Step 2: 检查因子数据的最新日期
        latest_factor_date = None
        factor_path = Path(self.config['storage']['factors_path']) / data_type
        if factor_path.exists():
            # 找最新的一个月
            latest_year, latest_month = None, None
            for year_dir in sorted(factor_path.glob("year=*"), reverse=True):
                year = int(year_dir.name.split("=")[1])
                month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
                if month_dirs:
                    latest_month = int(month_dirs[0].name.split("=")[1])
                    latest_year = year
                    break
            
            if latest_year is not None and latest_month is not None:
                latest_file = factor_path / f"year={latest_year}" / f"month={latest_month:02d}" / "data.parquet"
                if latest_file.exists():
                    df = pl.read_parquet(latest_file)
                    if len(df) > 0:
                        time_col = 'datetime' if 'datetime' in df.columns else 'date'
                        latest_factor_date = df[time_col].max()
                        logger.info(f"✅ 因子数据最新日期: {latest_factor_date}")
        
        # Step 3: 检查是否需要更新
        if latest_cs_date is not None and latest_factor_date is not None and latest_cs_date >= latest_factor_date:
            logger.info("没有新增的因子数据，无需更新CS！")
            return True
        
        if not confirm:
            logger.info(f"检测到新的因子数据，如需更新请运行 dh.update(\"cs\", \"{data_type}\", confirm=True)")
            return True
        
        logger.info("检测到新的因子数据，开始构建横截面...")
        
        # Step 4: 加载所有因子数据
        logger.info("加载因子数据...")
        df_full = self.load_all_factors(data_type)
        if df_full is None or len(df_full) == 0:
            logger.warning("无数据可处理")
            return False
        
        # Step 5: 确定需要保存的月份
        time_col = 'datetime' if 'datetime' in df_full.columns else 'date'
        if latest_cs_date is None:
            logger.info("无现有CS，保存全量")
            filtered_df = df_full
        else:
            # 只处理比现有CS更新的数据，以及包含最新日期的那个月
            filtered_df = df_full.filter(
                (pl.col(time_col) > latest_cs_date) | 
                (
                    (pl.col(time_col).dt.year() == latest_cs_date.year) & 
                    (pl.col(time_col).dt.month() == latest_cs_date.month)
                )
            )
        
        if len(filtered_df) == 0:
            logger.info("无新增数据需要更新")
            return True
        
        # Step 6: 构建并保存
        logger.info("构建横截面...")
        cs_df = self.build_all_cross_sections(filtered_df)
        
        logger.info("保存数据...")
        self.save_cross_sections(cs_df, data_type)
        
        # 统计执行情况
        total_records = len(cs_df)
        # 从cs_df临时加year和month用于统计
        cs_df_time_col = 'datetime' if 'datetime' in cs_df.columns else 'date'
        cs_df_temp = cs_df.with_columns([
            pl.col(cs_df_time_col).dt.year().alias('year'),
            pl.col(cs_df_time_col).dt.month().alias('month')
        ])
        month_count = len(cs_df_temp.select(['year', 'month']).unique())
        
        logger.info("=" * 80)
        logger.info("✅ CS增量更新完成！")
        logger.info(f"- 处理记录数: {total_records:,}")
        logger.info(f"- 涉及月份数: {month_count}")
        logger.info("=" * 80)
        return True
