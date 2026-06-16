import pandas as pd
import os
import numpy as np
import polars as pl
from pathlib import Path
from engines.factors_46 import compute_all_factors, compute_all_factors_parallel
from engines.symbol_map_manager import SymbolMapManager
from utils.logger import AlphaLogger
from utils.retry import retry
from alpha.event_generator import EventGenerator

logger = AlphaLogger('factor_engine')

class FactorEngine:
    def __init__(self, config):
        self.config = config
        self.raw_path = Path(config['storage']['raw_path'])
        self.factors_path = Path(config['storage']['factors_path'])
        self.symbol_manager = SymbolMapManager(config)
        self.event_generator = EventGenerator(config)

    def _get_month_partitions(self, freq='daily'):
        """获取所有月份分区，按时间排序"""
        freq_path = self.raw_path / freq
        if not freq_path.exists():
            logger.error(f"Raw path not found: {freq_path}")
            return []

        partitions = []
        for year_dir in sorted(freq_path.glob("year=*")):
            year = int(year_dir.name.split("=")[1])
            for month_dir in sorted(year_dir.glob("month=*")):
                month = int(month_dir.name.split("=")[1])
                partitions.append((year, month))

        return partitions

    def _load_all_data(self, freq='daily'):
        """一次性加载所有raw数据"""
        freq_path = self.raw_path / freq
        if not freq_path.exists():
            logger.error(f"Raw path not found: {freq_path}")
            return None

        dfs = []
        for year_dir in sorted(freq_path.glob("year=*")):
            for month_dir in sorted(year_dir.glob("month=*")):
                parquet_file = month_dir / 'data.parquet'
                if parquet_file.exists():
                    try:
                        df = pl.read_parquet(parquet_file)
                        dfs.append(df)
                    except Exception as e:
                        logger.error(f"Error loading {parquet_file}: {e}")

        if not dfs:
            return None

        combined = pl.concat(dfs, rechunk=True)
        
        # min60数据用stock_code，需要转换为symbol_index
        if freq == 'min60' and 'stock_code' in combined.columns and 'symbol_index' not in combined.columns:
            stock_codes = combined['stock_code'].to_list()
            symbol_indices = [self.symbol_manager.get_index(code) for code in stock_codes]
            combined = combined.with_columns(
                pl.Series("symbol_index", symbol_indices).cast(pl.Int32)
            )
        
        # 确定时间列
        time_col = 'datetime' if 'datetime' in combined.columns else 'date'
        combined = combined.sort(['symbol_index', time_col])
        return combined

    def build_event_factors(self, df, factor_names=None):
        """
        基于原始因子构建事件因子（扩展方法）

        Args:
            df: 包含原始因子的DataFrame（Pandas或Polars）
            factor_names: 需要处理的因子列表

        Returns:
            DataFrame: 包含原始因子+事件因子的数据
        """
        return self.event_generator.build_event_factors(df, factor_names)

    def rebuild_factors(self, freq='daily', confirm=True):
        """重建所有月份的因子（最高效版本：一次性计算所有）"""
        if not confirm:
            logger.info(f"Would rebuild factors for {freq}")
            return True

        # Step 1: 一次性加载所有数据
        logger.info("Step 1/4: Loading all raw data...")
        df_full = self._load_all_data(freq)
        if df_full is None or len(df_full) == 0:
            logger.error("No data loaded")
            return False
        logger.info(f"✓ Loaded {len(df_full)} records")

        # Step 2: 一次性计算所有因子！（并行版本，内存优化）
        # 系统只有6核6GB内存，使用n_jobs=2避免OOM
        logger.info("Step 2/4: Computing all factors in parallel (n_jobs=2)...")
        df_factor = compute_all_factors_parallel(df_full, freq, n_jobs=2)
        logger.info(f"✓ All factors computed, total {len(df_factor)} records")

        # Step 3: 获取所有月份
        partitions = self._get_month_partitions(freq)
        if not partitions:
            logger.error("No partitions found")
            return False
        logger.info(f"Found {len(partitions)} months to save")

        # Step 4: 按月份切片并保存
        logger.info("Step 3/4: Saving factor data by month...")
        # 确定时间列
        time_col = 'datetime' if 'datetime' in df_factor.columns else 'date'
        success_count = 0
        for year, month in partitions:
            try:
                df_out = df_factor.filter(
                    (pl.col(time_col).dt.year() == year) &
                    (pl.col(time_col).dt.month() == month)
                )
                if len(df_out) > 0:
                    out_dir = self.factors_path / freq / f"year={year}" / f"month={month:02d}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / "data.parquet"
                    df_out.write_parquet(out_path, compression=self.config['storage']['compression'])
                    logger.info(f"Saved {len(df_out)} records for {year}-{month:02d}")
                    success_count += 1
            except Exception as e:
                logger.error(f"Error saving {year}-{month:02d}: {e}")
                import traceback
                traceback.print_exc()

        logger.info(f"Step 4/4: ✓ Factor calculation completed: {success_count}/{len(partitions)} months saved")
        return success_count > 0

    def load_factors(self, freq='daily', restore_symbols=False):
        """加载因子数据"""
        all_data = []
        factors_dir = self.factors_path / freq

        if not factors_dir.exists():
            logger.warning(f"Factors directory not found: {factors_dir}")
            return None

        parquet_files = []
        for root, dirs, files in os.walk(factors_dir):
            for file in files:
                if file == 'data.parquet':
                    parquet_files.append(os.path.join(root, file))

        for parquet_file in parquet_files:
            try:
                df = pd.read_parquet(parquet_file)
                all_data.append(df)
            except Exception as e:
                logger.error(f"Error loading parquet file {parquet_file}: {e}")

        if all_data:
            factor_df = pd.concat(all_data, ignore_index=True)
            factor_df = factor_df.sort_values(['date', 'symbol_index']).reset_index(drop=True)

            if restore_symbols:
                factor_df = self.symbol_manager.restore_symbols_in_dataframe(factor_df)

            logger.info(f"Loaded {len(factor_df)} factor records")
            return factor_df

        return None

    def calculate_factors(self, stock_data_dict, finance_data=None):
        """兼容旧接口：直接计算股票数据的因子"""
        logger.info(f"Calculating factors for {len(stock_data_dict)} stocks (legacy interface)")

        if isinstance(stock_data_dict, dict):
            dfs = []
            for code, df in stock_data_dict.items():
                df = df.copy()
                df['symbol_index'] = self.symbol_manager.get_index(code) if isinstance(code, str) else code
                dfs.append(df)

            if dfs:
                combined = pd.concat(dfs, ignore_index=True)
                combined_pl = pl.from_pandas(combined)
                result = compute_all_factors(combined_pl, "daily")
                result_pd = result.to_pandas() if isinstance(result, pl.DataFrame) else result
                return result_pd

        return None

    def preprocess_factors(self, factor_df, winsorize=True, normalize=True):
        """预处理因子数据"""
        df = factor_df.copy()

        factor_names = [
            'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
            'qd', 'sd', 'zd', 'jqd', 'jsd', 'jzd',
            'mb', 'ub', 'lb', 'bb', 'band_width',
            'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
            'vol', 'mavol5', 'mavol35',
            'dif', 'dea', 'macd',
            'mtm', 'mtmma',
            'cci',
            'pdi', 'mdi', 'adx',
            'br', 'ar',
            'cr',
            'vr',
            'psy',
            'adtm',
            'k', 'd', 'j',
            'rsi1', 'rsi2', 'rsi3',
        ]

        numeric_cols = [col for col in factor_names if col in df.columns]
        df = self._fill_missing(df, numeric_cols)

        if winsorize:
            df = self._winsorize(df, numeric_cols)

        if normalize:
            df = self._normalize(df, numeric_cols)

        return df

    def _fill_missing(self, df, columns):
        """填充缺失值"""
        for col in columns:
            if col in df.columns:
                df[col] = df.groupby('symbol_index')[col].transform(lambda x: x.ffill().bfill())
        return df

    def _winsorize(self, df, columns, lower=0.01, upper=0.99):
        """Winsorize处理"""
        for col in columns:
            if col in df.columns:
                lower_val = df[col].quantile(lower)
                upper_val = df[col].quantile(upper)
                df[col] = np.clip(df[col], lower_val, upper_val)
        return df

    def _normalize(self, df, columns):
        """标准化处理"""
        for col in columns:
            if col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std
        return df

    def save_factors(self, factor_df, data_type='daily'):
        """保存因子数据到Parquet（兼容旧接口）"""
        if factor_df is None or len(factor_df) == 0:
            return

        if 'year' not in factor_df.columns:
            factor_df['year'] = pd.to_datetime(factor_df['date']).dt.year
            factor_df['month'] = pd.to_datetime(factor_df['date']).dt.month

        for (year_val, month_val), group in factor_df.groupby(['year', 'month']):
            output_dir = self.factors_path / data_type / f"year={year_val}" / f"month={month_val:02d}"
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_dir / "data.parquet"
            group.drop(['year', 'month'], axis=1, errors='ignore').to_parquet(
                output_path, compression=self.config['storage']['compression']
            )
            logger.info(f"Saved {len(group)} factor records to {output_path}")
    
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
        指定日期/月份区间重建因子数据
        
        Args:
            date_range_str: 日期/月份区间
            data_type: 'daily' 或 'min60'
            confirm: 是否确认执行
        """
        if not confirm:
            logger.info(f"Would repair factors {date_range_str} for {data_type}")
            return True
        
        try:
            parsed = self._parse_date_range(date_range_str)
            logger.info(f"开始修复因子 {date_range_str}, 类型: {parsed['type']}")
            
            # 加载所有raw数据
            df_full = self._load_all_data(data_type)
            if df_full is None or len(df_full) == 0:
                logger.error("无数据可处理")
                return False
            
            # 计算所有因子
            logger.info("计算所有因子...")
            df_factor = compute_all_factors(df_full, data_type)
            
            # 确定需要保存的月份
            partitions = self._get_month_partitions(data_type)
            # 过滤只需要保存的分区
            filtered_partitions = []
            for year, month in partitions:
                # 根据解析类型判断是否需要保存这个月
                if parsed['type'] == 'single':
                    # 单个日期：检查是否在这个月
                    if year == parsed['date'].year and month == parsed['date'].month:
                        filtered_partitions.append((year, month))
                elif parsed['type'] == 'range':
                    # 月份范围
                    if (year, month) >= (parsed['start'].year, parsed['start'].month) and \
                       (year, month) <= (parsed['end'].year, parsed['end'].month):
                        filtered_partitions.append((year, month))
                elif parsed['type'] == 'list':
                    # 多个日期：检查是否在这个月
                    has_date_in_month = False
                    for dt in parsed['dates']:
                        if year == dt.year and month == dt.month:
                            has_date_in_month = True
                            break
                    if has_date_in_month:
                        filtered_partitions.append((year, month))
                elif parsed['type'] == 'month':
                    # 单个月份
                    if year == parsed['year'] and month == parsed['month']:
                        filtered_partitions.append((year, month))
                elif parsed['type'] == 'year':
                    # 整个年份
                    if year == parsed['year']:
                        filtered_partitions.append((year, month))
            
            # 保存筛选后的分区
            logger.info(f"将保存 {len(filtered_partitions)} 个月份")
            success_count = 0
            time_col = "datetime" if "datetime" in df_factor.columns else "date"
            for year, month in filtered_partitions:
                df_out = df_factor.filter(
                    (pl.col(time_col).dt.year() == year) &
                    (pl.col(time_col).dt.month() == month)
                )
                if len(df_out) > 0:
                    out_dir = self.factors_path / data_type / f"year={year}" / f"month={month:02d}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / "data.parquet"
                    df_out.write_parquet(out_path, compression=self.config['storage']['compression'])
                    logger.info(f"Saved {len(df_out)} records for {year}-{month:02d}")
                    success_count += 1
            
            logger.info(f"✅ 因子修复 {date_range_str} 完成！成功 {success_count} 个月份")
            return True
            
        except Exception as e:
            logger.error(f"因子修复失败: {e}")
            return False
    
    def update(self, data_type='daily', confirm=False):
        """
        增量更新因子：只处理新的raw数据
        检查现有因子的最新日期，对比raw数据的最新日期，只处理新增的数据
        
        Args:
            data_type: 'daily' 或 'min60'
            confirm: 是否确认执行
        """
        from datetime import datetime
        
        logger.info(f"开始增量更新因子检查 {data_type}")
        
        # Step 1: 检查现有因子的最新日期
        latest_factor_date = None
        factors_dir = self.factors_path / data_type
        if factors_dir.exists():
            # 找最新的一个月
            latest_year, latest_month = None, None
            for year_dir in sorted(factors_dir.glob("year=*"), reverse=True):
                year = int(year_dir.name.split("=")[1])
                month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
                if month_dirs:
                    latest_month = int(month_dirs[0].name.split("=")[1])
                    latest_year = year
                    break
            
            if latest_year is not None and latest_month is not None:
                latest_file = factors_dir / f"year={latest_year}" / f"month={latest_month:02d}" / "data.parquet"
                if latest_file.exists():
                    df = pl.read_parquet(latest_file)
                    if len(df) > 0:
                        latest_factor_date = df['date'].max()
                        logger.info(f"现有因子最新日期: {latest_factor_date}")
        
        # Step 2: 检查raw数据的最新日期
        latest_raw_date = None
        raw_dir = Path(self.config['storage']['raw_path']) / data_type
        if raw_dir.exists():
            # 找最新的一个月
            latest_year, latest_month = None, None
            for year_dir in sorted(raw_dir.glob("year=*"), reverse=True):
                year = int(year_dir.name.split("=")[1])
                month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
                if month_dirs:
                    latest_month = int(month_dirs[0].name.split("=")[1])
                    latest_year = year
                    break
            
            if latest_year is not None and latest_month is not None:
                latest_file = raw_dir / f"year={latest_year}" / f"month={latest_month:02d}" / "data.parquet"
                if latest_file.exists():
                    import pandas as pd
                    df = pd.read_parquet(latest_file, columns=['date'])
                    if len(df) > 0:
                        latest_raw_date = df['date'].max()
                        logger.info(f"✅ raw数据最新日期: {latest_raw_date}")
        
        # Step 3: 检查是否需要更新
        if latest_factor_date is not None and latest_raw_date is not None and latest_factor_date >= latest_raw_date:
            logger.info("没有新增的raw数据，无需更新因子！")
            return True
        
        if not confirm:
            logger.info(f"检测到新的raw数据，如需更新请运行 dh.update(\"factor\", \"{data_type}\", confirm=True)")
            return True
        
        logger.info("检测到新的raw数据，开始计算因子...")
        
        # Step 4: 加载所有raw数据并计算所有因子
        df_full = self._load_all_data(data_type)
        if df_full is None or len(df_full) == 0:
            logger.warning("无数据可处理")
            return False
        
        logger.info("计算所有因子...")
        df_factor = compute_all_factors(df_full, data_type)
        
        # Step 5: 确定需要保存的月份
        if latest_factor_date is None:
            logger.info("无现有因子，保存全量")
            partitions = self._get_month_partitions(data_type)
        else:
            # 只保存比现有因子更新的数据，以及包含最新日期的那个月
            partitions = []
            for year, month in self._get_month_partitions(data_type):
                # 用这个月的中间日期判断
                mid_month = datetime(year, month, 15)
                if mid_month > latest_factor_date:
                    partitions.append((year, month))
                # 确保也保存包含最新日期的那个月（可能那个月有新数据）
                elif year == latest_factor_date.year and month == latest_factor_date.month:
                    if (year, month) not in partitions:
                        partitions.append((year, month))
            
            if partitions:
                logger.info(f"需要保存的月份: {len(partitions)} 个（包含最新月份以合并）")
        
        # Step 6: 保存
        success_count = 0
        total_records = 0
        for year, month in partitions:
            df_out = df_factor.filter(
                (pl.col("date").dt.year() == year) &
                (pl.col("date").dt.month() == month)
            )
            if len(df_out) > 0:
                total_records += len(df_out)
                out_dir = self.factors_path / data_type / f"year={year}" / f"month={month:02d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / "data.parquet"
                
                # 如果这个月已存在，我们只需要替换比 latest_factor_date 新的数据
                # 但为了简单且正确，我们直接完全覆盖这个月（因为 factor 计算需要依赖历史）
                df_out.write_parquet(out_path, compression=self.config['storage']['compression'])
                logger.info(f"Saved {len(df_out)} records for {year}-{month:02d}")
                success_count += 1
        
        if success_count == 0:
            logger.info("无新增因子需要更新")
        else:
            logger.info("=" * 80)
            logger.info("✅ 因子增量更新完成！")
            logger.info(f"- 处理记录数: {total_records:,}")
            logger.info(f"- 保存月份数: {success_count}")
            logger.info("=" * 80)
        
        return True
