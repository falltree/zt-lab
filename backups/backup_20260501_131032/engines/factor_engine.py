import pandas as pd
import os
import numpy as np
import polars as pl
from pathlib import Path
from multiprocessing import Pool, cpu_count
from engines.factors_46 import compute_all_factors
from engines.symbol_map_manager import SymbolMapManager
from utils.logger import AlphaLogger
from utils.retry import retry

logger = AlphaLogger('factor_engine')

class FactorEngine:
    def __init__(self, config):
        self.config = config
        self.num_processes = config['engines']['num_processes']
        self.raw_path = Path(config['storage']['raw_path'])
        self.factors_path = Path(config['storage']['factors_path'])
        self.symbol_manager = SymbolMapManager(config)
        self.warmup_months = 12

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
                partitions.append((year, month, month_dir))

        return partitions

    def _get_history_warmup_paths(self, freq, target_year, target_month):
        """获取足够的历史分区（覆盖warmup窗口）"""
        all_partitions = self._get_month_partitions(freq)

        target_idx = None
        for i, (y, m, _) in enumerate(all_partitions):
            if y == target_year and m == target_month:
                target_idx = i
                break

        if target_idx is None:
            logger.error(f"Partition not found: year={target_year}, month={target_month}")
            return []

        start_idx = max(0, target_idx - self.warmup_months)
        return all_partitions[start_idx:target_idx + 1]

    def _load_month_data(self, partition_paths, freq='daily'):
        """一次性加载所有分区数据"""
        dfs = []
        for year, month, path in partition_paths:
            parquet_file = path / 'data.parquet'
            if parquet_file.exists():
                try:
                    df = pl.read_parquet(parquet_file)
                    dfs.append(df)
                except Exception as e:
                    logger.error(f"Error loading {parquet_file}: {e}")

        if not dfs:
            return None

        combined = pl.concat(dfs, rechunk=True)
        combined = combined.sort(['symbol_index', 'date'])
        return combined

    def _process_month_partition(self, args):
        """处理单个月份分区（子进程调用）"""
        freq, year, month, history_paths = args

        try:
            logger.info(f"Processing {year}-{month:02d} with {len(history_paths)} history partitions")

            df = self._load_month_data(history_paths, freq)
            if df is None or len(df) == 0:
                logger.warning(f"No data for {year}-{month:02d}")
                return False

            df_factor = compute_all_factors(df, freq)

            df_out = df_factor.filter(
                (pl.col("date").dt.year() == year) &
                (pl.col("date").dt.month() == month)
            )

            out_dir = self.factors_path / freq / f"year={year}" / f"month={month:02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "data.parquet"

            df_out.write_parquet(out_path, compression=self.config['storage']['compression'])
            logger.info(f"Saved {len(df_out)} records to {out_path}")
            return True

        except Exception as e:
            logger.error(f"Error processing {year}-{month}: {e}")
            import traceback
            traceback.print_exc()
            return False

    def rebuild_factors(self, freq='daily', confirm=True):
        """重建所有月份的因子（滑动窗口模式）"""
        if not confirm:
            logger.info(f"Would rebuild factors for {freq}")
            return True

        partitions = self._get_month_partitions(freq)
        if not partitions:
            logger.error("No partitions found")
            return False

        logger.info(f"Found {len(partitions)} partitions to process")

        tasks = []
        for year, month, _ in partitions:
            history_paths = self._get_history_warmup_paths(freq, year, month)
            if history_paths:
                tasks.append((freq, year, month, history_paths))

        logger.info(f"Starting factor calculation for {len(tasks)} months")

        with Pool(processes=self.num_processes) as pool:
            results = pool.map(self._process_month_partition, tasks)

        success_count = sum(1 for r in results if r)
        logger.info(f"Factor calculation completed: {success_count}/{len(tasks)} successful")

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