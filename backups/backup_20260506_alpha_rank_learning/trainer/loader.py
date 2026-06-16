"""
数据加载器 - 支持多周期数据加载和特征融合

核心功能:
    1. 多周期CS数据加载 (daily + min60)
    2. 多周期特征融合 (MultiFreqFeatureBuilder)
    3. 增量数据加载
"""

import pandas as pd
import polars as pl
import dask.dataframe as dd
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Dict, List, Tuple, Union
from utils.logger import AlphaLogger

logger = AlphaLogger('loader')

class Loader:
    """多周期数据加载器 - 支持日线+60min并行读取"""

    DEFAULT_PERIODS = ['daily', 'min60']
    SUPPORTED_PERIODS = ['daily', 'min60', 'min30', 'min15', 'weekly']

    def __init__(self, config, periods: List[str] = None):
        self.config = config
        self.periods = periods or self.DEFAULT_PERIODS
        self.cache = {}
        self.max_workers = config.get('engines', {}).get('num_processes', 4)

        self.cs_path = Path(config['storage']['cs_path'])
        self.factors_path = Path(config['storage']['factors_path'])

        self._init_feature_builder()

    def _init_feature_builder(self):
        """初始化多周期特征融合器"""
        try:
            from engines.multi_freq_feature_builder import MultiFreqFeatureBuilder
            self.feature_builder = MultiFreqFeatureBuilder(self.config)
            logger.info("MultiFreqFeatureBuilder initialized")
        except ImportError:
            logger.warning("MultiFreqFeatureBuilder not available, using legacy aggregation")
            self.feature_builder = None

    def load_cs_data(self, periods: List[str] = None, parallel: bool = True) -> Dict[str, pl.DataFrame]:
        """加载横截面数据 - 多周期"""
        if periods is None:
            periods = self.periods

        periods = [p for p in periods if p in self.SUPPORTED_PERIODS]
        if not periods:
            logger.warning(f"No valid periods specified. Available: {self.SUPPORTED_PERIODS}")
            return {}

        cache_key = tuple(sorted(periods))
        if cache_key in self.cache:
            logger.debug(f"Loaded from cache: {cache_key}")
            return self.cache[cache_key]

        if parallel and len(periods) > 1:
            result = self._load_parallel(periods)
        else:
            result = self._load_sequential(periods)

        self.cache[cache_key] = result
        return result

    def _load_parallel(self, periods: List[str]) -> Dict[str, pl.DataFrame]:
        """并行加载多周期数据"""
        logger.info(f"Loading {len(periods)} periods in parallel: {periods}")

        result = {}
        with ThreadPoolExecutor(max_workers=min(len(periods), self.max_workers)) as executor:
            future_to_period = {
                executor.submit(self._load_single_period, period): period
                for period in periods
            }

            for future in as_completed(future_to_period):
                period = future_to_period[future]
                try:
                    df = future.result()
                    if df is not None:
                        result[period] = df
                        logger.info(f"Loaded {period}: {len(df)} records")
                except Exception as e:
                    logger.error(f"Failed to load {period}: {e}")

        return result

    def _load_sequential(self, periods: List[str]) -> Dict[str, pl.DataFrame]:
        """顺序加载多周期数据"""
        result = {}
        for period in periods:
            df = self._load_single_period(period)
            if df is not None:
                result[period] = df
        return result

    def _load_single_period(self, period: str, years: List[int] = None) -> Optional[pl.DataFrame]:
        """加载单个周期的数据 - 支持按年加载"""
        cache_key = f"cs_{period}"
        if cache_key in self.cache and years is None:
            return self.cache[cache_key]

        path = self.cs_path / period
        if not path.exists():
            logger.warning(f"Path not found: {path}")
            return None

        try:
            year_dirs = sorted([d for d in path.iterdir() if d.is_dir() and d.name.startswith('year=')])

            if not year_dirs:
                df = pl.read_parquet(path)
                df = self._clean_non_factor_columns(df)
                self.cache[cache_key] = df
                logger.info(f"Loaded {period} CS data: {len(df)} records")
                return df

            if years is not None:
                year_dirs = [d for d in year_dirs if int(d.name.split('=')[1]) in years]

            if not year_dirs:
                year_dirs = sorted([d for d in path.iterdir() if d.is_dir() and d.name.startswith('year=')])[-3:]

            logger.info(f"Loading {len(year_dirs)} year(s) for {period}: {[d.name for d in year_dirs]}")

            dfs = []
            for year_dir in year_dirs:
                try:
                    # hive_partitioning=False 避免 Polars 自动将目录名（如 year=xxx/month=xx）作为列添加
                    year_df = pl.read_parquet(year_dir, hive_partitioning=False)
                    year_df = self._clean_non_factor_columns(year_df)
                    dfs.append(year_df)
                    logger.debug(f"Loaded {year_dir.name}: {len(year_df)} records")
                except Exception as e:
                    logger.warning(f"Failed to load {year_dir}: {e}")
                    continue

            if dfs:
                df = pl.concat(dfs)
                if years is None:
                    self.cache[cache_key] = df
                logger.info(f"Loaded {period} CS data: {len(df)} records")
                return df
            else:
                logger.error(f"No data loaded from {path}")
                return None
        except Exception as e:
            logger.error(f"Failed to load {period}: {e}")
            return None

    def _clean_non_factor_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        清理不应该作为预测因子的列
        
        过滤规则:
        1. 索引列: __index_level_0__ (pandas导出时的索引残留)
        2. 分区列: year, month (这些是存储分区时的残留，不应该作为预测因子)
        """
        non_factor_cols = {
            '__index_level_0__',
            'year', 'month'
        }
        
        cols_to_remove = [col for col in df.columns if col in non_factor_cols]
        if cols_to_remove:
            df = df.drop(cols_to_remove)
            logger.debug(f"Removed non-factor columns: {cols_to_remove}")
        
        return df

    def load_latest_years(self, period: str = 'daily', n_years: int = 3) -> Optional[pl.DataFrame]:
        """加载最近n年的数据"""
        path = self.cs_path / period
        if not path.exists():
            return None

        year_dirs = sorted([d for d in path.iterdir() if d.is_dir() and d.name.startswith('year=')])
        if not year_dirs:
            return self._load_single_period(period)

        latest_years = year_dirs[-n_years:] if len(year_dirs) >= n_years else year_dirs[-2:] if len(year_dirs) >= 2 else year_dirs
        years = [int(d.name.split('=')[1]) for d in latest_years]

        return self._load_single_period(period, years=years)

    def _is_dask_compatible(self, path: Path) -> bool:
        """检查是否适合使用dask读取"""
        if not path.exists():
            return False
        return True

    def load_cs_by_date_range(
        self,
        start_date: str,
        end_date: str,
        periods: List[str] = None
    ) -> Dict[str, pl.DataFrame]:
        """按日期范围加载数据"""
        all_data = self.load_cs_data(periods=periods, parallel=False)
        result = {}

        for period, df in all_data.items():
            if 'date' not in df.columns:
                continue

            date_col = df['date']
            if hasattr(date_col, 'str'):
                filtered = df.filter(
                    (pl.col('date') >= start_date) & (pl.col('date') <= end_date)
                )
            else:
                filtered = df

            result[period] = filtered
            logger.info(f"Filtered {period}: {len(df)} -> {len(filtered)} records")

        return result

    def load_cs_by_dates(
        self,
        dates: List[str],
        periods: List[str] = None
    ) -> Dict[str, pl.DataFrame]:
        """按日期列表加载数据"""
        all_data = self.load_cs_data(periods=periods, parallel=False)
        result = {}

        for period, df in all_data.items():
            if 'date' not in df.columns:
                continue

            filtered = df.filter(pl.col('date').is_in(dates))
            result[period] = filtered

        return result

    def get_latest_date(self, period: str = 'daily') -> Optional[str]:
        """获取最新日期"""
        df = self._load_single_period(period)
        if df is None or 'date' not in df.columns:
            return None

        if hasattr(df['date'], 'max'):
            return str(df['date'].max())
        return None

    def get_data_info(self, period: str = 'daily') -> Dict:
        """获取数据基本信息"""
        df = self._load_single_period(period)
        if df is None:
            return {}

        return {
            'period': period,
            'records': len(df),
            'columns': df.columns,
            'date_range': {
                'start': str(df['date'].min()) if 'date' in df.columns else None,
                'end': str(df['date'].max()) if 'date' in df.columns else None
            }
        }

    def load_factor_data(
        self,
        period: str = 'daily',
        year: int = None,
        month: int = None
    ) -> Optional[pl.DataFrame]:
        """加载因子数据"""
        cache_key = f"factors_{period}_{year}_{month}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        path = self.factors_path / period

        if year is not None and month is not None:
            path = path / f'year={year}' / f'month={month:02d}'
            if not path.exists():
                logger.warning(f"Path not found: {path}")
                return None
            df = pl.read_parquet(path)
        else:
            try:
                df_pd = dd.read_parquet(path).compute()
                df = pl.from_pandas(df_pd)
            except:
                df = pl.read_parquet(path)

        self.cache[cache_key] = df
        logger.info(f"Loaded {period} factors: {len(df)} records")
        return df

    def clear_cache(self):
        """清除缓存"""
        self.cache.clear()
        logger.info("Cache cleared")

    def preload_data(self, periods: List[str] = None):
        """预加载数据到缓存"""
        periods = periods or self.periods
        logger.info(f"Preloading data for periods: {periods}")
        self.load_cs_data(periods=periods, parallel=True)

    def get_stock_codes(self, period: str = 'daily') -> List[str]:
        """获取所有股票代码"""
        df = self._load_single_period(period)
        if df is None:
            return []

        if 'stock_code' in df.columns:
            return df['stock_code'].unique().to_list()
        elif 'symbol_index' in df.columns:
            return df['symbol_index'].unique().to_list()
        return []

    def get_factor_columns(self, period: str = 'daily') -> List[str]:
        """获取因子列名"""
        df = self._load_single_period(period)
        if df is None:
            return []

        exclude_cols = ['date', 'stock_code', 'symbol_index', 'open', 'high', 'low', 'close', 'volume', 'amount']
        return [c for c in df.columns if c not in exclude_cols]

    def load_multi_freq(self, years: List[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        多周期统一加载 - 返回对齐后的daily和aggregated min60

        Args:
            years: 可选年份列表

        Returns:
            (daily_df, intraday_agg_df): 日线和聚合后的日内数据
        """
        logger.info("="*80)
        logger.info("Loading multi-frequency data")
        logger.info("="*80)

        cs_data = self.load_cs_data(periods=['daily', 'min60'], years=years)

        if 'daily' not in cs_data or 'min60' not in cs_data:
            logger.error("Need both daily and min60 data")
            return None, None

        daily_pl = cs_data['daily']
        min60_pl = cs_data['min60']

        if self.feature_builder is not None:
            logger.info("Using MultiFreqFeatureBuilder for aggregation")
            daily_enhanced = self.feature_builder.transform(daily_pl, min60_pl)
            return daily_enhanced, None

        logger.info("Using legacy aggregation")
        daily_df = daily_pl.to_pandas()
        min60_df = min60_pl.to_pandas()

        if not isinstance(daily_df.index, pd.MultiIndex):
            if 'date' in daily_df.columns and 'symbol_index' in daily_df.columns:
                daily_df = daily_df.set_index(['date', 'symbol_index']).sort_index()
        if not isinstance(min60_df.index, pd.MultiIndex):
            if 'date' in min60_df.columns and 'symbol_index' in min60_df.columns:
                if 'time' in min60_df.columns:
                    min60_df = min60_df.set_index(['date', 'symbol_index', 'time']).sort_index()
                else:
                    min60_df = min60_df.set_index(['date', 'symbol_index']).sort_index()

        intraday_agg_df = self.aggregate_60_to_daily(min60_df)

        logger.info(f"Daily data: {daily_df.shape}")
        logger.info(f"Intraday aggregated: {intraday_agg_df.shape}")

        common_idx = daily_df.index.intersection(intraday_agg_df.index)
        daily_df = daily_df.loc[common_idx]
        intraday_agg_df = intraday_agg_df.loc[common_idx]

        logger.info(f"After alignment: {daily_df.shape}")

        return daily_df, intraday_agg_df

    def aggregate_60_to_daily(self, min60_df: pd.DataFrame) -> pd.DataFrame:
        """
        将60min数据聚合到daily频率
        
        Args:
            min60_df: 60min数据，MultiIndex可能是 (date, stock) 或 (date, stock, time)
            
        Returns:
            aggregated_df: 聚合到daily后的特征
        """
        df = min60_df.copy()

        # 确保索引正确
        if isinstance(df.index, pd.MultiIndex):
            if len(df.index.levels) == 3:  # (date, stock, time)
                # 需要聚合到日期和股票
                # 临时重置索引
                df_reset = df.reset_index()
                idx_cols = list(df.index.names)
                
                if 'date' in idx_cols and 'symbol_index' in idx_cols:
                    date_col = idx_cols[idx_cols.index('date')]
                    stock_col = idx_cols[idx_cols.index('symbol_index')]
                    
                    grouped = df_reset.groupby([date_col, stock_col])
                else:
                    # 假设前两个是日期和股票
                    grouped = df_reset.groupby(idx_cols[:2])
            else:  # 已经是 (date, stock)
                grouped = df.groupby(level=[0, 1])
        else:
            if 'date' in df.columns and 'symbol_index' in df.columns:
                grouped = df.groupby(['date', 'symbol_index'])
            else:
                raise ValueError("Cannot find date and symbol index")

        # 排除不需要聚合的列
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'future_return']
        factor_cols = [col for col in df.columns if col not in exclude_cols]

        # 构建聚合特征
        out = {}

        for col in factor_cols:
            group = grouped[col]
            
            # 基础统计量
            out[f"{col}_mean"] = group.mean()
            out[f"{col}_std"] = group.std()
            out[f"{col}_max"] = group.max()
            out[f"{col}_min"] = group.min()
            out[f"{col}_last"] = group.last()
            out[f"{col}_first"] = group.first()
            
            # 结构特征
            out[f"{col}_trend"] = group.apply(lambda s: s.iloc[-1] - s.iloc[0] if len(s) > 1 else 0)
            out[f"{col}_reversal"] = group.apply(lambda s: s.iloc[-1] - s.mean() if len(s) > 1 else 0)
            
            # 区间收益率（基于close）
            if 'close' in df.columns:
                close_group = grouped['close']
                out[f"{col}_intraday_return"] = close_group.apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) if len(s) > 1 else 0)

        result_df = pd.DataFrame(out)
        logger.info(f"Generated {len(result_df.columns)} aggregated features from intraday data")
        
        return result_df

    def sample_data(
        self,
        period: str = 'daily',
        n_dates: int = 10,
        random: bool = False
    ) -> Optional[pl.DataFrame]:
        """采样数据用于快速测试"""
        df = self._load_single_period(period)
        if df is None or 'date' not in df.columns:
            return None

        dates = df['date'].unique().sort()
        if random:
            dates = dates.sample(n=min(n_dates, len(dates)))
        else:
            dates = dates.tail(n_dates)

        return df.filter(pl.col('date').is_in(dates))
