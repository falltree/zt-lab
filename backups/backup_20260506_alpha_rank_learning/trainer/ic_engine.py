import pandas as pd
import numpy as np
import polars as pl
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('ic_engine')

class ICEngine:
    """IC分析引擎 - 工业级高效实现"""

    def __init__(self, config):
        self.config = config
        self.ic_threshold = config['trainer']['ic_threshold']
        self.t_stat_threshold = config['trainer']['t_stat_threshold']
        self.holding_period = config['trainer']['holding_period']
        self.max_workers = config.get('engines', {}).get('num_processes', 6)
        self.sample_size = 20000

    def calculate_ic(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str] = None,
        holding_period: int = None,
        parallel: bool = True
    ) -> Dict[str, Dict]:
        """计算所有因子的IC和rank IC"""
        if holding_period is None:
            holding_period = self.holding_period

        df = factor_df.clone()

        if 'future_return' not in df.columns:
            df = self._add_future_return_fast(df, holding_period)

        if factor_list is None:
            factor_list = self._get_factor_columns(df)

        if not factor_list:
            logger.warning("No factor columns found")
            return {}

        logger.info(f"Calculating IC for {len(factor_list)} factors, holding_period={holding_period}")

        ic_results = {}
        for factor in factor_list:
            ic_results[factor] = self._calculate_single_ic_fast(df, factor)

        ic_results = self._add_stability_metrics(ic_results)
        logger.info(f"IC calculation completed for {len(ic_results)} factors")
        return ic_results

    def _calculate_ic_parallel(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> Dict[str, Dict]:
        """并行计算IC"""
        results = {}
        n_factors = len(factor_list)

        chunk_size = max(1, n_factors // self.max_workers)
        chunks = [
            factor_list[i:i + chunk_size]
            for i in range(0, n_factors, chunk_size)
        ]

        logger.info(f"Processing {n_factors} factors in {len(chunks)} chunks with {self.max_workers} workers")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_chunk = {
                executor.submit(self._calculate_ic_chunk, df, chunk): chunk
                for chunk in chunks
            }

            for future in as_completed(future_to_chunk):
                try:
                    chunk_results = future.result()
                    results.update(chunk_results)
                except Exception as e:
                    logger.error(f"Chunk calculation failed: {e}")

        return results

    def _calculate_ic_chunk(
        self,
        df: pl.DataFrame,
        factor_chunk: List[str]
    ) -> Dict[str, Dict]:
        """计算一批因子的IC"""
        results = {}
        for factor in factor_chunk:
            results[factor] = self._calculate_single_ic_fast(df, factor)
        return results

    def _calculate_ic_sequential(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> Dict[str, Dict]:
        """顺序计算IC"""
        return {
            factor: self._calculate_single_ic_fast(df, factor)
            for factor in factor_list
        }

    def _calculate_single_ic_fast(
        self,
        df: pl.DataFrame,
        factor: str
    ) -> Dict:
        """计算单个因子的IC - 极速版"""
        valid_data = df.lazy().drop_nulls(subset=[factor, 'future_return']).collect()

        n = len(valid_data)
        if n < 100:
            return self._empty_ic_result(factor)

        if n > self.sample_size:
            valid_data = valid_data.sample(n=self.sample_size)
            n = self.sample_size

        factor_vals = valid_data[factor].to_numpy()
        future_returns = valid_data['future_return'].to_numpy()

        valid_mask = np.isfinite(factor_vals) & np.isfinite(future_returns)
        factor_vals = factor_vals[valid_mask]
        future_returns = future_returns[valid_mask]

        n = len(factor_vals)
        if n < 50:
            return self._empty_ic_result(factor)

        corr = self._fast_spearman(factor_vals, future_returns)

        return {
            'factor': factor,
            'spearman_ic': corr,
            'spearman_pval': 0.0,
            'pearson_ic': np.corrcoef(factor_vals, future_returns)[0, 1] if n > 1 else np.nan,
            'pearson_pval': 0.0,
            't_stat': corr * np.sqrt(n - 2) / np.sqrt(1 - corr**2 + 1e-10) if not np.isnan(corr) and abs(corr) < 1 else np.nan,
            'n': n,
            'is_significant': abs(corr) >= self.ic_threshold
        }

    def _fast_spearman(self, x: np.ndarray, y: np.ndarray) -> float:
        """极速Spearman相关系数"""
        n = len(x)
        if n < 2:
            return np.nan

        order_x = np.argsort(np.argsort(x))
        order_y = np.argsort(np.argsort(y))

        return np.corrcoef(order_x, order_y)[0, 1]

    def _empty_ic_result(self, factor: str) -> Dict:
        """返回空的IC结果"""
        return {
            'factor': factor,
            'spearman_ic': np.nan,
            'spearman_pval': 1.0,
            'pearson_ic': np.nan,
            'pearson_pval': 1.0,
            't_stat': np.nan,
            'n': 0,
            'is_significant': False
        }

    def _add_future_return_fast(self, df: pl.DataFrame, holding_period: int) -> pl.DataFrame:
        """添加未来收益列 - 极快版本"""
        id_col = 'symbol_index' if 'symbol_index' in df.columns else 'stock_code'

        df = df.sort([id_col, 'date'])

        df = df.with_columns([
            (pl.col('close').shift(-holding_period) / pl.col('close') - 1.0)
                .over(id_col)
                .alias('future_return')
        ])

        return df

    def _get_factor_columns(self, df: pl.DataFrame) -> List[str]:
        """只使用原始的46个因子（不使用_rank和_std，避免过度相关）"""
        ORIGINAL_46_FACTORS = [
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
            'rsi1', 'rsi2', 'rsi3'
        ]
        
        # 只返回在数据中实际存在的原始因子
        return [c for c in ORIGINAL_46_FACTORS if c in df.columns]

    def _add_stability_metrics(self, ic_results: Dict[str, Dict]) -> Dict[str, Dict]:
        """添加稳定性指标"""
        for result in ic_results.values():
            result['ic_abs'] = abs(result['spearman_ic'])
        return ic_results

    def calculate_ic_by_date(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str] = None,
        holding_period: int = None
    ) -> Dict[str, Dict[str, float]]:
        """按日期计算IC - 优化版"""
        if holding_period is None:
            holding_period = self.holding_period

        df = factor_df.clone()
        if 'future_return' not in df.columns:
            df = self._add_future_return_fast(df, holding_period)

        if factor_list is None:
            factor_list = self._get_factor_columns(df)

        dates = sorted(df['date'].unique().to_list())
        ic_by_date = {}

        for date in dates:
            daily_data = df.filter(pl.col('date') == date)
            if len(daily_data) < 50:
                continue

            daily_ic = {}
            for factor in factor_list:
                valid = daily_data.drop_nulls(subset=[factor, 'future_return'])
                if len(valid) < 30:
                    continue

                factor_vals = valid[factor].to_numpy()
                future_returns = valid['future_return'].to_numpy()

                corr = np.corrcoef(factor_vals, future_returns)[0, 1]
                daily_ic[factor] = corr

            ic_by_date[str(date)] = daily_ic

        return ic_by_date

    def calculate_rank_ic(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str] = None,
        holding_period: int = None
    ) -> Dict[str, Dict]:
        """计算rank IC（截面排名IC）"""
        if holding_period is None:
            holding_period = self.holding_period

        df = factor_df.clone()
        if 'future_return' not in df.columns:
            df = self._add_future_return_fast(df, holding_period)

        if factor_list is None:
            factor_list = self._get_factor_columns(df)

        dates = sorted(df['date'].unique().to_list())
        rank_ic_by_factor = {f: [] for f in factor_list}

        for date in dates:
            daily_data = df.filter(pl.col('date') == date).drop_nulls(subset=['future_return'])
            if len(daily_data) < 50:
                continue

            returns = daily_data['future_return'].to_numpy()
            for factor in factor_list:
                valid = daily_data.drop_nulls(subset=[factor])
                if len(valid) < 30:
                    continue

                factor_vals = valid[factor].to_numpy()
                corr = self._fast_spearman(factor_vals, returns[:len(valid)])
                rank_ic_by_factor[factor].append(corr)

        return {
            factor: {
                'rank_ic_mean': np.nanmean(ics) if ics else np.nan,
                'rank_ic_std': np.nanstd(ics) if ics else np.nan,
                'rank_ic_ir': np.nanmean(ics) / np.nanstd(ics) if ics and np.nanstd(ics) > 0 else np.nan,
                'rank_ic_series': ics
            }
            for factor, ics in rank_ic_by_factor.items()
        }

    def calculate_ic_weighted_combination(
        self,
        ic_results: Dict[str, Dict],
        method: str = 'ir_weighted'
    ) -> Dict[str, float]:
        """计算IC加权组合权重"""
        valid_results = {
            k: v for k, v in ic_results.items()
            if not np.isnan(v.get('spearman_ic', np.nan)) and v.get('n', 0) > 100
        }

        if not valid_results:
            return {}

        if method == 'ir_weighted':
            weights = self._ir_weighted(valid_results)
        elif method == 'ic_weighted':
            weights = self._ic_weighted(valid_results)
        elif method == 'equal_weighted':
            weights = self._equal_weighted(valid_results)
        else:
            weights = self._ir_weighted(valid_results)

        total = sum(abs(w) for w in weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        return weights

    def _ir_weighted(self, ic_results: Dict[str, Dict]) -> Dict[str, float]:
        """基于IC信息比率加权"""
        weights = {}
        for factor, result in ic_results.items():
            ic = result.get('spearman_ic', 0)
            pval = result.get('spearman_pval', 1)
            if pval < 0.05:
                weights[factor] = ic * (1 - pval)
            else:
                weights[factor] = ic * 0.1
        return weights

    def _ic_weighted(self, ic_results: Dict[str, Dict]) -> Dict[str, float]:
        """基于IC绝对值加权"""
        return {k: abs(v.get('spearman_ic', 0)) for k, v in ic_results.items()}

    def _equal_weighted(self, ic_results: Dict[str, Dict]) -> Dict[str, float]:
        """等权"""
        n = len(ic_results)
        return {k: 1.0 / n for k in ic_results.keys()}

    def select_significant_factors(
        self,
        ic_results: Dict[str, Dict],
        min_ic: float = None,
        min_tstat: float = None
    ) -> List[str]:
        """选择显著因子"""
        if min_ic is None:
            min_ic = self.ic_threshold
        if min_tstat is None:
            min_tstat = self.t_stat_threshold

        significant = [
            factor for factor, result in ic_results.items()
            if abs(result.get('spearman_ic', 0)) >= min_ic
            and abs(result.get('t_stat', 0)) >= min_tstat
        ]

        logger.info(f"Selected {len(significant)} significant factors out of {len(ic_results)}")
        return significant

    def get_ic_summary(self, ic_results: Dict[str, Dict]) -> pd.DataFrame:
        """获取IC汇总报告"""
        summary = []
        for factor, result in ic_results.items():
            summary.append({
                'factor': factor,
                'spearman_ic': result.get('spearman_ic', np.nan),
                'spearman_pval': result.get('spearman_pval', np.nan),
                'pearson_ic': result.get('pearson_ic', np.nan),
                'pearson_pval': result.get('pearson_pval', np.nan),
                't_stat': result.get('t_stat', np.nan),
                'n': result.get('n', 0),
                'is_significant': result.get('is_significant', False),
                'ic_abs': result.get('ic_abs', np.nan)
            })

        df = pd.DataFrame(summary)
        return df.sort_values('spearman_ic', ascending=False)

    def calculate_ic_ir(self, ic_by_date: Dict[str, Dict[str, float]]) -> Dict[str, Dict]:
        """计算IC信息比率"""
        if not ic_by_date:
            return {}

        all_factors = set()
        for daily_ic in ic_by_date.values():
            all_factors.update(daily_ic.keys())

        ir_results = {}
        for factor in all_factors:
            ics = [
                ic_by_date[date].get(factor, np.nan)
                for date in ic_by_date
                if not np.isnan(ic_by_date[date].get(factor, np.nan))
            ]

            if len(ics) < 10:
                continue

            mean_ic = np.mean(ics)
            std_ic = np.std(ics)

            ir_results[factor] = {
                'mean_ic': mean_ic,
                'std_ic': std_ic,
                'ic_ir': mean_ic / std_ic if std_ic > 0 else 0,
                'count': len(ics)
            }

        return ir_results

    def calculate_multi_period_ic(
        self,
        data_by_period: Dict[str, pl.DataFrame],
        factor_list: List[str] = None
    ) -> Dict[str, Dict[str, Dict]]:
        """计算多周期IC"""
        results = {}
        for period, df in data_by_period.items():
            logger.info(f"Calculating IC for period: {period}")
            results[period] = self.calculate_ic(df, factor_list=factor_list, parallel=False)
        return results
