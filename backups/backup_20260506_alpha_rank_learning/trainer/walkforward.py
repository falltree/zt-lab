import pandas as pd
import numpy as np
import polars as pl
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr
from typing import Dict, List, Optional, Tuple, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('walkforward')

class WalkForward:
    """工业级WalkForward回测框架"""

    def __init__(self, config):
        self.config = config
        self.n_steps = config['trainer'].get('walkforward_steps', 12)
        self.holding_period = config['trainer'].get('holding_period', 20)
        self.max_workers = config.get('engines', {}).get('num_processes', 4)

    def run_walkforward(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str],
        holding_period: int = None,
        n_steps: int = None
    ) -> pd.DataFrame:
        """运行WalkForward回测"""
        if holding_period is None:
            holding_period = self.holding_period
        if n_steps is None:
            n_steps = self.n_steps

        df = factor_df.clone()

        if 'future_return' not in df.columns:
            df = self._add_future_return(df, holding_period)

        dates = sorted(df['date'].unique().to_list())
        n_dates = len(dates)

        if n_dates < n_steps * 2:
            logger.warning(f"Not enough dates ({n_dates}) for {n_steps} steps")
            n_steps = max(1, n_dates // 3)

        step_size = n_dates // n_steps

        results = []

        for i in range(n_steps):
            train_end = i * step_size + step_size
            test_end = train_end + step_size

            if test_end > n_dates:
                test_end = n_dates

            train_dates = dates[:train_end]
            test_dates = dates[train_end:test_end]

            if len(test_dates) == 0:
                continue

            train_mask = df['date'].is_in(train_dates)
            test_mask = df['date'].is_in(test_dates)

            X_train = df.filter(train_mask).select(factor_list).drop_nulls().to_numpy()
            y_train = df.filter(train_mask).drop_nulls(subset=['future_return'])['future_return'].to_numpy()

            X_test = df.filter(test_mask).select(factor_list).drop_nulls().to_numpy()
            y_test = df.filter(test_mask).drop_nulls(subset=['future_return'])['future_return'].to_numpy()

            if len(X_train) < 100 or len(X_test) < 50:
                continue

            min_len = min(len(X_train), len(y_train))
            X_train = X_train[:min_len]
            y_train = y_train[:min_len]

            min_len = min(len(X_test), len(y_test))
            X_test = X_test[:min_len]
            y_test = y_test[:min_len]

            try:
                model = LinearRegression(fit_intercept=True)
                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                ic, _ = spearmanr(predictions, y_test)

                long_returns = y_test[predictions > np.percentile(predictions, 80)]
                short_returns = y_test[predictions < np.percentile(predictions, 20)]
                long_short = np.mean(long_returns) - np.mean(short_returns) if len(long_returns) > 0 and len(short_returns) > 0 else 0

                results.append({
                    'step': i + 1,
                    'train_start': str(dates[0]),
                    'train_end': str(train_dates[-1]) if train_dates else None,
                    'test_start': str(test_dates[0]),
                    'test_end': str(test_dates[-1]),
                    'train_size': len(X_train),
                    'test_size': len(X_test),
                    'ic': ic,
                    'long_short_return': long_short,
                    'mean_prediction': np.mean(predictions),
                    'std_prediction': np.std(predictions),
                    'weights': model.coef_.tolist() if hasattr(model, 'coef_') else []
                })

                logger.info(f"Step {i+1}: IC={ic:.4f}, Long-Short={long_short:.4f}")

            except Exception as e:
                logger.error(f"Step {i+1} failed: {e}")

        return pd.DataFrame(results)

    def run_multi_period_walkforward(
        self,
        data_by_period: Dict[str, pl.DataFrame],
        factor_list: List[str]
    ) -> Dict[str, pd.DataFrame]:
        """多周期WalkForward回测"""
        results = {}

        for period, df in data_by_period.items():
            logger.info(f"Running WalkForward for period: {period}")
            try:
                results[period] = self.run_walkforward(df, factor_list)
            except Exception as e:
                logger.error(f"WalkForward failed for {period}: {e}")

        return results

    def get_summary(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """获取回测汇总"""
        if results_df is None or len(results_df) == 0:
            return None

        ic_values = results_df['ic'].dropna()
        long_short_returns = results_df['long_short_return'].dropna()

        summary = {
            'n_steps': len(results_df),
            'mean_ic': ic_values.mean() if len(ic_values) > 0 else 0,
            'std_ic': ic_values.std() if len(ic_values) > 0 else 0,
            'ic_ir': ic_values.mean() / ic_values.std() if len(ic_values) > 0 and ic_values.std() > 0 else 0,
            'positive_ic_ratio': (ic_values > 0).mean() if len(ic_values) > 0 else 0,
            'best_ic': ic_values.max() if len(ic_values) > 0 else 0,
            'worst_ic': ic_values.min() if len(ic_values) > 0 else 0,
            'mean_long_short': long_short_returns.mean() if len(long_short_returns) > 0 else 0,
            'positive_ls_ratio': (long_short_returns > 0).mean() if len(long_short_returns) > 0 else 0
        }

        return summary

    def _add_future_return(self, df: pl.DataFrame, holding_period: int) -> pl.DataFrame:
        """添加未来收益列 - 极快版本"""
        id_col = 'symbol_index' if 'symbol_index' in df.columns else 'stock_code'

        df = df.sort([id_col, 'date'])

        df = df.with_columns([
            (pl.col('close').shift(-holding_period) / pl.col('close') - 1.0)
                .over(id_col)
                .alias('future_return')
        ])

        return df

    def calculate_cumulative_returns(
        self,
        factor_df: pl.DataFrame,
        alpha_scores: np.ndarray,
        holding_period: int = None
    ) -> pd.DataFrame:
        """计算累计收益"""
        if holding_period is None:
            holding_period = self.holding_period

        df = factor_df.clone().with_columns([
            pl.Series('alpha_score', alpha_scores)
        ])

        df = df.sort(['date'])

        portfolio_returns = []
        dates = sorted(df['date'].unique().to_list())

        for i, date in enumerate(dates[:-holding_period]):
            next_date_idx = i + holding_period
            if next_date_idx >= len(dates):
                break

            daily_data = df.filter(pl.col('date') == date)
            next_daily_data = df.filter(pl.col('date') == dates[next_date_idx])

            if len(daily_data) == 0 or len(next_daily_data) == 0:
                continue

            top_stocks = daily_data.top_k(50, by='alpha_score')['stock_code' if 'stock_code' in df.columns else 'symbol_index'].to_list()

            next_returns = next_daily_data.filter(
                pl.col('stock_code' if 'stock_code' in df.columns else 'symbol_index').is_in(top_stocks)
            )['future_return' if 'future_return' in df.columns else pl.col('close').pct_change().alias('return')]

            if 'future_return' in next_daily_data.columns:
                portfolio_returns.append({
                    'date': str(date),
                    'portfolio_return': next_daily_data.filter(
                        pl.col('stock_code' if 'stock_code' in df.columns else 'symbol_index').is_in(top_stocks)
                    )['future_return'].mean()
                })

        return pd.DataFrame(portfolio_returns)

    def calculate_portfolio_metrics(
        self,
        returns_df: pd.DataFrame
    ) -> Dict[str, float]:
        """计算组合指标"""
        if returns_df is None or len(returns_df) == 0:
            return {}

        returns = returns_df['portfolio_return'].dropna()

        cumulative = (1 + returns).cumprod()
        max_drawdown = (cumulative / cumulative.cummax() - 1).min()

        return {
            'total_return': cumulative.iloc[-1] - 1 if len(cumulative) > 0 else 0,
            'annual_return': returns.mean() * (252 / self.holding_period) if len(returns) > 0 else 0,
            'annual_volatility': returns.std() * np.sqrt(252 / self.holding_period) if len(returns) > 0 else 0,
            'sharpe_ratio': (returns.mean() / returns.std() * np.sqrt(252 / self.holding_period)) if len(returns) > 0 and returns.std() > 0 else 0,
            'max_drawdown': max_drawdown if len(cumulative) > 0 else 0,
            'calmar_ratio': (returns.mean() * (252 / self.holding_period) / abs(max_drawdown)) if len(returns) > 0 and max_drawdown != 0 else 0,
            'win_rate': (returns > 0).mean() if len(returns) > 0 else 0
        }

    def run_incremental_walkforward(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str],
        existing_model: Any,
        train_end_date: str
    ) -> Dict[str, Any]:
        """增量WalkForward - 使用现有模型在新增数据上测试"""
        df = factor_df.clone()

        if 'future_return' not in df.columns:
            df = self._add_future_return(df, self.holding_period)

        test_data = df.filter(pl.col('date') > train_end_date)

        if len(test_data) < 50:
            return None

        X_test = test_data.select(factor_list).drop_nulls().to_numpy()
        y_test = test_data.drop_nulls(subset=['future_return'])['future_return'].to_numpy()

        if len(X_test) == 0 or len(y_test) == 0:
            return None

        min_len = min(len(X_test), len(y_test))
        X_test = X_test[:min_len]
        y_test = y_test[:min_len]

        try:
            predictions = existing_model.predict(X_test)
            ic, pval = spearmanr(predictions, y_test)

            return {
                'ic': ic,
                'pval': pval,
                'n_samples': len(X_test),
                'test_date_start': str(test_data['date'].min()),
                'test_date_end': str(test_data['date'].max())
            }
        except Exception as e:
            logger.error(f"Incremental WalkForward failed: {e}")
            return None

    def get_rolling_ic(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str],
        window: int = 60
    ) -> pd.DataFrame:
        """计算滚动IC"""
        df = factor_df.clone()

        if 'future_return' not in df.columns:
            df = self._add_future_return(df, self.holding_period)

        dates = sorted(df['date'].unique().to_list())
        rolling_ic = []

        for i in range(window, len(dates)):
            window_dates = dates[i-window:i]
            window_data = df.filter(pl.col('date').is_in(window_dates))

            valid = window_data.drop_nulls(subset=factor_list + ['future_return'])
            if len(valid) < 50:
                continue

            X = valid.select(factor_list).to_numpy()
            y = valid['future_return'].to_numpy()

            try:
                ic, _ = spearmanr(X.mean(axis=1), y)
                rolling_ic.append({
                    'date': str(dates[i]),
                    'rolling_ic': ic
                })
            except:
                continue

        return pd.DataFrame(rolling_ic)

    def evaluate_alpha(self, alpha, data):
        """
        评估Alpha稳定性 - 在WalkForward中审计（支持Polars）

        Args:
            alpha: Alpha序列 (Polars Series)
            data: 数据 (Polars DataFrame)

        Returns:
            dict: 包含IC、IR、正率、regime信息
        """
        import polars as pl
        
        if isinstance(alpha, pl.Series):
            ret = data['future_return']
            
            alpha_df = pl.DataFrame({
                'date': data['date'],
                'alpha': alpha,
                'ret': ret
            }).drop_nulls()
            
            if len(alpha_df) == 0:
                return {
                    'ic': 0,
                    'ir': 0,
                    'pos': 0,
                    'regime': [0, 0, 0],
                    'pass': False
                }
            
            ic_df = alpha_df.group_by('date').agg(
                pl.corr('alpha', 'ret').alias('ic')
            ).sort('date')
            
            if len(ic_df) < 20:
                return {
                    'ic': 0,
                    'ir': 0,
                    'pos': 0,
                    'regime': [0, 0, 0],
                    'pass': False
                }
            
            ic_series = ic_df['ic']
            ic = ic_series.mean()
            ir = ic / (ic_series.std() + 1e-8)
            pos = (ic_series > 0).mean()
            
            n = len(ic_series)
            split_1 = ic_series[:n//3].mean()
            split_2 = ic_series[n//3:2*n//3].mean()
            split_3 = ic_series[2*n//3:].mean()
            
            pass_test = ic > 0.002 and min(split_1, split_2, split_3) > -0.05
        else:
            ic_series = alpha.groupby(level=0).corr(data)

            if len(ic_series) < 20:
                return {
                    'ic': 0,
                    'ir': 0,
                    'pos': 0,
                    'regime': [0, 0, 0],
                    'pass': False
                }

            ic = ic_series.mean()
            ir = ic / (ic_series.std() + 1e-8)
            pos = (ic_series > 0).mean()

            n = len(ic_series)
            split_1 = ic_series[:n//3].mean()
            split_2 = ic_series[n//3:2*n//3].mean()
            split_3 = ic_series[2*n//3:].mean()

            pass_test = ic > 0.002 and min(split_1, split_2, split_3) > -0.05

        return {
            'ic': ic,
            'ir': ir,
            'pos': pos,
            'regime': [split_1, split_2, split_3],
            'pass': pass_test
        }

    def run_alpha_selection(self, candidates, ret, max_selected=10, min_ic=0.01, min_ir=0.3):
        """
        在WalkForward中选择Alpha - 完整审计流程

        Args:
            candidates: Alpha候选列表
            ret: 收益序列
            max_selected: 最大选择数量
            min_ic: 最小IC阈值
            min_ir: 最小IR阈值

        Returns:
            list: 选中的Alpha列表
        """
        results = []

        for alpha in candidates:
            audit = self.evaluate_alpha(alpha, ret)
            if audit['pass'] and audit['ic'] > min_ic and audit['ir'] > min_ir:
                results.append({
                    'alpha': alpha,
                    'audit': audit
                })

        # 排序并选择
        if not results:
            return []

        results.sort(key=lambda x: x['audit']['ir'], reverse=True)
        selected = results[:max_selected]
        selected_alphas = [x['alpha'] for x in selected]

        logger.info(f"Selected {len(selected_alphas)} alphas out of {len(candidates)} candidates")

        return selected_alphas
