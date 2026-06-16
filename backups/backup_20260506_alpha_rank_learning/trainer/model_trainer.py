import pandas as pd
import numpy as np
import pickle
import polars as pl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from typing import Dict, List, Optional, Tuple, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('model_trainer')

class ModelTrainer:
    """Alpha模型训练器 - 多模型并行训练"""

    AVAILABLE_MODELS = {
        'linear': LinearRegression,
        'ridge': Ridge,
        'lasso': Lasso,
        'elasticnet': ElasticNet,
        'rf': RandomForestRegressor,
        'gbm': GradientBoostingRegressor
    }

    def __init__(self, config):
        self.config = config
        self.models_dir = Path('storage/models')
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = config.get('engines', {}).get('num_processes', 4)
        self.cv_folds = config['trainer'].get('cv_folds', 5)

    def prepare_data(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str],
        holding_period: int = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """准备训练数据"""
        if holding_period is None:
            holding_period = self.config['trainer']['holding_period']

        df = factor_df.clone()

        if 'future_return' not in df.columns:
            df = self._add_future_return(df, holding_period)

        features = df.select(factor_list).to_numpy()
        target = df['future_return'].to_numpy()
        dates = df['date'].to_numpy()

        valid_mask = ~np.isnan(features).any(axis=1) & ~np.isnan(target)
        X = features[valid_mask]
        y = target[valid_mask]
        valid_dates = dates[valid_mask]

        logger.info(f"Prepared training data: {len(X)} samples, {len(factor_list)} features")
        return X, y, valid_dates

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

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        factor_list: List[str],
        method: str = 'linear',
        incremental: bool = False,
        existing_model: Any = None
    ) -> Dict[str, Any]:
        """训练模型"""
        if method not in self.AVAILABLE_MODELS:
            logger.error(f"Unknown method: {method}")
            return None

        model_class = self.AVAILABLE_MODELS[method]

        if incremental and existing_model is not None:
            model = self._incremental_fit(existing_model, X, y, method)
        else:
            model = model_class(fit_intercept=True)

        tscv = TimeSeriesSplit(n_splits=self.cv_folds)

        try:
            cv_scores = []
            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]

                if method == 'rf':
                    temp_model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
                elif method == 'gbm':
                    temp_model = GradientBoostingRegressor(n_estimators=50, max_depth=5, random_state=42)
                else:
                    temp_model = model_class(fit_intercept=True)

                temp_model.fit(X_train, y_train)
                score = temp_model.score(X_val, y_val)
                cv_scores.append(score)

            model.fit(X, y)

            weights = self._extract_weights(model, factor_list, method)

            logger.info(f"Model trained with {method} method, CV R2: {np.mean(cv_scores):.4f}")

            return {
                'model': model,
                'method': method,
                'cv_scores': cv_scores,
                'mean_cv_score': np.mean(cv_scores),
                'weights': weights,
                'factor_list': factor_list,
                'n_samples': len(X)
            }
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return None

    def _incremental_fit(
        self,
        existing_model: Any,
        X: np.ndarray,
        y: np.ndarray,
        method: str
    ) -> Any:
        """增量训练"""
        if method in ['ridge', 'lasso', 'elasticnet']:
            partial_X = X[-min(5000, len(X)):]
            partial_y = y[-min(5000, len(y)):]
            existing_model.fit(partial_X, partial_y)
        return existing_model

    def _extract_weights(
        self,
        model: Any,
        factor_list: List[str],
        method: str
    ) -> Dict[str, float]:
        """提取模型权重"""
        if hasattr(model, 'coef_'):
            coefs = model.coef_
            return dict(zip(factor_list, coefs))
        elif hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            return dict(zip(factor_list, importances))
        return {}

    def train_multi_models(
        self,
        X: np.ndarray,
        y: np.ndarray,
        factor_list: List[str],
        methods: List[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """多模型并行训练"""
        if methods is None:
            methods = ['linear', 'ridge']

        results = {}

        if len(methods) > 1 and self.max_workers > 1:
            results = self._train_parallel(X, y, factor_list, methods)
        else:
            for method in methods:
                result = self.train(X, y, factor_list, method=method)
                if result:
                    results[method] = result

        return results

    def _train_parallel(
        self,
        X: np.ndarray,
        y: np.ndarray,
        factor_list: List[str],
        methods: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """并行训练多模型"""
        results = {}

        with ThreadPoolExecutor(max_workers=min(len(methods), self.max_workers)) as executor:
            future_to_method = {
                executor.submit(self.train, X, y, factor_list, method): method
                for method in methods
            }

            for future in as_completed(future_to_method):
                method = future_to_method[future]
                try:
                    result = future.result()
                    if result:
                        results[method] = result
                        logger.info(f"Model {method} trained successfully")
                except Exception as e:
                    logger.error(f"Model {method} training failed: {e}")

        return results

    def train_multi_period(
        self,
        data_by_period: Dict[str, pl.DataFrame],
        factor_list: List[str],
        methods: List[str] = None
    ) -> Dict[str, Dict[str, Dict]]:
        """多周期模型训练"""
        results = {}

        for period, df in data_by_period.items():
            logger.info(f"Training models for period: {period}")
            try:
                X, y, _ = self.prepare_data(df, factor_list)
                if len(X) > 100:
                    period_results = self.train_multi_models(X, y, factor_list, methods)
                    results[period] = period_results
            except Exception as e:
                logger.error(f"Failed to train for period {period}: {e}")

        return results

    def predict(self, model: Any, X: np.ndarray) -> np.ndarray:
        """预测"""
        return model.predict(X)

    def predict_alpha(
        self,
        factor_df: pl.DataFrame,
        factor_list: List[str],
        model: Any,
        holding_period: int = None
    ) -> pl.DataFrame:
        """计算alpha预测值"""
        if holding_period is None:
            holding_period = self.config['trainer']['holding_period']

        df = factor_df.clone()

        X, _, valid_mask = self._prepare_prediction_data(df, factor_list)

        alpha_scores = np.full(len(df), np.nan)
        if len(X) > 0:
            alpha_scores[valid_mask] = model.predict(X)

        df = df.with_columns([
            pl.Series('alpha_score', alpha_scores)
        ])

        return df

    def _prepare_prediction_data(
        self,
        df: pl.DataFrame,
        factor_list: List[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """准备预测数据"""
        features = df.select(factor_list).to_numpy()
        valid_mask = ~np.isnan(features).any(axis=1)
        X = features[valid_mask]
        return X, features, valid_mask

    def evaluate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, float]:
        """评估模型"""
        predictions = model.predict(X)
        r2 = r2_score(y, predictions)
        mse = mean_squared_error(y, predictions)

        from scipy.stats import spearmanr
        ic, _ = spearmanr(predictions, y)

        return {
            'r2': r2,
            'mse': mse,
            'ic': ic,
            'sample_size': len(y)
        }

    def get_feature_importance(
        self,
        model: Any,
        factor_list: List[str],
        method: str
    ) -> pd.DataFrame:
        """获取特征重要性"""
        if hasattr(model, 'coef_'):
            importance = pd.DataFrame({
                'factor': factor_list,
                'weight': model.coef_
            })
        elif hasattr(model, 'feature_importances_'):
            importance = pd.DataFrame({
                'factor': factor_list,
                'weight': model.feature_importances_
            })
        else:
            return pd.DataFrame()

        return importance.sort_values('weight', ascending=False)

    def save_model(
        self,
        model_result: Dict[str, Any],
        period: str = 'daily',
        tag: str = None
    ) -> str:
        """保存模型到文件"""
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        if tag:
            filename = f"model_{period}_{tag}_{timestamp}.pkl"
        else:
            filename = f"model_{period}_{timestamp}.pkl"

        path = self.models_dir / period
        path.mkdir(parents=True, exist_ok=True)
        filepath = path / filename

        with open(filepath, 'wb') as f:
            pickle.dump(model_result, f)

        logger.info(f"Model saved to {filepath}")
        return str(filepath)

    def load_model(self, filepath: str) -> Optional[Dict[str, Any]]:
        """从文件加载模型"""
        try:
            with open(filepath, 'rb') as f:
                model_result = pickle.load(f)
            logger.info(f"Model loaded from {filepath}")
            return model_result
        except Exception as e:
            logger.error(f"Failed to load model from {filepath}: {e}")
            return None

    def get_latest_model(self, period: str = 'daily') -> Optional[str]:
        """获取最新模型路径"""
        path = self.models_dir / period
        if not path.exists():
            return None

        models = list(path.glob('model_*.pkl'))
        if not models:
            return None

        latest = max(models, key=lambda p: p.stat().st_mtime)
        return str(latest)

    def load_latest_model(self, period: str = 'daily') -> Optional[Dict[str, Any]]:
        """加载最新模型"""
        latest_path = self.get_latest_model(period)
        if latest_path:
            return self.load_model(latest_path)
        return None
