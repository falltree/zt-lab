"""
Predictor - 预测器
使用模型进行预测
"""
from typing import Optional, Dict, List
import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("predictor", "trainhub")


class Predictor:
    """
    预测器
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.model = None
    
    def load_model(self, model_path: Optional[str] = None) -> bool:
        """
        加载模型
        
        Args:
            model_path: 模型路径
            
        Returns:
            是否成功
        """
        if model_path:
            self.model_path = model_path
        
        if not self.model_path:
            logger.error("No model path specified")
            return False
        
        try:
            import joblib
            self.model = joblib.load(self.model_path)
            logger.info(f"Loaded model from {self.model_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def predict(self, df: pl.DataFrame, features: List[str]) -> pl.DataFrame:
        """
        预测
        
        Args:
            df: 包含特征的DataFrame
            features: 特征列名列表
            
        Returns:
            包含预测结果的DataFrame
        """
        if self.model is None:
            logger.warning("Model not loaded, using simple ranking")
            return self._simple_predict(df, features)
        
        try:
            X = df.select(features).to_numpy()
            predictions = self.model.predict(X)
            
            return df.with_columns([
                pl.Series('prediction', predictions)
            ])
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return self._simple_predict(df, features)
    
    def _simple_predict(self, df: pl.DataFrame, features: List[str]) -> pl.DataFrame:
        """简单的排名预测"""
        # 简单平均
        feature_expr = sum(pl.col(f) for f in features) / len(features)
        
        return df.with_columns([
            feature_expr.alias('prediction')
        ])
    
    def predict_topn(self, df: pl.DataFrame, features: List[str], n: int = 20) -> pl.DataFrame:
        """
        预测并返回Top N
        
        Args:
            df: 包含特征的DataFrame
            features: 特征列名列表
            n: 返回数量
            
        Returns:
            Top N的DataFrame
        """
        pred_df = self.predict(df, features)
        
        return pred_df.sort('prediction', descending=True).head(n)
