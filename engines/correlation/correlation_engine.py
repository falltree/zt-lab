"""
Correlation Analysis Engine - Alpha相关性分析引擎
分析不同Alpha之间是否本质相同，通过IC相关、Regime相关、独立性评分三个维度
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("correlation_engine", "trainhub")

# 相关性阈值
HIGH_CORR_THRESHOLD = 0.70
MID_CORR_THRESHOLD = 0.50

# Regime分类（基于市场状态列）
REGIME_COL = "regime"


class CorrelationEngine:
    """Alpha相关性分析引擎 - 分析不同Alpha是否本质相同"""

    @classmethod
    def analyze_correlations(cls, ic_df: pl.DataFrame,
                             features: Optional[List[str]] = None) -> Tuple[pl.DataFrame, Dict[str, Dict]]:
        """分析Alpha之间的多维相关性。

        Args:
            ic_df: [date, feature, ic]
            features: 可选特征列表

        Returns:
            (corr_df, corr_profiles)
            corr_df: [feature_a, feature_b, ic_corr, return_corr, regime_corr]
            corr_profiles: {feature: {high_corr_features, independence_score}}
        """
        if features is not None:
            ic_df = ic_df.filter(pl.col("feature").is_in(features))

        if ic_df.is_empty():
            logger.warning("CorrelationEngine: empty IC data")
            empty_df = pl.DataFrame({
                "feature_a": pl.Series([], dtype=pl.Utf8),
                "feature_b": pl.Series([], dtype=pl.Utf8),
                "ic_corr": pl.Series([], dtype=pl.Float64),
                "return_corr": pl.Series([], dtype=pl.Float64),
                "regime_corr": pl.Series([], dtype=pl.Float64),
            })
            return empty_df, {}

        # Step 1: 构建IC透视表 (date × feature)
        ic_pivot = ic_df.pivot(on="feature", index="date", values="ic")
        feature_cols = [c for c in ic_pivot.columns if c != "date"]

        if len(feature_cols) < 2:
            logger.warning("CorrelationEngine: insufficient features for analysis")
            empty_df = pl.DataFrame({
                "feature_a": pl.Series([], dtype=pl.Utf8),
                "feature_b": pl.Series([], dtype=pl.Utf8),
                "ic_corr": pl.Series([], dtype=pl.Float64),
                "return_corr": pl.Series([], dtype=pl.Float64),
                "regime_corr": pl.Series([], dtype=pl.Float64),
            })
            return empty_df, {}

        # Step 2: 计算IC相关矩阵
        ic_corr_matrix = cls._compute_corr_matrix(ic_pivot, feature_cols)

        # Step 3: 计算Regime相关性
        regime_corr_matrix = cls._compute_regime_correlation(ic_df, feature_cols)

        # Step 4: 构建结果DataFrame（只保留显著相关对）
        corr_rows = cls._build_corr_rows(feature_cols, ic_corr_matrix,
                                          regime_corr_matrix)

        # Step 5: 计算每个特征的独立性画像
        corr_profiles = cls._compute_profiles(feature_cols, ic_corr_matrix,
                                               regime_corr_matrix)

        # Step 6: 日志输出
        n_high_corr = sum(1 for r in corr_rows if abs(r[2]) > HIGH_CORR_THRESHOLD)
        avg_independence = np.mean([p["independence_score"]
                                    for p in corr_profiles.values()]) if corr_profiles else 0.0
        logger.info(f"  Correlation: {len(feature_cols)} features, "
                     f"{len(corr_rows)} pairs, {n_high_corr} high-corr, "
                     f"avg_independence={avg_independence:.4f}")

        if not corr_rows:
            empty_df = pl.DataFrame({
                "feature_a": pl.Series([], dtype=pl.Utf8),
                "feature_b": pl.Series([], dtype=pl.Utf8),
                "ic_corr": pl.Series([], dtype=pl.Float64),
                "return_corr": pl.Series([], dtype=pl.Float64),
                "regime_corr": pl.Series([], dtype=pl.Float64),
            })
            return empty_df, corr_profiles

        corr_df = pl.DataFrame({
            "feature_a": [r[0] for r in corr_rows],
            "feature_b": [r[1] for r in corr_rows],
            "ic_corr": pl.Series([r[2] for r in corr_rows], dtype=pl.Float64),
            "return_corr": pl.Series([r[3] for r in corr_rows], dtype=pl.Float64),
            "regime_corr": pl.Series([r[4] for r in corr_rows], dtype=pl.Float64),
        })

        return corr_df, corr_profiles

    @classmethod
    def _compute_corr_matrix(cls, ic_pivot: pl.DataFrame,
                              feature_cols: List[str]) -> np.ndarray:
        """计算IC时间序列的Pearson相关矩阵（向量化）。"""
        ic_matrix = ic_pivot.select(feature_cols).to_numpy()

        # 去除全NaN行
        valid_mask = ~np.isnan(ic_matrix).all(axis=1)
        ic_matrix = ic_matrix[valid_mask]

        if len(ic_matrix) < 30:
            logger.warning("CorrelationEngine: insufficient IC rows for correlation")
            return np.eye(len(feature_cols))

        ic_matrix = np.nan_to_num(ic_matrix, nan=0.0)

        corr = np.corrcoef(ic_matrix.T)
        if corr.ndim == 0:
            return np.eye(len(feature_cols))

        np.clip(corr, -1.0, 1.0, out=corr)
        return corr

    @classmethod
    def _compute_regime_correlation(cls, ic_df: pl.DataFrame,
                                     feature_cols: List[str]) -> np.ndarray:
        """计算不同Regime下IC是否同步变化（向量化）。

        方法：按regime分组计算IC均值，然后计算各特征在regime间表现的相关性。
        如果ic_df不含regime列，则退化为普通IC相关。
        """
        if REGIME_COL not in ic_df.columns:
            # 无regime信息，返回单位矩阵
            return np.eye(len(feature_cols))

        # 按regime × feature计算平均IC
        regime_ic = ic_df.group_by([REGIME_COL, "feature"]).agg(
            pl.col("ic").mean().alias("avg_ic")
        )

        regimes = regime_ic[REGIME_COL].unique().sort().to_list()
        if len(regimes) < 2:
            return np.eye(len(feature_cols))

        # 构建regime × feature矩阵
        regime_feat_mat = np.zeros((len(regimes), len(feature_cols)))
        regime_idx = {r: i for i, r in enumerate(regimes)}
        feat_idx = {f: i for i, f in enumerate(feature_cols)}

        for row in regime_ic.iter_rows(named=True):
            r_idx = regime_idx.get(row[REGIME_COL])
            f_idx = feat_idx.get(row["feature"])
            if r_idx is not None and f_idx is not None:
                val = row["avg_ic"]
                regime_feat_mat[r_idx, f_idx] = val if val is not None else 0.0

        # 计算特征间在regime维度的相关
        if regime_feat_mat.shape[0] < 2:
            return np.eye(len(feature_cols))

        corr = np.corrcoef(regime_feat_mat.T)
        if corr.ndim == 0:
            return np.eye(len(feature_cols))

        np.clip(corr, -1.0, 1.0, out=corr)
        return corr

    @classmethod
    def _build_corr_rows(cls, feature_cols: List[str],
                          ic_corr: np.ndarray,
                          regime_corr: np.ndarray) -> List[Tuple[str, str, float, float, float]]:
        """构建相关性行数据，只保留显著相关对。"""
        rows = []
        n = len(feature_cols)
        for i in range(n):
            for j in range(i + 1, n):
                ic_val = float(ic_corr[i, j])
                # return_corr暂用ic_corr近似（需要return数据时再扩展）
                return_val = float(ic_corr[i, j])
                regime_val = float(regime_corr[i, j])

                # 只保留任一维度中等以上相关的对
                if abs(ic_val) > MID_CORR_THRESHOLD or abs(regime_val) > MID_CORR_THRESHOLD:
                    rows.append((
                        feature_cols[i],
                        feature_cols[j],
                        round(ic_val, 4),
                        round(return_val, 4),
                        round(regime_val, 4),
                    ))
        return rows

    @classmethod
    def _compute_profiles(cls, feature_cols: List[str],
                           ic_corr: np.ndarray,
                           regime_corr: np.ndarray) -> Dict[str, Dict]:
        """计算每个特征的独立性画像。

        independence_score = 1 - max(abs(corr_with_others))
        """
        profiles = {}
        n = len(feature_cols)

        for i, feat in enumerate(feature_cols):
            # IC相关维度
            ic_corrs_with_others = np.delete(ic_corr[i, :], i)
            max_ic_corr = float(np.max(np.abs(ic_corrs_with_others))) if len(ic_corrs_with_others) > 0 else 0.0
            ic_independence = 1.0 - max_ic_corr

            # Regime相关维度
            regime_corrs_with_others = np.delete(regime_corr[i, :], i)
            max_regime_corr = float(np.max(np.abs(regime_corrs_with_others))) if len(regime_corrs_with_others) > 0 else 0.0
            regime_independence = 1.0 - max_regime_corr

            # 综合独立性
            independence_score = 0.6 * ic_independence + 0.4 * regime_independence

            # 高相关特征列表
            high_corr_features = []
            for j in range(n):
                if i != j and abs(ic_corr[i, j]) > HIGH_CORR_THRESHOLD:
                    high_corr_features.append(feature_cols[j])

            profiles[feat] = {
                "independence_score": round(independence_score, 4),
                "ic_independence": round(ic_independence, 4),
                "regime_independence": round(regime_independence, 4),
                "max_ic_corr": round(max_ic_corr, 4),
                "max_regime_corr": round(max_regime_corr, 4),
                "high_corr_features": high_corr_features,
                "n_high_corr": len(high_corr_features),
            }

        return profiles
