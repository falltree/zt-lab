"""
Crowding Detection Engine - 拥挤交易检测引擎
识别TopN组合中多只股票是否本质上属于同一交易
通过收益相似度、因子相似度、波动率同步三个维度向量化计算
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("crowding_engine", "trainhub")

# 核心因子列表（用于因子相似度计算）
CORE_FACTORS = [
    "pdi", "mdi", "adx",
    "rsi1", "rsi2", "rsi3",
    "cci",
    "k", "d", "j",
    "dif", "dea", "macd",
    "bb", "band_width",
    "vol", "mavol5", "mavol35",
]

# 风险等级阈值
RISK_THRESHOLDS = {
    "low": (0.0, 0.3),
    "medium": (0.3, 0.5),
    "high": (0.5, 0.7),
    "critical": (0.7, 1.0),
}

# 权重配置
WEIGHT_RETURN_SIMILARITY = 0.4
WEIGHT_FACTOR_SIMILARITY = 0.3
WEIGHT_VOLATILITY_SYNC = 0.3


class CrowdingEngine:
    """拥挤交易检测引擎 - 识别TopN组合中的拥挤交易"""

    @classmethod
    def detect_crowding(cls, topn_df: pl.DataFrame, cs_df: pl.DataFrame,
                        n_top: int = 20) -> Tuple[pl.DataFrame, Dict]:
        """检测TopN组合中的拥挤交易。

        Args:
            topn_df: TopN股票 [symbol, score, ...]
            cs_df: CS横截面数据（含因子值）
            n_top: 检测前N只

        Returns:
            (crowding_df, crowding_report)
            crowding_df: [symbol, crowding_score, cluster_id]
            crowding_report: {crowding_score, n_clusters, overcrowded_clusters, risk_level}
        """
        if topn_df.is_empty() or cs_df.is_empty():
            empty_df = pl.DataFrame({
                "symbol": pl.Series([], dtype=pl.Utf8),
                "crowding_score": pl.Series([], dtype=pl.Float64),
                "cluster_id": pl.Series([], dtype=pl.Int32),
            })
            return empty_df, {"crowding_score": 0.0, "n_clusters": 0,
                              "overcrowded_clusters": 0, "risk_level": "low"}

        topn = topn_df.head(n_top)
        symbols = topn["symbol"].to_list()
        topn_cs = cs_df.filter(pl.col("symbol").is_in(symbols))

        if topn_cs.height < 2:
            result = topn.with_columns([
                pl.lit(0.0).alias("crowding_score"),
                pl.lit(0).alias("cluster_id"),
            ])
            return result, {"crowding_score": 0.0, "n_clusters": 0,
                            "overcrowded_clusters": 0, "risk_level": "low"}

        # 三个维度向量化计算
        return_sim = cls._compute_return_similarity(topn_cs)
        factor_sim = cls._compute_factor_similarity(topn_cs)
        vol_sync = cls._compute_volatility_sync(topn_cs)

        # 综合拥挤评分
        crowding_score = (
            return_sim * WEIGHT_RETURN_SIMILARITY
            + factor_sim * WEIGHT_FACTOR_SIMILARITY
            + vol_sync * WEIGHT_VOLATILITY_SYNC
        )

        # 聚类检测
        cluster_assignments = cls._assign_clusters(topn_cs, return_sim)
        n_clusters = len(set(cluster_assignments.values()))
        overcrowded = sum(1 for cid in set(cluster_assignments.values())
                          if list(cluster_assignments.values()).count(cid) > n_top // 3)

        # 风险等级
        risk_level = cls._get_risk_level(crowding_score)

        # 构建结果DataFrame
        symbol_order = topn_cs["symbol"].to_list()
        scores = [crowding_score] * len(symbol_order)
        cluster_ids = [cluster_assignments.get(s, 0) for s in symbol_order]

        crowding_df = pl.DataFrame({
            "symbol": symbol_order,
            "crowding_score": pl.Series(scores, dtype=pl.Float64),
            "cluster_id": pl.Series(cluster_ids, dtype=pl.Int32),
        })

        # 按原始topn顺序合并
        result = topn.join(crowding_df, on="symbol", how="left")

        report = {
            "crowding_score": round(crowding_score, 4),
            "return_similarity": round(return_sim, 4),
            "factor_similarity": round(factor_sim, 4),
            "volatility_sync": round(vol_sync, 4),
            "n_clusters": n_clusters,
            "overcrowded_clusters": overcrowded,
            "risk_level": risk_level,
        }

        logger.info(f"  Crowding: score={crowding_score:.4f} risk={risk_level} "
                     f"clusters={n_clusters} overcrowded={overcrowded}")

        return result, report

    @classmethod
    def _compute_return_similarity(cls, topn_cs: pl.DataFrame) -> float:
        """计算TopN股票近期收益的相关矩阵均值（向量化）。

        相关>0.7的归为一簇，返回平均相关系数作为相似度指标。
        """
        return_cols = [c for c in ["pct_chg_5d", "pct_chg_10d", "pct_chg_20d"]
                       if c in topn_cs.columns]
        if not return_cols:
            # 使用close计算收益
            if "close" in topn_cs.columns:
                return_cols = ["close"]
            else:
                return 0.0

        # 构建因子矩阵（symbol × return_cols）
        mat = topn_cs.select(return_cols).to_numpy()
        mat = np.nan_to_num(mat, nan=0.0)

        if mat.shape[0] < 2 or mat.shape[1] < 1:
            return 0.0

        # 计算相关矩阵
        if mat.shape[1] == 1:
            # 单列无法算相关，用变异系数近似
            cv = np.std(mat) / (np.mean(np.abs(mat)) + 1e-10)
            return float(np.clip(1.0 - cv, 0.0, 1.0))

        corr = np.corrcoef(mat)
        if corr.ndim < 2:
            return 0.0

        # 取上三角均值（排除对角线）
        n = corr.shape[0]
        if n < 2:
            return 0.0

        upper_tri = corr[np.triu_indices(n, k=1)]
        avg_corr = float(np.nanmean(np.abs(upper_tri)))

        # 高相关对占比
        high_corr_ratio = float(np.mean(np.abs(upper_tri) > 0.7))

        # 综合相似度 = 平均相关 * 0.6 + 高相关占比 * 0.4
        similarity = avg_corr * 0.6 + high_corr_ratio * 0.4
        return float(np.clip(similarity, 0.0, 1.0))

    @classmethod
    def _compute_factor_similarity(cls, topn_cs: pl.DataFrame) -> float:
        """计算TopN股票在因子空间的欧氏距离（向量化）。

        返回归一化的平均相似度。
        """
        available_factors = [f for f in CORE_FACTORS if f in topn_cs.columns]
        if not available_factors:
            return 0.0

        # 构建因子矩阵并标准化
        factor_mat = topn_cs.select(available_factors).to_numpy()
        factor_mat = np.nan_to_num(factor_mat, nan=0.0)

        # Z-score标准化
        col_mean = factor_mat.mean(axis=0)
        col_std = factor_mat.std(axis=0)
        col_std[col_std < 1e-10] = 1.0
        factor_mat = (factor_mat - col_mean) / col_std

        n = factor_mat.shape[0]
        if n < 2:
            return 0.0

        # 计算两两欧氏距离（向量化）
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b
        sq_norms = np.sum(factor_mat ** 2, axis=1)
        dot_product = factor_mat @ factor_mat.T
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2 * dot_product
        dist_sq = np.maximum(dist_sq, 0.0)  # 数值稳定性
        dists = np.sqrt(dist_sq)

        # 取上三角
        upper_dists = dists[np.triu_indices(n, k=1)]
        avg_dist = float(np.mean(upper_dists))

        # 归一化：最大可能距离 = sqrt(n_factors * 4)（标准化后每个维度最大差~2）
        max_dist = np.sqrt(len(available_factors) * 4)
        similarity = 1.0 - min(avg_dist / max_dist, 1.0)

        return float(np.clip(similarity, 0.0, 1.0))

    @classmethod
    def _compute_volatility_sync(cls, topn_cs: pl.DataFrame) -> float:
        """计算近期波动率是否同步变化（向量化）。

        使用波动率指标的相关性衡量同步程度。
        """
        vol_cols = [c for c in ["std20", "std5", "atr", "volatility"]
                    if c in topn_cs.columns]
        if not vol_cols:
            # 退而求其次，用成交量相关
            vol_cols = [c for c in ["vol", "mavol5", "mavol35"]
                        if c in topn_cs.columns]
        if not vol_cols:
            return 0.0

        mat = topn_cs.select(vol_cols).to_numpy()
        mat = np.nan_to_num(mat, nan=0.0)

        if mat.shape[0] < 2:
            return 0.0

        # 标准化
        col_mean = mat.mean(axis=0)
        col_std = mat.std(axis=0)
        col_std[col_std < 1e-10] = 1.0
        mat_norm = (mat - col_mean) / col_std

        # 计算行向量之间的相关系数
        if mat_norm.shape[1] == 1:
            # 单列：用值的分散度反推同步性
            cv = np.std(mat_norm[:, 0]) / (np.mean(np.abs(mat_norm[:, 0])) + 1e-10)
            return float(np.clip(1.0 - cv, 0.0, 1.0))

        # 多列：计算行间余弦相似度
        row_norms = np.linalg.norm(mat_norm, axis=1, keepdims=True)
        row_norms[row_norms < 1e-10] = 1.0
        mat_unit = mat_norm / row_norms
        cos_sim = mat_unit @ mat_unit.T

        # 取上三角均值
        n = cos_sim.shape[0]
        upper_cos = cos_sim[np.triu_indices(n, k=1)]
        avg_sync = float(np.mean(np.abs(upper_cos)))

        return float(np.clip(avg_sync, 0.0, 1.0))

    @classmethod
    def _assign_clusters(cls, topn_cs: pl.DataFrame,
                         return_sim: float) -> Dict[str, int]:
        """基于收益相关矩阵进行聚类分配（Union-Find）。

        相关>0.7的归为一簇。
        """
        symbols = topn_cs["symbol"].to_list()
        n = len(symbols)
        if n < 2:
            return {s: 0 for s in symbols}

        # 构建收益矩阵
        return_cols = [c for c in ["pct_chg_5d", "pct_chg_10d", "pct_chg_20d"]
                       if c in topn_cs.columns]
        if not return_cols:
            if "close" in topn_cs.columns:
                return_cols = ["close"]
            else:
                return {s: i for i, s in enumerate(symbols)}

        mat = topn_cs.select(return_cols).to_numpy()
        mat = np.nan_to_num(mat, nan=0.0)

        if mat.shape[1] < 2:
            # 单列用值距离聚类
            vals = mat[:, 0]
            threshold = np.std(vals) * 0.5 if np.std(vals) > 1e-10 else 1.0
            parent = list(range(n))

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(x: int, y: int) -> None:
                px, py = find(x), find(y)
                if px != py:
                    parent[px] = py

            for i in range(n):
                for j in range(i + 1, n):
                    if abs(vals[i] - vals[j]) < threshold:
                        union(i, j)

            assignments = {}
            cluster_map: Dict[int, int] = {}
            next_id = 0
            for i, s in enumerate(symbols):
                root = find(i)
                if root not in cluster_map:
                    cluster_map[root] = next_id
                    next_id += 1
                assignments[s] = cluster_map[root]
            return assignments

        # 多列用相关矩阵聚类
        corr = np.corrcoef(mat)
        if corr.ndim < 2:
            return {s: i for i, s in enumerate(symbols)}

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i in range(n):
            for j in range(i + 1, n):
                if abs(corr[i, j]) > 0.7:
                    union(i, j)

        assignments = {}
        cluster_map: Dict[int, int] = {}
        next_id = 0
        for i, s in enumerate(symbols):
            root = find(i)
            if root not in cluster_map:
                cluster_map[root] = next_id
                next_id += 1
            assignments[s] = cluster_map[root]

        return assignments

    @classmethod
    def _get_risk_level(cls, score: float) -> str:
        """根据拥挤评分判断风险等级。"""
        for level, (low, high) in RISK_THRESHOLDS.items():
            if low <= score < high:
                return level
        return "critical"
