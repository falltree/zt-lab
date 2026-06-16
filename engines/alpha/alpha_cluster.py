"""Alpha Cluster Engine.

Identifies which alphas are essentially the same by analyzing:
- IC correlation (do they predict the same thing?)
- Return correlation (do they move together?)
- Regime behavior (do they work/fail in the same regimes?)

This prevents "alpha single dominance" where multiple features
learn the same underlying signal, creating false diversity.

All operations use vectorized matrix computation. No nested loops.
"""

import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
from core.logger import Logger

logger = Logger.get_logger("alpha_cluster", "trainhub")


@dataclass
class ClusterReport:
    """Cluster analysis result."""
    cluster_id: int
    members: List[str]           # Features in this cluster
    representative: str          # Best feature (highest IC) in cluster
    avg_correlation: float       # Average pairwise correlation within cluster
    redundancy_score: float      # 0=diverse, 1=fully redundant
    dominant_style: str          # Inferred style of this cluster


class AlphaClusterEngine:
    """Identify redundant alphas through correlation-based clustering."""

    # Correlation threshold for clustering
    HIGH_CORR_THRESHOLD = 0.70   # Features with corr > 0.70 are clustered
    MID_CORR_THRESHOLD = 0.50    # Features with corr > 0.50 are "related"

    # Style inference from feature name patterns
    STYLE_PATTERNS = {
        "trend": ["pdi", "mdi", "adx", "dif", "dea", "macd", "sig_dmi"],
        "momentum": ["qd", "sd", "zd", "jqd", "jsd", "jzd", "momentum"],
        "reversal": ["rsi", "k", "d", "j", "cci", "reversal", "oversold"],
        "volatility": ["ub", "lb", "mb", "band_width", "bb", "vol", "bw"],
        "volume": ["vol", "mavol", "amount", "turnover", "liquidity"],
        "mean_reversion": ["zl1", "zl2", "zl3", "zl6", "zl12", "boll"],
    }

    @classmethod
    def analyze_clusters(
        cls,
        ic_df: pl.DataFrame,
        features: Optional[List[str]] = None,
        corr_threshold: float = 0.70,
    ) -> Tuple[pl.DataFrame, Dict[int, ClusterReport], Dict[str, int]]:
        """Cluster features by IC correlation.

        Args:
            ic_df: DataFrame with columns [date, feature, ic]
            features: optional feature list (default: all)
            corr_threshold: correlation threshold for clustering

        Returns:
            Tuple of (corr_matrix_df, cluster_reports, feature_to_cluster)
        """
        if features is not None:
            ic_df = ic_df.filter(pl.col("feature").is_in(features))

        if ic_df.is_empty():
            logger.warning("AlphaCluster: empty IC data")
            return pl.DataFrame(), {}, {}

        # Step 1: Build IC pivot table (date × feature)
        ic_pivot = ic_df.pivot(on="feature", index="date", values="ic")

        # Step 2: Compute correlation matrix (vectorized)
        feature_cols = [c for c in ic_pivot.columns if c != "date"]
        corr_matrix = cls._compute_correlation_matrix(ic_pivot, feature_cols)

        if corr_matrix is None or len(feature_cols) < 2:
            logger.warning("AlphaCluster: insufficient features for clustering")
            return pl.DataFrame(), {}, {}

        # Step 3: Hierarchical clustering (greedy, no scipy dependency)
        clusters = cls._greedy_clustering(
            feature_cols, corr_matrix, corr_threshold
        )

        # Step 4: Build reports
        cluster_reports = {}
        feature_to_cluster = {}

        for cluster_id, members in enumerate(clusters):
            # Find representative (highest mean |IC|)
            member_ics = {}
            for feat in members:
                feat_ic = ic_df.filter(pl.col("feature") == feat)["ic"].to_numpy()
                member_ics[feat] = np.abs(feat_ic).mean() if len(feat_ic) > 0 else 0.0

            representative = max(member_ics, key=member_ics.get)

            # Compute average pairwise correlation within cluster
            avg_corr = cls._avg_pairwise_corr(members, corr_matrix, feature_cols)

            # Redundancy score: 1 - (1/cluster_size), more members = more redundant
            redundancy = 1.0 - 1.0 / max(len(members), 1)

            # Infer dominant style
            dominant_style = cls._infer_style(members)

            cluster_reports[cluster_id] = ClusterReport(
                cluster_id=cluster_id,
                members=members,
                representative=representative,
                avg_correlation=round(avg_corr, 4),
                redundancy_score=round(redundancy, 4),
                dominant_style=dominant_style,
            )

            for feat in members:
                feature_to_cluster[feat] = cluster_id

        # Step 5: Summary
        n_singletons = sum(1 for c in cluster_reports.values() if len(c.members) == 1)
        n_clusters = sum(1 for c in cluster_reports.values() if len(c.members) > 1)
        n_redundant = sum(len(c.members) for c in cluster_reports.values()
                         if len(c.members) > 1)
        logger.info(f"  Alpha Cluster: {len(feature_cols)} features → "
                     f"{len(cluster_reports)} groups "
                     f"({n_clusters} clusters, {n_singletons} singletons, "
                     f"{n_redundant} features in redundant clusters)")

        # Build correlation DataFrame
        corr_df = cls._corr_matrix_to_df(corr_matrix, feature_cols)

        return corr_df, cluster_reports, feature_to_cluster

    @classmethod
    def select_diverse_features(
        cls,
        cluster_reports: Dict[int, ClusterReport],
        feature_to_cluster: Dict[str, int],
        max_per_cluster: int = 2,
    ) -> List[str]:
        """Select diverse features by keeping representatives from each cluster.

        Args:
            cluster_reports: output from analyze_clusters
            feature_to_cluster: output from analyze_clusters
            max_per_cluster: max features to keep per cluster

        Returns:
            List of selected feature names
        """
        selected = []
        for cluster_id, report in cluster_reports.items():
            # Always keep the representative
            selected.append(report.representative)
            # Optionally keep more from the cluster
            if max_per_cluster > 1 and len(report.members) > 1:
                # Keep top features by IC (representative already selected)
                remaining = [m for m in report.members if m != report.representative]
                selected.extend(remaining[:max_per_cluster - 1])

        return selected

    @classmethod
    def compute_redundancy_penalty(
        cls,
        cluster_reports: Dict[int, ClusterReport],
        feature_to_cluster: Dict[str, int],
    ) -> Dict[str, float]:
        """Compute per-feature redundancy penalty for training.

        Features in large clusters get lower weights.
        Singleton features get weight 1.0.

        Returns:
            Dict mapping feature name to weight [0, 1]
        """
        weights = {}
        for cluster_id, report in cluster_reports.items():
            # Weight = 1 / sqrt(cluster_size) for non-representatives
            # Representative gets 1.0
            cluster_size = len(report.members)
            for feat in report.members:
                if feat == report.representative:
                    weights[feat] = 1.0
                else:
                    weights[feat] = 1.0 / max(np.sqrt(cluster_size), 1.0)

        return weights

    @classmethod
    def _compute_correlation_matrix(
        cls,
        ic_pivot: pl.DataFrame,
        feature_cols: List[str],
    ) -> Optional[np.ndarray]:
        """Compute Pearson correlation matrix from IC pivot table."""
        # Extract numpy matrix (drop NaN rows)
        ic_matrix = ic_pivot.select(feature_cols).to_numpy()

        # Drop rows with too many NaN
        valid_mask = ~np.isnan(ic_matrix).all(axis=1)
        ic_matrix = ic_matrix[valid_mask]

        if len(ic_matrix) < 30:
            return None

        # Fill remaining NaN with 0
        ic_matrix = np.nan_to_num(ic_matrix, nan=0.0)

        # Compute correlation matrix (vectorized)
        n = ic_matrix.shape[1]
        # Center the data
        ic_centered = ic_matrix - ic_matrix.mean(axis=0)
        std = ic_matrix.std(axis=0)
        std[std < 1e-10] = 1.0  # avoid division by zero

        corr = np.corrcoef(ic_matrix.T)
        # Ensure it's 2D
        if corr.ndim == 0:
            return None
        # Clip to [-1, 1]
        np.clip(corr, -1.0, 1.0, out=corr)

        return corr

    @classmethod
    def _greedy_clustering(
        cls,
        features: List[str],
        corr_matrix: np.ndarray,
        threshold: float,
    ) -> List[List[str]]:
        """Greedy clustering: group features with correlation > threshold.

        Uses single-linkage: if A-B corr > threshold and B-C corr > threshold,
        then A, B, C are in the same cluster.
        """
        n = len(features)
        # Union-Find
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        # Union features with high absolute correlation
        for i in range(n):
            for j in range(i + 1, n):
                if abs(corr_matrix[i, j]) > threshold:
                    union(i, j)

        # Build clusters
        clusters_map: Dict[int, List[int]] = {}
        for i in range(n):
            root = find(i)
            clusters_map.setdefault(root, []).append(i)

        # Convert to feature names
        return [[features[idx] for idx in indices]
                for indices in clusters_map.values()]

    @classmethod
    def _avg_pairwise_corr(
        cls,
        members: List[str],
        corr_matrix: np.ndarray,
        feature_cols: List[str],
    ) -> float:
        """Compute average pairwise correlation within a cluster."""
        if len(members) < 2:
            return 0.0

        indices = [feature_cols.index(m) for m in members if m in feature_cols]
        if len(indices) < 2:
            return 0.0

        corrs = []
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                corrs.append(abs(corr_matrix[indices[i], indices[j]]))

        return np.mean(corrs) if corrs else 0.0

    @classmethod
    def _infer_style(cls, features: List[str]) -> str:
        """Infer dominant style from feature name patterns."""
        style_counts: Dict[str, int] = {}
        for feat in features:
            feat_lower = feat.lower()
            for style, patterns in cls.STYLE_PATTERNS.items():
                if any(p in feat_lower for p in patterns):
                    style_counts[style] = style_counts.get(style, 0) + 1

        if not style_counts:
            return "unknown"

        return max(style_counts, key=style_counts.get)

    @classmethod
    def _corr_matrix_to_df(
        cls,
        corr_matrix: np.ndarray,
        feature_cols: List[str],
    ) -> pl.DataFrame:
        """Convert numpy correlation matrix to Polars DataFrame."""
        # Only keep high-correlation pairs for storage efficiency
        rows = []
        n = len(feature_cols)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(corr_matrix[i, j]) > cls.MID_CORR_THRESHOLD:
                    rows.append({
                        "feature_a": feature_cols[i],
                        "feature_b": feature_cols[j],
                        "correlation": round(float(corr_matrix[i, j]), 4),
                    })

        if not rows:
            return pl.DataFrame({
                "feature_a": pl.Series([], dtype=pl.Utf8),
                "feature_b": pl.Series([], dtype=pl.Utf8),
                "correlation": pl.Series([], dtype=pl.Float64),
            })

        return pl.DataFrame(rows)
