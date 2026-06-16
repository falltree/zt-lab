"""Alpha Health Monitor.

Comprehensive health assessment of alpha factors by integrating:
- Decay analysis (from AlphaDecayEngine)
- Behavior profiling (from AlphaBehaviorAnalyzer)
- Cluster redundancy (from AlphaClusterEngine, optional)

Produces a unified health score and status classification with
actionable recommendations.

All operations are vectorized using Polars. No per-stock loops.
"""

import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("health_monitor", "trainhub")


class HealthMonitor:
    """Comprehensive alpha health assessment."""

    # Score weights
    DECAY_WEIGHT = 0.4
    BEHAVIOR_WEIGHT = 0.3
    REDUNDANCY_WEIGHT = 0.3

    # Status thresholds
    EXCELLENT_THRESHOLD = 0.7
    GOOD_THRESHOLD = 0.5
    DEGRADED_THRESHOLD = 0.3

    @classmethod
    def assess_health(
        cls,
        decay_reports: Dict,
        behavior_profiles: Dict,
        cluster_reports: Optional[Dict] = None,
    ) -> Tuple[pl.DataFrame, Dict[str, Dict]]:
        """Comprehensive alpha health assessment.

        Args:
            decay_reports: AlphaDecayEngine output {feature: DecayReport}
            behavior_profiles: AlphaBehaviorAnalyzer output
                               {feature: {turnover, persistence, ...}}
            cluster_reports: AlphaClusterEngine output
                             {cluster_id: ClusterReport} (optional)

        Returns:
            Tuple of (health_df, health_profiles)
            health_df: [feature, health_score, decay_score, behavior_score,
                        redundancy_score, status]
            health_profiles: {feature: {health_score, decay_score,
                                         behavior_score, redundancy_score,
                                         status, recommendations}}
        """
        # Collect all features from available sources
        all_features = set(decay_reports.keys()) | set(behavior_profiles.keys())
        if not all_features:
            logger.warning("HealthMonitor: no features to assess")
            return pl.DataFrame(), {}

        # Build redundancy lookup from cluster reports
        redundancy_lookup = cls._build_redundancy_lookup(cluster_reports)

        # Compute per-feature scores
        rows: List[Dict] = []
        health_profiles: Dict[str, Dict] = {}

        for feat in sorted(all_features):
            decay_score = cls._compute_decay_score(feat, decay_reports)
            behavior_score = cls._compute_behavior_score(feat, behavior_profiles)
            redundancy_score = cls._compute_redundancy_score(feat, redundancy_lookup)

            health_score = (
                cls.DECAY_WEIGHT * decay_score
                + cls.BEHAVIOR_WEIGHT * behavior_score
                + cls.REDUNDANCY_WEIGHT * redundancy_score
            )
            # Clamp to [0, 1]
            health_score = float(np.clip(health_score, 0.0, 1.0))

            status = cls._classify_status(health_score)
            recommendations = cls._generate_recommendations(
                decay_score, behavior_score, redundancy_score
            )

            rows.append({
                "feature": feat,
                "health_score": round(health_score, 4),
                "decay_score": round(decay_score, 4),
                "behavior_score": round(behavior_score, 4),
                "redundancy_score": round(redundancy_score, 4),
                "status": status,
            })

            health_profiles[feat] = {
                "health_score": round(health_score, 4),
                "decay_score": round(decay_score, 4),
                "behavior_score": round(behavior_score, 4),
                "redundancy_score": round(redundancy_score, 4),
                "status": status,
                "recommendations": recommendations,
            }

        health_df = pl.DataFrame(rows)

        # Summary log
        status_counts: Dict[str, int] = {}
        for profile in health_profiles.values():
            s = profile["status"]
            status_counts[s] = status_counts.get(s, 0) + 1
        summary = ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items()))
        logger.info(f"  Health Monitor: {len(health_profiles)} features assessed → {summary}")

        return health_df, health_profiles

    # ------------------------------------------------------------------
    # Score computation
    # ------------------------------------------------------------------

    @classmethod
    def _compute_decay_score(cls, feat: str, decay_reports: Dict) -> float:
        """Extract decay health score from AlphaDecayEngine reports.

        Returns:
            health_score from DecayReport, or 0.0 if not available.
        """
        report = decay_reports.get(feat)
        if report is None:
            return 0.0
        return float(getattr(report, "health_score", 0.0))

    @classmethod
    def _compute_behavior_score(cls, feat: str, behavior_profiles: Dict) -> float:
        """Compute behavior score from AlphaBehaviorAnalyzer profiles.

        Formula:
            behavior_score = 0.4 * (1 - turnover)
                           + 0.3 * max(persistence, 0)
                           + 0.3 * (1 - min(tail_risk / 5, 1))

        Returns:
            Score in [0, 1], or 0.0 if profile not available.
        """
        profile = behavior_profiles.get(feat)
        if profile is None:
            return 0.0

        turnover = profile.get("turnover", 0.5)
        persistence = profile.get("persistence", 0.0)
        tail_risk = profile.get("tail_risk", 0.0)

        score = (
            0.4 * (1.0 - turnover)
            + 0.3 * max(persistence, 0.0)
            + 0.3 * (1.0 - min(tail_risk / 5.0, 1.0))
        )
        return float(np.clip(score, 0.0, 1.0))

    @classmethod
    def _compute_redundancy_score(
        cls, feat: str, redundancy_lookup: Dict[str, float]
    ) -> float:
        """Compute redundancy score from cluster analysis.

        Representative feature = 1.0
        Non-representative = 1 / sqrt(cluster_size)

        If no cluster info, default to 1.0 (no penalty).
        """
        return redundancy_lookup.get(feat, 1.0)

    # ------------------------------------------------------------------
    # Redundancy lookup builder
    # ------------------------------------------------------------------

    @classmethod
    def _build_redundancy_lookup(
        cls, cluster_reports: Optional[Dict]
    ) -> Dict[str, float]:
        """Build feature → redundancy_score mapping from cluster reports.

        Returns:
            Dict mapping feature name to redundancy score.
            Representative features get 1.0.
            Non-representative features get 1/sqrt(cluster_size).
        """
        if cluster_reports is None:
            return {}

        lookup: Dict[str, float] = {}
        for cluster_id, report in cluster_reports.items():
            members = getattr(report, "members", [])
            representative = getattr(report, "representative", None)
            cluster_size = max(len(members), 1)

            for feat in members:
                if feat == representative:
                    lookup[feat] = 1.0
                else:
                    lookup[feat] = 1.0 / max(np.sqrt(cluster_size), 1.0)

        return lookup

    # ------------------------------------------------------------------
    # Status classification
    # ------------------------------------------------------------------

    @classmethod
    def _classify_status(cls, health_score: float) -> str:
        """Classify health score into status label.

        - "excellent": health >= 0.7
        - "good": health >= 0.5
        - "degraded": health >= 0.3
        - "critical": health < 0.3
        """
        if health_score >= cls.EXCELLENT_THRESHOLD:
            return "excellent"
        elif health_score >= cls.GOOD_THRESHOLD:
            return "good"
        elif health_score >= cls.DEGRADED_THRESHOLD:
            return "degraded"
        else:
            return "critical"

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------

    @classmethod
    def _generate_recommendations(
        cls,
        decay_score: float,
        behavior_score: float,
        redundancy_score: float,
    ) -> List[str]:
        """Generate actionable recommendations based on sub-scores.

        Thresholds:
        - decay_score < 0.4 → "衰减警告"
        - behavior_score < 0.4 → "行为噪声"
        - redundancy_score < 0.7 → "冗余风险"
        """
        recommendations: List[str] = []

        if decay_score < 0.4:
            recommendations.append("衰减警告")
        if behavior_score < 0.4:
            recommendations.append("行为噪声")
        if redundancy_score < 0.7:
            recommendations.append("冗余风险")

        return recommendations
