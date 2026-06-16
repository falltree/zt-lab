"""Alpha Ecology 完整研究流程。

调用所有engines形成完整研究流程:
1. Alpha Decay (衰减检测)
2. Alpha Cluster (聚类)
3. Style Classification (风格分类)
4. Regime Profile (regime映射)
5. Alpha Behavior (行为分析)
6. Correlation Analysis (相关性)
7. Health Monitor (健康评估)
8. Alpha Registry (注册画像)
"""
from typing import Dict, List, Optional

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("ecology_research", "trainhub")


class EcologyResearch:
    """Alpha Ecology 完整研究流程。"""

    # 保存位置常量
    _RESEARCH_DIR = "storage/research"
    _SUBDIRS = [
        "alpha_profiles",
        "alpha_clusters",
        "exposure_reports",
        "entropy_reports",
        "crowding_reports",
        "diversification_reports",
        "ecology_reports",
    ]

    @classmethod
    def run_full_analysis(
        cls,
        ic_df: pl.DataFrame,
        cs_df: pl.DataFrame,
        regime_df: Optional[pl.DataFrame] = None,
    ) -> Dict:
        """运行完整Alpha Ecology分析流程。

        流程:
        1. Alpha Decay (衰减检测)
        2. Alpha Cluster (聚类)
        3. Style Classification (风格分类)
        4. Regime Profile (regime映射)
        5. Alpha Behavior (行为分析)
        6. Correlation Analysis (相关性)
        7. Health Monitor (健康评估)
        8. Alpha Registry (注册画像)

        Args:
            ic_df: [date, feature, ic] IC时间序列
            cs_df: 横截面数据，至少包含 [date, close, volume]
            regime_df: 可选，[date, regime_trend] 或 [date, symbol, regime_trend]

        Returns:
            summary dict with all analysis results
        """
        results: Dict = {}
        features: List[str] = []

        if ic_df.is_empty():
            logger.warning("EcologyResearch: empty IC data, skipping analysis")
            return results

        features = ic_df["feature"].unique().to_list()
        logger.info(f"\n{'=' * 70}")
        logger.info(f"Alpha Ecology Research: {len(features)} features")
        logger.info(f"{'=' * 70}")

        # ================================================================
        # Step 1: Alpha Decay (衰减检测)
        # ================================================================
        logger.info("\n[1/8] Alpha Decay Detection...")
        try:
            from engines.alpha.alpha_decay import AlphaDecayEngine

            decay_df, decay_reports = AlphaDecayEngine.analyze_decay(ic_df)
            results["decay_df"] = decay_df
            results["decay_reports"] = decay_reports

            n_healthy = sum(
                1 for r in decay_reports.values() if r.decay_level == "healthy"
            )
            n_dead = sum(
                1 for r in decay_reports.values() if r.decay_level == "dead"
            )
            logger.info(f"  Decay: {n_healthy} healthy, {n_dead} dead, "
                        f"{len(decay_reports) - n_healthy - n_dead} warning/decaying")
        except Exception as e:
            logger.warning(f"  Alpha Decay failed: {e}")
            results["decay_df"] = pl.DataFrame()
            results["decay_reports"] = {}

        # ================================================================
        # Step 2: Alpha Cluster (聚类)
        # ================================================================
        logger.info("\n[2/8] Alpha Cluster Analysis...")
        try:
            from engines.alpha.alpha_cluster import AlphaClusterEngine

            corr_df, cluster_reports, feat_to_cluster = AlphaClusterEngine.analyze_clusters(
                ic_df, corr_threshold=0.70
            )
            results["corr_df"] = corr_df
            results["cluster_reports"] = cluster_reports
            results["feat_to_cluster"] = feat_to_cluster

            n_clusters = len(cluster_reports)
            logger.info(f"  Cluster: {n_clusters} clusters identified")
        except Exception as e:
            logger.warning(f"  Alpha Cluster failed: {e}")
            results["corr_df"] = pl.DataFrame()
            results["cluster_reports"] = {}
            results["feat_to_cluster"] = {}

        # ================================================================
        # Step 3: Style Classification (风格分类)
        # ================================================================
        logger.info("\n[3/8] Style Classification...")
        try:
            from engines.alpha.style_classifier import StyleClassifier

            style_df, style_profiles = StyleClassifier.classify_styles(ic_df, cs_df)
            results["style_df"] = style_df
            results["style_profiles"] = style_profiles

            style_counts = style_df.group_by("style").len().sort("len", descending=True)
            logger.info(f"  Style: {len(style_profiles)} features classified")
        except Exception as e:
            logger.warning(f"  Style Classification failed: {e}")
            results["style_df"] = pl.DataFrame()
            results["style_profiles"] = {}

        # ================================================================
        # Step 4: Regime Profile (regime映射)
        # ================================================================
        logger.info("\n[4/8] Regime Profile...")
        if regime_df is not None and not regime_df.is_empty():
            try:
                from engines.alpha.regime_profile import RegimeProfiler

                regime_perf_df, regime_profiles = RegimeProfiler.profile_regime_performance(
                    ic_df, regime_df
                )
                results["regime_perf_df"] = regime_perf_df
                results["regime_profiles"] = regime_profiles

                logger.info(f"  Regime: {len(regime_profiles)} features profiled")
            except Exception as e:
                logger.warning(f"  Regime Profile failed: {e}")
                results["regime_perf_df"] = pl.DataFrame()
                results["regime_profiles"] = {}
        else:
            logger.info("  Regime: skipped (no regime_df provided)")
            results["regime_perf_df"] = pl.DataFrame()
            results["regime_profiles"] = {}

        # ================================================================
        # Step 5: Alpha Behavior (行为分析)
        # ================================================================
        logger.info("\n[5/8] Alpha Behavior Analysis...")
        try:
            behavior_df, behavior_profiles = cls._analyze_behavior(ic_df)
            results["behavior_df"] = behavior_df
            results["behavior_profiles"] = behavior_profiles

            logger.info(f"  Behavior: {len(behavior_profiles)} features analyzed")
        except Exception as e:
            logger.warning(f"  Alpha Behavior failed: {e}")
            results["behavior_df"] = pl.DataFrame()
            results["behavior_profiles"] = {}

        # ================================================================
        # Step 6: Correlation Analysis (相关性)
        # ================================================================
        logger.info("\n[6/8] Correlation Analysis...")
        try:
            from engines.correlation.correlation_engine import CorrelationEngine

            corr_analysis_df, corr_profiles = CorrelationEngine.analyze_correlations(ic_df)
            results["corr_analysis_df"] = corr_analysis_df
            results["corr_profiles"] = corr_profiles

            avg_independence = (
                sum(p.get("independence_score", 0.0) for p in corr_profiles.values())
                / max(len(corr_profiles), 1)
            )
            logger.info(f"  Correlation: avg independence = {avg_independence:.4f}")
        except Exception as e:
            logger.warning(f"  Correlation Analysis failed: {e}")
            results["corr_analysis_df"] = pl.DataFrame()
            results["corr_profiles"] = {}

        # ================================================================
        # Step 7: Health Monitor (健康评估)
        # ================================================================
        logger.info("\n[7/8] Health Monitor...")
        try:
            health_df, health_profiles = cls._compute_health(
                results.get("decay_reports", {}),
                results.get("corr_profiles", {}),
                results.get("behavior_profiles", {}),
            )
            results["health_df"] = health_df
            results["health_profiles"] = health_profiles

            n_healthy = sum(
                1 for p in health_profiles.values()
                if p.get("health_level") == "healthy"
            )
            logger.info(f"  Health: {n_healthy}/{len(health_profiles)} healthy")
        except Exception as e:
            logger.warning(f"  Health Monitor failed: {e}")
            results["health_df"] = pl.DataFrame()
            results["health_profiles"] = {}

        # ================================================================
        # Step 8: Alpha Registry (注册画像)
        # ================================================================
        logger.info("\n[8/8] Alpha Registry Update...")
        try:
            from core.registry.alpha_registry import AlphaRegistry

            registry = AlphaRegistry.get_instance()
            cls._register_profiles(registry, results, features)
            registry.save()

            logger.info(f"  Registry: {len(registry)} profiles registered")
        except Exception as e:
            logger.warning(f"  Alpha Registry failed: {e}")

        # ================================================================
        # Summary
        # ================================================================
        logger.info(f"\n{'=' * 70}")
        logger.info("Alpha Ecology Research Complete")
        logger.info(f"  Features analyzed: {len(features)}")
        logger.info(f"  Decay reports: {len(results.get('decay_reports', {}))}")
        logger.info(f"  Cluster reports: {len(results.get('cluster_reports', {}))}")
        logger.info(f"  Style profiles: {len(results.get('style_profiles', {}))}")
        logger.info(f"  Regime profiles: {len(results.get('regime_profiles', {}))}")
        logger.info(f"  Behavior profiles: {len(results.get('behavior_profiles', {}))}")
        logger.info(f"  Correlation profiles: {len(results.get('corr_profiles', {}))}")
        logger.info(f"  Health profiles: {len(results.get('health_profiles', {}))}")
        logger.info(f"{'=' * 70}")

        return results

    @classmethod
    def run_incremental_analysis(
        cls,
        ic_df: pl.DataFrame,
        cs_df: pl.DataFrame = None,
        regime_df: pl.DataFrame = None,
    ) -> Dict:
        """增量运行Alpha Ecology分析。复用已有研究输出，避免每次全量重算。

        检查 storage/research/ 下已有的研究输出：
        - 如果 alpha_decay.parquet 存在，使用 AlphaDecayEngine.analyze_decay_incremental
        - 如果不存在，回退到 run_full_analysis

        Args:
            ic_df: 新的IC数据，包含 [date, feature, ic] 列
            cs_df: 横截面数据（可选）
            regime_df: regime数据（可选）

        Returns:
            分析结果字典
        """
        research_root = PathGuard.get_project_root() / cls._RESEARCH_DIR
        alpha_decay_path = research_root / "alpha_decay.parquet"

        # 检查是否已有衰减分析结果
        has_existing_decay = PathGuard.exists(alpha_decay_path)

        if ic_df.is_empty():
            logger.warning("EcologyResearch incremental: empty IC data, skipping analysis")
            return {}

        features = ic_df["feature"].unique().to_list()
        logger.info(f"\n{'=' * 70}")
        logger.info(f"Alpha Ecology Research (INCREMENTAL): {len(features)} features")
        logger.info(f"  Existing decay data: {'YES' if has_existing_decay else 'NO'}")
        logger.info(f"{'=' * 70}")

        results: Dict = {}

        # ================================================================
        # Step 1: Alpha Decay (增量)
        # ================================================================
        logger.info("\n[1/8] Alpha Decay Detection (incremental)...")
        try:
            from engines.alpha.alpha_decay import AlphaDecayEngine

            decay_df, decay_reports = AlphaDecayEngine.analyze_decay_incremental(
                ic_df, existing_decay_path=alpha_decay_path
            )
            results["decay_df"] = decay_df
            results["decay_reports"] = decay_reports

            n_healthy = sum(
                1 for r in decay_reports.values() if r.decay_level == "healthy"
            )
            n_dead = sum(
                1 for r in decay_reports.values() if r.decay_level == "dead"
            )
            logger.info(f"  Decay: {n_healthy} healthy, {n_dead} dead, "
                        f"{len(decay_reports) - n_healthy - n_dead} warning/decaying")
        except Exception as e:
            logger.warning(f"  Alpha Decay incremental failed: {e}")
            results["decay_df"] = pl.DataFrame()
            results["decay_reports"] = {}

        # ================================================================
        # Step 2-7: 其余分析步骤（复用已有结果或重算）
        # ================================================================

        # Step 2: Alpha Cluster
        logger.info("\n[2/8] Alpha Cluster Analysis...")
        alpha_cluster_path = research_root / "alpha_cluster.parquet"
        if PathGuard.exists(alpha_cluster_path):
            try:
                results["corr_df"] = PathGuard.read_parquet(alpha_cluster_path)
                # 从已有数据重建 feat_to_cluster 映射
                if "cluster_id" in results["corr_df"].columns and "feature" in results["corr_df"].columns:
                    feat_to_cluster = dict(
                        results["corr_df"].select("feature", "cluster_id").iter_rows()
                    )
                    results["feat_to_cluster"] = feat_to_cluster
                    results["cluster_reports"] = {}
                else:
                    results["cluster_reports"] = {}
                    results["feat_to_cluster"] = {}
                logger.info(f"  Cluster: loaded from existing data")
            except Exception as e:
                logger.warning(f"  Failed to load existing cluster data: {e}")
                results["corr_df"] = pl.DataFrame()
                results["cluster_reports"] = {}
                results["feat_to_cluster"] = {}
        else:
            try:
                from engines.alpha.alpha_cluster import AlphaClusterEngine

                corr_df, cluster_reports, feat_to_cluster = AlphaClusterEngine.analyze_clusters(
                    ic_df, corr_threshold=0.70
                )
                results["corr_df"] = corr_df
                results["cluster_reports"] = cluster_reports
                results["feat_to_cluster"] = feat_to_cluster
                logger.info(f"  Cluster: {len(cluster_reports)} clusters identified")
            except Exception as e:
                logger.warning(f"  Alpha Cluster failed: {e}")
                results["corr_df"] = pl.DataFrame()
                results["cluster_reports"] = {}
                results["feat_to_cluster"] = {}

        # Step 3: Style Classification
        logger.info("\n[3/8] Style Classification...")
        if cs_df is not None and not cs_df.is_empty():
            try:
                from engines.alpha.style_classifier import StyleClassifier

                style_df, style_profiles = StyleClassifier.classify_styles(ic_df, cs_df)
                results["style_df"] = style_df
                results["style_profiles"] = style_profiles
                logger.info(f"  Style: {len(style_profiles)} features classified")
            except Exception as e:
                logger.warning(f"  Style Classification failed: {e}")
                results["style_df"] = pl.DataFrame()
                results["style_profiles"] = {}
        else:
            logger.info("  Style: skipped (no cs_df provided)")
            results["style_df"] = pl.DataFrame()
            results["style_profiles"] = {}

        # Step 4: Regime Profile
        logger.info("\n[4/8] Regime Profile...")
        if regime_df is not None and not regime_df.is_empty():
            try:
                from engines.alpha.regime_profile import RegimeProfiler

                regime_perf_df, regime_profiles = RegimeProfiler.profile_regime_performance(
                    ic_df, regime_df
                )
                results["regime_perf_df"] = regime_perf_df
                results["regime_profiles"] = regime_profiles
                logger.info(f"  Regime: {len(regime_profiles)} features profiled")
            except Exception as e:
                logger.warning(f"  Regime Profile failed: {e}")
                results["regime_perf_df"] = pl.DataFrame()
                results["regime_profiles"] = {}
        else:
            logger.info("  Regime: skipped (no regime_df provided)")
            results["regime_perf_df"] = pl.DataFrame()
            results["regime_profiles"] = {}

        # Step 5: Alpha Behavior
        logger.info("\n[5/8] Alpha Behavior Analysis...")
        try:
            behavior_df, behavior_profiles = cls._analyze_behavior(ic_df)
            results["behavior_df"] = behavior_df
            results["behavior_profiles"] = behavior_profiles
            logger.info(f"  Behavior: {len(behavior_profiles)} features analyzed")
        except Exception as e:
            logger.warning(f"  Alpha Behavior failed: {e}")
            results["behavior_df"] = pl.DataFrame()
            results["behavior_profiles"] = {}

        # Step 6: Correlation Analysis
        logger.info("\n[6/8] Correlation Analysis...")
        try:
            from engines.correlation.correlation_engine import CorrelationEngine

            corr_analysis_df, corr_profiles = CorrelationEngine.analyze_correlations(ic_df)
            results["corr_analysis_df"] = corr_analysis_df
            results["corr_profiles"] = corr_profiles

            avg_independence = (
                sum(p.get("independence_score", 0.0) for p in corr_profiles.values())
                / max(len(corr_profiles), 1)
            )
            logger.info(f"  Correlation: avg independence = {avg_independence:.4f}")
        except Exception as e:
            logger.warning(f"  Correlation Analysis failed: {e}")
            results["corr_analysis_df"] = pl.DataFrame()
            results["corr_profiles"] = {}

        # Step 7: Health Monitor
        logger.info("\n[7/8] Health Monitor...")
        try:
            health_df, health_profiles = cls._compute_health(
                results.get("decay_reports", {}),
                results.get("corr_profiles", {}),
                results.get("behavior_profiles", {}),
            )
            results["health_df"] = health_df
            results["health_profiles"] = health_profiles

            n_healthy = sum(
                1 for p in health_profiles.values()
                if p.get("health_level") == "healthy"
            )
            logger.info(f"  Health: {n_healthy}/{len(health_profiles)} healthy")
        except Exception as e:
            logger.warning(f"  Health Monitor failed: {e}")
            results["health_df"] = pl.DataFrame()
            results["health_profiles"] = {}

        # Step 8: Alpha Registry (增量更新)
        logger.info("\n[8/8] Alpha Registry Update (incremental)...")
        try:
            from core.registry.alpha_registry import AlphaRegistry

            registry = AlphaRegistry.get_instance()
            # 构建新画像
            new_profiles = cls._build_new_profiles(results, features)
            updated = registry.update_profiles_incremental(new_profiles)
            registry.save()

            logger.info(f"  Registry: {updated} profiles updated incrementally, total {len(registry)}")
        except Exception as e:
            logger.warning(f"  Alpha Registry incremental failed: {e}")

        # Summary
        logger.info(f"\n{'=' * 70}")
        logger.info("Alpha Ecology Research (INCREMENTAL) Complete")
        logger.info(f"  Features analyzed: {len(features)}")
        logger.info(f"  Decay reports: {len(results.get('decay_reports', {}))}")
        logger.info(f"  Cluster reports: {len(results.get('cluster_reports', {}))}")
        logger.info(f"  Style profiles: {len(results.get('style_profiles', {}))}")
        logger.info(f"  Regime profiles: {len(results.get('regime_profiles', {}))}")
        logger.info(f"  Behavior profiles: {len(results.get('behavior_profiles', {}))}")
        logger.info(f"  Correlation profiles: {len(results.get('corr_profiles', {}))}")
        logger.info(f"  Health profiles: {len(results.get('health_profiles', {}))}")
        logger.info(f"{'=' * 70}")

        return results

    @classmethod
    def _build_new_profiles(cls, results: Dict, features: List[str]) -> Dict[str, Dict]:
        """从分析结果构建新画像字典，供增量更新使用。

        Args:
            results: 分析结果字典
            features: 特征列表

        Returns:
            {feature_name: profile_dict}
        """
        decay_reports = results.get("decay_reports", {})
        cluster_reports = results.get("cluster_reports", {})
        feat_to_cluster = results.get("feat_to_cluster", {})
        style_profiles = results.get("style_profiles", {})
        regime_profiles = results.get("regime_profiles", {})
        behavior_profiles = results.get("behavior_profiles", {})
        corr_profiles = results.get("corr_profiles", {})
        health_profiles = results.get("health_profiles", {})

        representative_features: set = set()
        for cluster_id, cluster_info in cluster_reports.items():
            if isinstance(cluster_info, dict):
                rep = cluster_info.get("representative_feature")
                if rep:
                    representative_features.add(rep)

        new_profiles: Dict[str, Dict] = {}
        for feat in features:
            decay = decay_reports.get(feat)
            style = style_profiles.get(feat, {})
            regime = regime_profiles.get(feat, {})
            behavior = behavior_profiles.get(feat, {})
            corr = corr_profiles.get(feat, {})
            health = health_profiles.get(feat, {})

            new_profiles[feat] = {
                "style": style.get("style", "unknown"),
                "style_confidence": style.get("confidence", 0.0),
                "cluster_id": feat_to_cluster.get(feat, -1),
                "is_representative": feat in representative_features,
                "health_score": health.get("composite_health", 0.0),
                "decay_level": health.get("decay_level", "unknown"),
                "behavior_type": behavior.get("behavior_type", "unknown"),
                "turnover": behavior.get("turnover", 0.0),
                "persistence": behavior.get("persistence", 0.0),
                "regime_profile": regime.get("regime_scores", {}),
                "best_regime": regime.get("best_regime", "unknown"),
                "worst_regime": regime.get("worst_regime", "unknown"),
                "independence_score": corr.get("independence_score", 0.5),
                "half_life_days": (
                    getattr(decay, "half_life_days", None)
                    if decay is not None
                    else None
                ),
            }

        return new_profiles

    @classmethod
    def save_research_outputs(cls, results: Dict) -> None:
        """保存研究输出到 storage/research/ (append-only with timestamp).

        每次保存创建带时间戳的子目录，同时更新latest符号链接/文件。
        研究历史禁止覆盖。
        """
        from datetime import datetime

        research_root = PathGuard.get_project_root() / cls._RESEARCH_DIR
        PathGuard.ensure_dir(research_root)

        # 创建子目录结构
        for subdir in cls._SUBDIRS:
            PathGuard.ensure_dir(research_root / subdir)

        # Append-only: 创建带时间戳的历史目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        history_dir = research_root / "history" / timestamp
        PathGuard.ensure_dir(history_dir)

        # 保存各分析结果 (同时保存到history和latest)
        save_map = {
            "alpha_decay": results.get("decay_df"),
            "alpha_cluster": results.get("corr_df"),
            "style_classification": results.get("style_df"),
            "regime_profile": results.get("regime_perf_df"),
            "alpha_behavior": results.get("behavior_df"),
            "alpha_correlation": results.get("corr_analysis_df"),
            "health_report": results.get("health_df"),
        }

        for name, df in save_map.items():
            if df is not None and isinstance(df, pl.DataFrame) and not df.is_empty():
                # Save to latest (for easy access)
                latest_path = research_root / f"{name}.parquet"
                PathGuard.write_parquet(df, latest_path)

                # Save to history (append-only, never overwritten)
                history_path = history_dir / f"{name}.parquet"
                PathGuard.write_parquet(df, history_path)

                logger.info(f"  Saved {name}.parquet ({len(df)} rows) [latest + history/{timestamp}]")
            else:
                logger.debug(f"  Skipped {name}.parquet (empty or missing)")

        # Save history metadata
        meta = {
            "timestamp": timestamp,
            "features_analyzed": len(results.get("decay_reports", {})),
            "n_clusters": len(results.get("cluster_reports", {})),
            "n_styles": len(results.get("style_profiles", {})),
            "n_healthy": sum(1 for p in results.get("health_profiles", {}).values() if p.get("health_level") == "healthy"),
        }
        meta_path = history_dir / "meta.json"
        import json
        PathGuard.write_bytes(meta_path, json.dumps(meta, indent=2, default=str).encode("utf-8"))

        logger.info(f"Research outputs saved to {research_root} (history: {timestamp})")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _analyze_behavior(
        cls,
        ic_df: pl.DataFrame,
    ) -> tuple:
        """分析Alpha行为类型。

        基于IC时间序列的特征，将alpha分为:
        - stable: IC稳定且持续为正
        - volatile: IC波动大
        - regime_dependent: IC在不同regime下表现差异大
        - fading: IC逐渐衰减
        - sporadic: IC偶尔有效

        Args:
            ic_df: [date, feature, ic]

        Returns:
            (behavior_df, behavior_profiles)
        """
        if ic_df.is_empty():
            return pl.DataFrame(), {}

        # 按feature分组计算行为指标
        behavior_df = ic_df.group_by("feature").agg([
            pl.col("ic").mean().alias("ic_mean"),
            pl.col("ic").std().alias("ic_std"),
            (pl.col("ic") > 0).mean().alias("hit_ratio"),
            pl.col("ic").abs().median().alias("ic_median_abs"),
            # IC稳定性: 最近1/3 vs 前1/3的IC均值比
            pl.col("ic").slice(0, pl.len() // 3).mean().alias("ic_early"),
            pl.col("ic").slice(-(pl.len() // 3), pl.len() // 3).mean().alias("ic_recent"),
            pl.col("date").n_unique().alias("n_days"),
        ])

        # 计算行为类型
        behavior_df = behavior_df.with_columns([
            # IC变异系数
            (pl.col("ic_std") / (pl.col("ic_mean").abs() + 1e-8)).alias("cv"),
            # IC衰减比
            ((pl.col("ic_recent") - pl.col("ic_early"))
             / (pl.col("ic_early").abs() + 1e-8)).alias("ic_decay_ratio"),
        ])

        # 分类行为
        behavior_df = behavior_df.with_columns(
            pl.when(
                (pl.col("hit_ratio") > 0.6) & (pl.col("cv") < 2.0)
            ).then(pl.lit("stable"))
            .when(
                pl.col("cv") > 3.0
            ).then(pl.lit("volatile"))
            .when(
                pl.col("ic_decay_ratio") < -0.3
            ).then(pl.lit("fading"))
            .when(
                (pl.col("hit_ratio") > 0.4) & (pl.col("hit_ratio") < 0.6)
            ).then(pl.lit("sporadic"))
            .otherwise(pl.lit("regime_dependent"))
            .alias("behavior_type")
        )

        # 计算turnover和persistence
        behavior_df = behavior_df.with_columns([
            # turnover: IC符号变化频率
            pl.lit(0.0).alias("turnover"),
            # persistence: IC自相关
            pl.lit(0.0).alias("persistence"),
        ])

        # 逐feature计算turnover和persistence
        behavior_profiles: Dict[str, Dict] = {}
        features = ic_df["feature"].unique().to_list()

        for feat in features:
            feat_ic = (
                ic_df.filter(pl.col("feature") == feat)
                .sort("date")
                .select("ic")
                .to_series()
                .to_numpy()
            )

            if len(feat_ic) < 10:
                behavior_profiles[feat] = {
                    "behavior_type": "sporadic",
                    "turnover": 0.0,
                    "persistence": 0.0,
                }
                continue

            # Turnover: IC符号变化频率
            import numpy as np
            signs = np.sign(feat_ic)
            sign_changes = np.sum(np.diff(signs) != 0)
            turnover = sign_changes / max(len(signs) - 1, 1)

            # Persistence: IC一阶自相关
            ic_clean = np.nan_to_num(feat_ic, nan=0.0)
            if len(ic_clean) > 2:
                ic_lag1 = ic_clean[:-1]
                ic_curr = ic_clean[1:]
                cov = np.mean((ic_lag1 - ic_lag1.mean()) * (ic_curr - ic_curr.mean()))
                var = np.var(ic_lag1)
                persistence = cov / (var + 1e-10)
                persistence = float(np.clip(persistence, -1.0, 1.0))
            else:
                persistence = 0.0

            # 获取behavior_type
            feat_row = behavior_df.filter(pl.col("feature") == feat)
            behavior_type = (
                feat_row["behavior_type"][0] if not feat_row.is_empty() else "sporadic"
            )

            behavior_profiles[feat] = {
                "behavior_type": behavior_type,
                "turnover": round(float(turnover), 4),
                "persistence": round(float(persistence), 4),
            }

        # 更新behavior_df中的turnover和persistence
        if behavior_profiles:
            profile_rows = [
                {
                    "feature": feat,
                    "turnover": p["turnover"],
                    "persistence": p["persistence"],
                }
                for feat, p in behavior_profiles.items()
            ]
            profile_df = pl.DataFrame(profile_rows)
            behavior_df = behavior_df.drop(["turnover", "persistence"]).join(
                profile_df, on="feature", how="left"
            )

        return behavior_df, behavior_profiles

    @classmethod
    def _compute_health(
        cls,
        decay_reports: Dict,
        corr_profiles: Dict,
        behavior_profiles: Dict,
    ) -> tuple:
        """综合健康评估。

        综合decay、correlation、behavior三个维度计算健康分。

        Args:
            decay_reports: AlphaDecayEngine输出
            corr_profiles: CorrelationEngine输出
            behavior_profiles: _analyze_behavior输出

        Returns:
            (health_df, health_profiles)
        """
        all_features = set()
        all_features.update(decay_reports.keys())
        all_features.update(corr_profiles.keys())
        all_features.update(behavior_profiles.keys())

        if not all_features:
            return pl.DataFrame(), {}

        rows = []
        health_profiles: Dict[str, Dict] = {}

        for feat in all_features:
            # Decay维度
            decay = decay_reports.get(feat)
            if decay is not None:
                health_score = getattr(decay, "health_score", 0.0)
                decay_level = getattr(decay, "decay_level", "dead")
                half_life = getattr(decay, "half_life_days", None)
            else:
                health_score = 0.0
                decay_level = "unknown"
                half_life = None

            # Correlation维度
            corr = corr_profiles.get(feat, {})
            independence_score = corr.get("independence_score", 0.5)

            # Behavior维度
            behavior = behavior_profiles.get(feat, {})
            behavior_type = behavior.get("behavior_type", "unknown")
            turnover = behavior.get("turnover", 0.5)
            persistence = behavior.get("persistence", 0.0)

            # 综合健康分
            composite_health = (
                0.50 * health_score
                + 0.30 * independence_score
                + 0.20 * (1.0 - turnover)
            )
            composite_health = min(max(composite_health, 0.0), 1.0)

            # 健康等级
            if composite_health >= 0.6:
                health_level = "healthy"
            elif composite_health >= 0.4:
                health_level = "warning"
            elif composite_health >= 0.2:
                health_level = "decaying"
            else:
                health_level = "dead"

            row = {
                "feature": feat,
                "composite_health": round(composite_health, 4),
                "decay_health": round(health_score, 4),
                "decay_level": decay_level,
                "independence_score": round(independence_score, 4),
                "behavior_type": behavior_type,
                "turnover": turnover,
                "persistence": persistence,
                "health_level": health_level,
                "half_life_days": half_life,
            }
            rows.append(row)
            health_profiles[feat] = {
                "composite_health": round(composite_health, 4),
                "health_level": health_level,
                "decay_level": decay_level,
                "independence_score": round(independence_score, 4),
                "behavior_type": behavior_type,
                "turnover": turnover,
                "persistence": persistence,
                "half_life_days": half_life,
            }

        health_df = pl.DataFrame(rows)
        return health_df, health_profiles

    @classmethod
    def _register_profiles(
        cls,
        registry,
        results: Dict,
        features: List[str],
    ) -> None:
        """将分析结果注册到AlphaRegistry。

        Args:
            registry: AlphaRegistry实例
            results: run_full_analysis的返回结果
            features: 特征列表
        """
        decay_reports = results.get("decay_reports", {})
        cluster_reports = results.get("cluster_reports", {})
        feat_to_cluster = results.get("feat_to_cluster", {})
        style_profiles = results.get("style_profiles", {})
        regime_profiles = results.get("regime_profiles", {})
        behavior_profiles = results.get("behavior_profiles", {})
        corr_profiles = results.get("corr_profiles", {})
        health_profiles = results.get("health_profiles", {})

        # 找出每个cluster的代表特征
        representative_features: set = set()
        for cluster_id, cluster_info in cluster_reports.items():
            if isinstance(cluster_info, dict):
                rep = cluster_info.get("representative_feature")
                if rep:
                    representative_features.add(rep)

        for feat in features:
            decay = decay_reports.get(feat)
            style = style_profiles.get(feat, {})
            regime = regime_profiles.get(feat, {})
            behavior = behavior_profiles.get(feat, {})
            corr = corr_profiles.get(feat, {})
            health = health_profiles.get(feat, {})

            profile = {
                "style": style.get("style", "unknown"),
                "style_confidence": style.get("confidence", 0.0),
                "cluster_id": feat_to_cluster.get(feat, -1),
                "is_representative": feat in representative_features,
                "health_score": health.get("composite_health", 0.0),
                "decay_level": health.get("decay_level", "unknown"),
                "behavior_type": behavior.get("behavior_type", "unknown"),
                "turnover": behavior.get("turnover", 0.0),
                "persistence": behavior.get("persistence", 0.0),
                "regime_profile": regime.get("regime_scores", {}),
                "best_regime": regime.get("best_regime", "unknown"),
                "worst_regime": regime.get("worst_regime", "unknown"),
                "independence_score": corr.get("independence_score", 0.5),
                "half_life_days": (
                    getattr(decay, "half_life_days", None)
                    if decay is not None
                    else None
                ),
            }

            registry.register_profile(feat, profile)
