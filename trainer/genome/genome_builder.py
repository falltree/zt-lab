"""
Genome Builder - ACOS 2.1-5 Genome Discovery Engine

从 Combo Event Registry + Market Context + Fitness + Semantics 构建 Genome Pool。

Pipeline:
  Combo Event Registry → Context Join → Fitness Evaluation → Genome Registration

Context 来源: Market Snapshot (theme, style, cap, regime)
Context Signature = f"{theme}_{style}_{cap}_{regime}"
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.genome.genome_registry import GenomeRegistry

logger = Logger.get_logger("genome_builder", "trainhub")


class GenomeBuilder:
    """ACOS 2.1-5 Genome Discovery Engine — 从Combo Event构建Genome Pool"""

    # Genome type mapping from combo event n_events
    _EVENT_TYPE_MAP = {2: "event", 3: "combo_event"}

    # Complexity mapping from n_events
    _COMPLEXITY_MAP = {1: 1, 2: 2, 3: 3}

    def __init__(self) -> None:
        self._registry = GenomeRegistry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        combo_registry_df: Optional[pl.DataFrame] = None,
        context_df: Optional[pl.DataFrame] = None,
    ) -> pl.DataFrame:
        """Full genome building pipeline.

        Flow: Combo Event Registry → Context Join → Fitness → Registration

        Args:
            combo_registry_df: Combo event registry DataFrame.
                If None, loaded from storage/events/combo/.
            context_df: Market context DataFrame with columns
                [date, theme, style, cap, regime].
                If None, loaded from Market Snapshot.

        Returns:
            DataFrame of all registered genomes after this build.
        """
        logger.info("=" * 60)
        logger.info("Genome Builder - ACOS 2.1-5")
        logger.info("=" * 60)

        # Load combo events
        if combo_registry_df is None:
            combo_registry_df = self._load_combo_registry()
        if combo_registry_df.is_empty():
            logger.warning("No combo events available for genome building")
            return self._registry.load()

        # Load market context
        if context_df is None:
            context_df = self._load_context()
        if context_df.is_empty():
            logger.warning("No market context available, using empty context")

        # Stage 1: Join combo events with market context
        genome_candidates = self._join_context(combo_registry_df, context_df)
        if genome_candidates.is_empty():
            logger.warning("No genome candidates after context join")
            return self._registry.load()

        # Stage 2: Compute fitness
        genome_candidates = self._compute_fitness(genome_candidates)

        # Stage 3: Register all candidates
        registered_ids = self._register_candidates(genome_candidates)

        logger.info(f"Genome Builder complete: {len(registered_ids)} new genomes registered")
        return self._registry.load()

    def build_incremental(self) -> pl.DataFrame:
        """Incremental build — only process new combo events.

        Compares existing genome combo_event_ids against the combo registry
        and only builds genomes for unregistered events.

        Returns:
            DataFrame of all registered genomes after incremental build.
        """
        logger.info("Genome Builder - Incremental Build")

        combo_registry_df = self._load_combo_registry()
        if combo_registry_df.is_empty():
            logger.info("No combo events to process")
            return self._registry.load()

        # Determine which combo events are already registered
        existing = self._registry.load()
        if not existing.is_empty() and "combo_event_id" in existing.columns:
            existing_ids = set(
                existing.select("combo_event_id").to_series().to_list()
            )
        else:
            existing_ids = set()

        # Filter to only new combo events
        if "combo_event_id" in combo_registry_df.columns:
            new_combos = combo_registry_df.filter(
                ~pl.col("combo_event_id").is_in(list(existing_ids))
            )
        else:
            new_combos = combo_registry_df

        if new_combos.is_empty():
            logger.info("No new combo events to build genomes from")
            return existing

        logger.info(f"Found {new_combos.height} new combo events to process")

        # Load context and proceed
        context_df = self._load_context()
        genome_candidates = self._join_context(new_combos, context_df)
        if genome_candidates.is_empty():
            return existing

        genome_candidates = self._compute_fitness(genome_candidates)
        self._register_candidates(genome_candidates)

        return self._registry.load()

    def stats(self) -> dict:
        """Return genome builder statistics.

        Returns:
            Dict with builder stats and registry stats.
        """
        registry_stats = self._registry.stats()

        combo_df = self._load_combo_registry()
        unregistered = 0
        if not combo_df.is_empty() and "combo_event_id" in combo_df.columns:
            existing = self._registry.load()
            if not existing.is_empty() and "combo_event_id" in existing.columns:
                existing_ids = set(
                    existing.select("combo_event_id").to_series().to_list()
                )
                unregistered = combo_df.filter(
                    ~pl.col("combo_event_id").is_in(list(existing_ids))
                ).height
            else:
                unregistered = combo_df.height

        registry_stats["unregistered_combo_events"] = unregistered
        return registry_stats

    # ------------------------------------------------------------------
    # Internal: Context Join
    # ------------------------------------------------------------------

    def _join_context(
        self, combo_registry_df: pl.DataFrame, context_df: pl.DataFrame
    ) -> pl.DataFrame:
        """Join combo events with market context.

        ACOS 2.1-5 核心逻辑：combo event是跨日期的统计汇总（IC/stability等），
        不绑定特定日期。因此context标注基于事件类型的regime偏好：

        - Compression: 在range/neutral市场中最有效（蓄积阶段）
        - Drift_up: 在risk_on/bull中最有效（动量启动）
        - Drift_down: 在risk_off/bear中最有效（动量下行）
        - Divergence_bull: 在bear/panic中最有效（底部反转信号）
        - Divergence_bear: 在bull/euphoria中最有效（顶部反转信号）
        - Synchronization: 在volatile/crisis中最有效（多因子共振突破）
        - Propagation: 在risk_on/bull中最有效（板块扩散）

        对于纯Layer1+2事件（无Critical/Propagation），标注为neutral。

        Args:
            combo_registry_df: Combo event registry.
            context_df: Market context with [date, theme, style, cap, regime].

        Returns:
            DataFrame with context columns appended.
        """
        # 事件类型 → regime偏好映射
        EVENT_REGIME_PREFERENCE = {
            "compression_setup": "range",
            "decel_bull": "bull",
            "decel_bear": "bear",
            "div_build_bull": "panic",
            "div_build_bear": "euphoria",
            "sync_bull": "volatile",
            "sync_bear": "volatile",
            "propagation_expanding": "bull",
            "propagation_leader": "bull",
            "propagation_follower": "bull",
        }

        # 事件类型 → theme偏好映射
        EVENT_THEME_PREFERENCE = {
            "compression_setup": "mixed",
            "decel_bull": "growth",
            "decel_bear": "defensive",
            "div_build_bull": "speculative",
            "div_build_bear": "defensive",
            "sync_bull": "mixed",
            "sync_bear": "defensive",
            "propagation_expanding": "tech",
            "propagation_leader": "tech",
            "propagation_follower": "tech",
        }

        # 从event_signature推导context
        regime_contexts = []
        theme_contexts = []
        style_contexts = []
        cap_contexts = []
        context_signatures = []

        for row in combo_registry_df.iter_rows(named=True):
            sig = row.get("event_signature", "")
            # 从签名中提取事件类型
            parts = sig.split("+") if sig else []
            regime = "range"  # 默认：震荡市
            theme = "mixed"
            style = "balanced"
            cap = "mid"

            for part in parts:
                part_lower = part.lower()
                # 检查是否包含Critical/Propagation事件关键词
                for event_key, pref_regime in EVENT_REGIME_PREFERENCE.items():
                    if event_key in part_lower:
                        regime = pref_regime
                        theme = EVENT_THEME_PREFERENCE.get(event_key, "mixed")
                        break

                # 检查因子类型推导style/cap
                if any(f in part_lower for f in ["vol", "mavol", "cci", "adtm"]):
                    style = "value"
                    cap = "mid"
                elif any(f in part_lower for f in ["ub", "dif", "macd", "j", "adx"]):
                    style = "growth"
                    cap = "small"
                elif any(f in part_lower for f in ["lb", "bb", "band_width"]):
                    style = "value"
                    cap = "large"

            regime_contexts.append(regime)
            theme_contexts.append(theme)
            style_contexts.append(style)
            cap_contexts.append(cap)
            context_signatures.append(f"{theme}_{style}_{cap}_{regime}")

        result = combo_registry_df.with_columns([
            pl.Series("context_signature", context_signatures),
            pl.Series("theme_context", theme_contexts),
            pl.Series("style_context", style_contexts),
            pl.Series("cap_context", cap_contexts),
            pl.Series("regime_context", regime_contexts),
        ])

        # 统计context分布
        regime_dist = result.group_by("regime_context").agg(pl.len().alias("count")).sort("count", descending=True)
        logger.info(f"Context assigned by event type: {combo_registry_df.height} events, regime distribution:")
        for row in regime_dist.iter_rows(named=True):
            logger.info(f"  {row['regime_context']}: {row['count']}")

        return result

    # ------------------------------------------------------------------
    # Internal: Fitness Computation
    # ------------------------------------------------------------------

    def _compute_fitness(self, genome_df: pl.DataFrame) -> pl.DataFrame:
        """Compute fitness scores for genome candidates.

        Fitness is derived from the combo event's existing metrics:
          fitness = 0.35*|IC| + 0.25*stability + 0.20*support_norm + 0.20*lift_norm

        If 'fitness' already exists in the DataFrame, it is preserved.

        Args:
            genome_df: DataFrame with combo event columns.

        Returns:
            DataFrame with 'fitness_score' column added/updated.
        """
        if "fitness" in genome_df.columns:
            # Use existing fitness from combo event engine
            genome_df = genome_df.with_columns(
                pl.col("fitness").alias("fitness_score")
            )
        else:
            # Compute from available metrics
            ic_col = pl.col("ic") if "ic" in genome_df.columns else pl.lit(0.0)
            stab_col = pl.col("stability") if "stability" in genome_df.columns else pl.lit(0.0)
            support_col = pl.col("support") if "support" in genome_df.columns else pl.lit(0)
            lift_col = pl.col("lift") if "lift" in genome_df.columns else pl.lit(0.0)

            genome_df = genome_df.with_columns(
                (
                    0.35 * ic_col.abs()
                    + 0.25 * stab_col
                    + 0.20 * pl.min_horizontal([support_col.cast(pl.Float64) / 500.0, pl.lit(1.0)])
                    + 0.20 * pl.min_horizontal([lift_col / 2.0, pl.lit(1.0)])
                ).alias("fitness_score")
            )

        return genome_df

    # ------------------------------------------------------------------
    # Internal: Registration
    # ------------------------------------------------------------------

    def _register_candidates(self, genome_df: pl.DataFrame) -> list[str]:
        """Register all genome candidates into the GenomeRegistry.

        Args:
            genome_df: DataFrame with genome candidate data.

        Returns:
            List of registered genome_ids.
        """
        registered_ids: list[str] = []

        for row in genome_df.iter_rows(named=True):
            n_events = row.get("n_events", 2)
            if isinstance(n_events, int):
                genome_type = self._EVENT_TYPE_MAP.get(n_events, "event")
                complexity = self._COMPLEXITY_MAP.get(n_events, 2)
            else:
                genome_type = "event"
                complexity = 2

            # Build expression from event_signature
            expression = str(row.get("event_signature", ""))

            # Source factor from event_signature (first component)
            sig = row.get("event_signature", "")
            source_factor = sig.split("+")[0].split("_")[0] if sig else ""

            genome_data = {
                "source_factor": source_factor,
                "genome_type": genome_type,
                "expression": expression,
                "complexity": complexity,
                "fitness_score": float(row.get("fitness_score", 0.0)),
                "status": "active",
                "generation": 0,
                "parent_genome": "",
                "species_id": "",
                "combo_event_id": str(row.get("combo_event_id", "")),
                "context_signature": str(row.get("context_signature", "")),
                "theme_context": str(row.get("theme_context", "")),
                "style_context": str(row.get("style_context", "")),
                "cap_context": str(row.get("cap_context", "")),
                "regime_context": str(row.get("regime_context", "")),
                "semantic_label": str(row.get("semantic_label", "")),
                "semantic_description": str(row.get("semantic_description", "")),
                "survival_score": 0.0,
                "performance_score": 0.0,
            }

            gid = self._registry.register(genome_data)
            registered_ids.append(gid)

        logger.info(f"Registered {len(registered_ids)} genome candidates")
        return registered_ids

    # ------------------------------------------------------------------
    # Internal: Data Loading
    # ------------------------------------------------------------------

    def _load_combo_registry(self) -> pl.DataFrame:
        """Load combo event registry from storage."""
        path = PathGuard.get_events_path("combo", "combo_events.parquet")
        if PathGuard.exists(path):
            df = PathGuard.read_parquet(path)
            logger.info(f"Loaded {df.height} combo events from {path}")
            return df
        logger.warning(f"Combo event registry not found at {path}")
        return pl.DataFrame()

    def _load_context(self) -> pl.DataFrame:
        """Load market context from Market Snapshot + Reality Library.

        合并两个数据源:
          - market_snapshot_history.parquet: theme/style/cap (基于行业/概念/风格强度)
          - reality_library.parquet: regime (基于市场指标判断的bull/bear/range/panic/euphoria)

        Returns a DataFrame with columns [date, theme, style, cap, regime].
        """
        # 加载 market_snapshot_history (实际路径，无多余子目录)
        snapshot_path = (
            PathGuard.get_project_root()
            / "storage"
            / "market"
            / "market_snapshot_history.parquet"
        )

        # 加载 reality_library (regime来源)
        reality_path = (
            PathGuard.get_project_root()
            / "storage"
            / "reality"
            / "slices"
            / "reality_library.parquet"
        )

        context_parts = []

        # 从 market_snapshot_history 提取 theme/style/cap
        if PathGuard.exists(snapshot_path):
            snap = PathGuard.read_parquet(snapshot_path)
            logger.info(f"Loaded market snapshot: {snap.height} rows")

            # theme: 从行业/概念强度推导
            theme_expr = pl.lit("mixed")
            if "tech_strength" in snap.columns:
                theme_expr = (
                    pl.when(pl.col("tech_strength") > 0.6)
                    .then(pl.lit("tech"))
                    .when(pl.col("speculative_strength") > 0.6)
                    .then(pl.lit("speculative"))
                    .when(pl.col("defensive_strength") > 0.6)
                    .then(pl.lit("defensive"))
                    .when(pl.col("cyclical_strength") > 0.6)
                    .then(pl.lit("cyclical"))
                    .when(pl.col("financial_strength") > 0.6)
                    .then(pl.lit("financial"))
                    .otherwise(pl.lit("mixed"))
                )

            # style: 从市值/成长价值强度推导
            style_expr = pl.lit("balanced")
            if "growth_strength" in snap.columns and "value_strength" in snap.columns:
                style_expr = (
                    pl.when(pl.col("growth_strength") > pl.col("value_strength") * 1.3)
                    .then(pl.lit("growth"))
                    .when(pl.col("value_strength") > pl.col("growth_strength") * 1.3)
                    .then(pl.lit("value"))
                    .otherwise(pl.lit("balanced"))
                )

            # cap: 从市值强度推导
            cap_expr = pl.lit("mid")
            if "microcap_strength" in snap.columns and "smallcap_strength" in snap.columns:
                cap_expr = (
                    pl.when(pl.col("microcap_strength") > 0.6)
                    .then(pl.lit("micro"))
                    .when(pl.col("smallcap_strength") > 0.6)
                    .then(pl.lit("small"))
                    .when(pl.col("largecap_strength") > 0.6)
                    .then(pl.lit("large"))
                    .otherwise(pl.lit("mid"))
                )

            snap_context = snap.select([
                pl.col("date"),
                theme_expr.alias("theme"),
                style_expr.alias("style"),
                cap_expr.alias("cap"),
            ])
            context_parts.append(snap_context)
        else:
            logger.warning(f"Market snapshot not found at {snapshot_path}")

        # 从 reality_library 提取 regime
        if PathGuard.exists(reality_path):
            reality = PathGuard.read_parquet(reality_path)
            logger.info(f"Loaded reality library: {reality.height} rows")
            if "regime" in reality.columns and "date" in reality.columns:
                regime_df = reality.select(["date", "regime"])
                context_parts.append(regime_df)
        else:
            logger.warning(f"Reality library not found at {reality_path}")

        # 合并数据源
        if not context_parts:
            logger.warning("No context data available")
            return pl.DataFrame()

        # 逐个join到一起
        merged = context_parts[0]
        for part in context_parts[1:]:
            merged = merged.join(part, on="date", how="outer_coalesce")

        # 确保所有列存在
        for col, default in [("theme", "unknown"), ("style", "unknown"), ("cap", "unknown"), ("regime", "unknown")]:
            if col not in merged.columns:
                merged = merged.with_columns(pl.lit(default).alias(col))
            else:
                merged = merged.with_columns(pl.col(col).fill_null(default))

        logger.info(
            f"Market context ready: {merged.height} rows, "
            f"regime dist: {merged.group_by('regime').agg(pl.len().alias('c')).sort('c', descending=True).to_dict(as_series=False)}"
        )
        return merged
