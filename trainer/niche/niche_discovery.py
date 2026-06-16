"""Niche Discovery - ACOS 2.1-7 生态位发现引擎。

从 Species × MarketSnapshot 组合中发现生态位。
Niche = Regime + Theme + Style + Special (Niche Signature)

核心思想: 万能Alpha不存在，Alpha优秀与否必须结合环境。
生态位发现将 Market Snapshot 翻译为 Niche Signature，
再将 Species 匹配到对应生态位中，输出 Niche Map (5~15个生态位)。
"""
import json
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("niche_discovery", "trainhub")

# ---------------------------------------------------------------------------
# Niche Schema (ACOS 2.1-7)
# ---------------------------------------------------------------------------
NICHE_SCHEMA = {
    "niche_id": pl.Utf8,
    "niche_name": pl.Utf8,
    "niche_signature": pl.Utf8,  # "Regime|Theme|Style|Special"
    "species_ids": pl.Utf8,
    "regime": pl.Utf8,
    "theme": pl.Utf8,
    "style": pl.Utf8,
    "special": pl.Utf8,  # special flags
    "avg_score": pl.Float64,
    "n_species": pl.Int32,
    "active": pl.Boolean,
}

# ---------------------------------------------------------------------------
# Discovery thresholds
# ---------------------------------------------------------------------------
_MIN_SPECIES_PER_NICHE = 1
_MAX_NICHES = 15
_MIN_NICHES = 5
_FITNESS_QUANTILE_THRESHOLD = 0.3
_NICHE_PERFORMANCE_THRESHOLD = 0.3  # minimum niche_performance to match

# ---------------------------------------------------------------------------
# Strategy-Regime Affinity (ACOS 2.1-7)
# ---------------------------------------------------------------------------
STRATEGY_REGIME_AFFINITY = {
    "Guardian": {"bear", "panic", "range"},
    "Hunter": {"bull", "euphoria"},
    "Citizen": {"range", "bear", "bull"},
    "Explorer": {"bull", "euphoria", "range"},
}


class NicheDiscovery:
    """ACOS 2.1-7 生态位发现引擎。

    从 Species × MarketSnapshot 组合中发现生态位。
    Niche = Regime + Theme + Style + Special (Niche Signature)
    每个生态位描述一种"市场环境 → 适合物种"的映射关系。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def discover(
        cls,
        species_df: Optional[pl.DataFrame] = None,
        reality_library: Optional[pl.DataFrame] = None,
    ) -> pl.DataFrame:
        """发现生态位。

        基于 Species 的 niche_performance 在不同市场环境(regime/theme/style/special)下的表现，
        将 Species 聚类到生态位中。每个生态位用 Niche Signature 标识。

        Args:
            species_df: Species Registry DataFrame。
                必须包含 species_id, fitness, strategy_type 列。
                可选包含 niche_distribution (JSON) 列。
                如果不传则从文件加载。
            reality_library: Reality Slice Library DataFrame。
                必须包含 date, regime, theme, style, special_flags 列。
                如果不传则从文件加载。

        Returns:
            生态位注册表 DataFrame，Schema: NICHE_SCHEMA
        """
        logger.info("Discovering niches (ACOS 2.1-7) ...")

        if species_df is None:
            species_df = cls._load_species_registry()
        if reality_library is None:
            reality_library = cls._load_reality_library()

        if species_df is None or species_df.is_empty():
            logger.warning("Species registry is empty, cannot discover niches")
            return cls._empty_registry()

        if reality_library is None or reality_library.is_empty():
            logger.warning("Reality library is empty, cannot discover niches")
            return cls._empty_registry()

        # Step 1: Extract unique environment combinations from reality library
        env_combos = cls._extract_environment_combos(reality_library)
        logger.info(f"Found {env_combos.height} unique environment combinations")

        # Step 2: Build Niche Signature for each combination
        env_combos = env_combos.with_columns(
            pl.struct(["regime", "theme", "style", "special"])
            .map_elements(
                lambda row: cls.build_niche_signature(
                    row["regime"], row["theme"], row["style"], row["special"]
                ),
                return_dtype=pl.Utf8,
            )
            .alias("niche_signature")
        )

        # Step 3: Match Species to Niches using niche_performance or affinity
        niches = cls.match_species_to_niche(species_df, env_combos)

        if niches.is_empty():
            logger.warning("No niches discovered")
            return cls._empty_registry()

        # Step 4: Consolidate to 5-15 niches
        niches = cls._consolidate_niches(niches)

        # Step 5: Assign IDs and names
        niches = cls._assign_ids_and_names(niches)

        # Step 6: Compute aggregate fitness per niche
        niches = cls._compute_niche_fitness(niches, species_df)

        logger.info(f"Discovered {niches.height} niches")
        return niches

    @classmethod
    def build_niche_signature(
        cls,
        regime: str,
        theme: str,
        style: str,
        special: str,
    ) -> str:
        """构建 Niche Signature 字符串。

        格式: "Regime|Theme|Style|Special"
        示例: "Bull|Technology|Microcap|Theme_Mania"

        Args:
            regime: 市场状态 (bull/bear/range/panic/euphoria)
            theme: 主题 (single_dominant/dual_dominant/...)
            style: 风格 (growth/value/microcap/dividend/neutral)
            special: 特殊标记，逗号分隔。为空时使用 "None"

        Returns:
            Niche Signature 字符串
        """
        # Clean up special: if empty or whitespace, use "None"
        cleaned_special = special.strip() if special else ""
        if not cleaned_special:
            cleaned_special = "None"
        else:
            # Replace commas with underscores, spaces with underscores
            cleaned_special = cleaned_special.replace(",", "_").replace(" ", "")

        # Capitalize components for signature
        sig_regime = regime.strip().capitalize() if regime else "Unknown"
        sig_theme = theme.strip().capitalize() if theme else "Mixed"
        sig_style = style.strip().capitalize() if style else "Neutral"

        return f"{sig_regime}|{sig_theme}|{sig_style}|{cleaned_special}"

    @classmethod
    def match_species_to_niche(
        cls,
        species_df: pl.DataFrame,
        env_combos: pl.DataFrame,
    ) -> pl.DataFrame:
        """将 Species 匹配到生态位。

        优先使用 Species 的 niche_distribution (JSON) 查找 niche_performance，
        如果没有 niche_distribution 则回退到 strategy-regime affinity。

        Args:
            species_df: Species Registry，必须包含 species_id, fitness, strategy_type 列。
                可选包含 niche_distribution (JSON) 列。
            env_combos: 环境组合 DataFrame，必须包含 regime, theme, style, special,
                niche_signature, frequency 列。

        Returns:
            生态位 DataFrame: regime, theme, style, special, niche_signature,
            species_ids, n_species, frequency
        """
        if "strategy_type" not in species_df.columns:
            logger.warning("Species registry missing 'strategy_type' column, using all species equally")
            species_df = species_df.with_columns(pl.lit("general").alias("strategy_type"))

        # Pre-parse niche_distribution from species if available
        species_niche_perf = cls._parse_species_niche_distributions(species_df)

        rows = []
        for row in env_combos.iter_rows(named=True):
            regime = row["regime"]
            theme = row["theme"]
            style = row["style"]
            special = row["special"]
            niche_signature = row["niche_signature"]
            frequency = row["frequency"]

            matched_species = cls._find_matching_species(
                species_df, species_niche_perf, regime, niche_signature
            )

            if matched_species.is_empty():
                continue

            # Select top species by performance_score (fallback to survival_score)
            sort_col = "performance_score" if "performance_score" in matched_species.columns else "survival_score"
            top_n = min(5, matched_species.height)
            top_species = matched_species.sort(sort_col, descending=True).head(top_n)

            species_ids = ",".join(top_species["species_id"].to_list())

            rows.append({
                "regime": regime,
                "theme": theme,
                "style": style,
                "special": special,
                "niche_signature": niche_signature,
                "frequency": frequency,
                "species_ids": species_ids,
                "n_species": top_species.height,
            })

        if not rows:
            return pl.DataFrame()

        return pl.DataFrame(rows)

    @classmethod
    def save_registry(cls, registry_df: pl.DataFrame) -> None:
        """保存生态位注册表。

        Args:
            registry_df: 生态位注册表 DataFrame。
        """
        path = PathGuard.get_niche_path("niche_registry.parquet")
        PathGuard.write_parquet(registry_df, path)
        logger.info(f"Niche registry saved: {registry_df.height} niches -> {path}")

    @classmethod
    def load_registry(cls) -> pl.DataFrame:
        """加载生态位注册表。

        Returns:
            生态位注册表 DataFrame，文件不存在时返回空 DataFrame。
        """
        path = PathGuard.get_niche_path("niche_registry.parquet")
        if not PathGuard.exists(path):
            return cls._empty_registry()
        return PathGuard.read_parquet(path)

    @classmethod
    def stats(cls) -> dict:
        """返回生态位统计信息。

        Returns:
            包含生态位数量、活跃数、环境分布、signature分布等统计字典。
        """
        registry = cls.load_registry()
        if registry.is_empty():
            return {
                "total_niches": 0,
                "active_niches": 0,
                "regime_distribution": {},
                "signature_distribution": {},
                "avg_fitness": 0.0,
                "avg_species_per_niche": 0.0,
            }

        active = registry.filter(pl.col("active"))
        regime_dist = (
            registry.group_by("regime")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )

        # Signature distribution
        sig_dist = {}
        if "niche_signature" in registry.columns:
            sig_data = (
                registry.group_by("niche_signature")
                .agg(pl.len().alias("count"))
                .to_dict(as_series=False)
            )
            sig_dist = dict(
                zip(sig_data.get("niche_signature", []), sig_data.get("count", []))
            )

        return {
            "total_niches": registry.height,
            "active_niches": active.height,
            "regime_distribution": dict(
                zip(regime_dist.get("regime", []), regime_dist.get("count", []))
            ),
            "signature_distribution": sig_dist,
            "avg_fitness": float(registry["avg_score"].mean()) if "avg_score" in registry.columns else 0.0,
            "avg_species_per_niche": float(registry["n_species"].mean()) if "n_species" in registry.columns else 0.0,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _empty_registry(cls) -> pl.DataFrame:
        """返回空生态位注册表。"""
        return pl.DataFrame(schema=NICHE_SCHEMA)

    @classmethod
    def _load_species_registry(cls) -> Optional[pl.DataFrame]:
        """从文件加载 Species Registry。"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Species registry not found: {path}")
            return None
        return PathGuard.read_parquet(path)

    @classmethod
    def _load_reality_library(cls) -> Optional[pl.DataFrame]:
        """从文件加载 Reality Slice Library。"""
        path = PathGuard.get_reality_slice_path("reality_library.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Reality library not found: {path}")
            return None
        return PathGuard.read_parquet(path)

    @classmethod
    def _extract_environment_combos(cls, reality_library: pl.DataFrame) -> pl.DataFrame:
        """从 Reality Library 中提取唯一的环境组合。

        Args:
            reality_library: 必须包含 date, regime, theme, style, special_flags 列。

        Returns:
            唯一环境组合 DataFrame: regime, theme, style, special, frequency
        """
        # Normalize special_flags column name to "special"
        if "special_flags" in reality_library.columns and "special" not in reality_library.columns:
            reality_library = reality_library.rename({"special_flags": "special"})

        # Ensure "special" column exists
        if "special" not in reality_library.columns:
            reality_library = reality_library.with_columns(pl.lit("").alias("special"))

        # Clean up special: empty string if null
        reality_library = reality_library.with_columns(
            pl.col("special").fill_null("").alias("special")
        )

        combos = (
            reality_library
            .group_by(["regime", "theme", "style", "special"])
            .agg(pl.len().alias("frequency"))
            .sort("frequency", descending=True)
        )
        return combos

    @classmethod
    def _parse_species_niche_distributions(
        cls, species_df: pl.DataFrame
    ) -> dict[str, dict[str, float]]:
        """解析 Species 的 niche_distribution JSON 列。

        niche_distribution 格式: {"Bull|Technology|Microcap|None": 0.8, ...}
        值为 niche_performance (0~1)。

        Args:
            species_df: Species Registry。

        Returns:
            {species_id: {niche_signature: performance}} 映射
        """
        result: dict[str, dict[str, float]] = {}

        if "niche_distribution" not in species_df.columns:
            return result

        for row in species_df.iter_rows(named=True):
            species_id = row["species_id"]
            raw = row.get("niche_distribution", "")
            if not raw or not isinstance(raw, str):
                result[species_id] = {}
                continue
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    result[species_id] = {
                        k: float(v) for k, v in parsed.items() if isinstance(v, (int, float))
                    }
                else:
                    result[species_id] = {}
            except (json.JSONDecodeError, TypeError):
                result[species_id] = {}

        return result

    @classmethod
    def _find_matching_species(
        cls,
        species_df: pl.DataFrame,
        species_niche_perf: dict[str, dict[str, float]],
        regime: str,
        niche_signature: str,
    ) -> pl.DataFrame:
        """根据 niche_performance 或 strategy-regime affinity 匹配物种。

        优先使用 species_niche_perf 查找该 niche_signature 下的高表现物种，
        如果没有 niche_distribution 数据则回退到 strategy-regime affinity。

        Args:
            species_df: Species Registry。
            species_niche_perf: {species_id: {niche_signature: performance}} 映射。
            regime: 市场状态。
            niche_signature: 生态位签名。

        Returns:
            匹配的物种 DataFrame。
        """
        # Try niche_performance-based matching first
        if species_niche_perf:
            matched_ids = []
            for sid, perf_map in species_niche_perf.items():
                perf = perf_map.get(niche_signature, 0.0)
                if perf >= _NICHE_PERFORMANCE_THRESHOLD:
                    matched_ids.append(sid)

            if matched_ids:
                matched = species_df.filter(pl.col("species_id").is_in(matched_ids))
                if not matched.is_empty():
                    logger.debug(
                        f"Niche '{niche_signature}': matched {matched.height} species "
                        f"via niche_performance"
                    )
                    return matched

        # Fallback: strategy-regime affinity
        matched_dfs = []
        for strategy, regimes in STRATEGY_REGIME_AFFINITY.items():
            if regime in regimes:
                matched = species_df.filter(
                    pl.col("strategy_type").str.to_lowercase() == strategy.lower()
                )
                if not matched.is_empty():
                    matched_dfs.append(matched)

        if matched_dfs:
            result = pl.concat(matched_dfs).unique(subset=["species_id"])
            logger.debug(
                f"Niche '{niche_signature}': matched {result.height} species "
                f"via strategy-regime affinity"
            )
            return result

        # Final fallback: return all species sorted by performance_score
        sort_col = "performance_score" if "performance_score" in species_df.columns else "survival_score"
        return species_df.sort(sort_col, descending=True)

    @classmethod
    def _consolidate_niches(cls, niches: pl.DataFrame) -> pl.DataFrame:
        """合并相似的生态位，控制在 5~15 个。

        如果生态位数量超过上限，按频率保留最常出现的。
        如果不足下限，也保留（不强制填充）。

        Args:
            niches: 生态位 DataFrame。

        Returns:
            合并后的生态位 DataFrame。
        """
        if niches.height <= _MAX_NICHES:
            return niches

        # Keep top niches by frequency (how often the environment occurs)
        niches = niches.sort("frequency", descending=True).head(_MAX_NICHES)
        logger.info(f"Consolidated niches to {niches.height} (max={_MAX_NICHES})")
        return niches

    @classmethod
    def _assign_ids_and_names(cls, niches: pl.DataFrame) -> pl.DataFrame:
        """为生态位分配 ID 和名称。

        名称基于 Niche Signature 组件，格式: Regime_Theme_Style_Special
        例如: Bull_Technology_Microcap_ThemeMania

        Args:
            niches: 生态位 DataFrame，必须包含 regime, theme, style, special 列。

        Returns:
            添加了 niche_id 和 niche_name 列的 DataFrame。
        """
        niche_ids = []
        niche_names = []

        for i in range(niches.height):
            niche_id = f"N_{i + 1:03d}"
            niche_ids.append(niche_id)

            row = niches.row(i, named=True)
            regime = row.get("regime", "unknown")
            theme = row.get("theme", "mixed")
            style = row.get("style", "neutral")
            special = row.get("special", "")

            # Build name from signature components
            regime_part = regime.capitalize()
            theme_part = theme.capitalize()
            style_part = style.capitalize()
            special_part = special.replace(",", "").replace(" ", "").capitalize() if special else ""

            if special_part:
                name = f"{regime_part}_{theme_part}_{style_part}_{special_part}"
            else:
                name = f"{regime_part}_{theme_part}_{style_part}"
            niche_names.append(name)

        return niches.with_columns([
            pl.Series("niche_id", niche_ids),
            pl.Series("niche_name", niche_names),
        ])

    @classmethod
    def _compute_niche_fitness(
        cls,
        niches: pl.DataFrame,
        species_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """计算每个生态位的聚合 fitness。

        生态位 fitness = 其包含物种的平均 fitness。

        Args:
            niches: 生态位 DataFrame，必须包含 species_ids 列。
            species_df: Species Registry，必须包含 species_id, fitness 列。

        Returns:
            添加了 fitness 和 active 列的 DataFrame，符合 NICHE_SCHEMA。
        """
        fitness_values = []

        for row in niches.iter_rows(named=True):
            species_ids_str = row.get("species_ids", "")
            if not species_ids_str:
                fitness_values.append(0.0)
                continue

            ids = [s.strip() for s in species_ids_str.split(",") if s.strip()]
            matched = species_df.filter(pl.col("species_id").is_in(ids))

            if matched.is_empty():
                fitness_values.append(0.0)
            else:
                score_col = "performance_score" if "performance_score" in matched.columns else "survival_score"
                fitness_values.append(float(matched[score_col].mean()))

        # Determine active status: fitness above threshold
        fitness_series = pl.Series("avg_score", fitness_values)
        if fitness_series.len() > 0:
            threshold = float(fitness_series.quantile(_FITNESS_QUANTILE_THRESHOLD))
        else:
            threshold = 0.0

        active_series = fitness_series > threshold

        result = niches.with_columns([
            fitness_series,
            active_series.alias("active"),
        ])

        # Drop frequency column if present (internal use only)
        if "frequency" in result.columns:
            result = result.drop("frequency")

        # Ensure all schema columns exist with correct types
        for col, dtype in NICHE_SCHEMA.items():
            if col not in result.columns:
                if dtype == pl.Utf8:
                    result = result.with_columns(pl.lit("").alias(col))
                elif dtype == pl.Float64:
                    result = result.with_columns(pl.lit(0.0).alias(col))
                elif dtype == pl.Int32:
                    result = result.with_columns(pl.lit(0).cast(pl.Int32).alias(col))
                elif dtype == pl.Boolean:
                    result = result.with_columns(pl.lit(True).alias(col))

        # Select only schema columns in order
        result = result.select([col for col in NICHE_SCHEMA.keys() if col in result.columns])

        return result
