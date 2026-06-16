"""Niche Monitor - ACOS 2.1-7 生态位监控。

监控生态位健康状态，查询当前市场环境适合的物种。

Niche = Regime + Theme + Style + Special
通过 RealitySliceEngine 获取当前切片，再按 niche_signature 匹配生态位。

数据源: storage/niche/niche_registry.parquet, storage/reality/slices/reality_library.parquet
"""
import polars as pl
from typing import Optional

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.reality.reality_slice_engine import RealitySliceEngine
from trainer.niche.niche_registry import NicheRegistry, NICHE_SCHEMA

logger = Logger.get_logger("niche_monitor", "trainhub")


class NicheMonitor:
    """ACOS 2.1-7 生态位监控。

    监控生态位健康状态，查询当前市场环境适合的物种。
    Niche = Regime + Theme + Style + Special，通过 niche_signature 精确匹配。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def query_current_market(cls, date_str: Optional[str] = None) -> dict:
        """查询当前市场环境匹配的生态位和物种。

        通过 RealitySliceEngine 获取当前 Reality Slice，
        构建 niche_signature 并在注册表中查找匹配的生态位。

        Args:
            date_str: 日期字符串 (YYYY-MM-DD 或 YYYYMMDD)。不传则使用最新的 Reality Slice。

        Returns:
            {
                "niche_signature": str,       # 当前市场签名
                "regime": str,                # 当前 Regime
                "theme": str,                 # 当前 Theme
                "style": str,                 # 当前 Style
                "special": str,               # 当前 Special Flags
                "matched_niches": list[dict], # 匹配的生态位列表
                "matched_species": list[str], # 所有匹配生态位中的物种 ID（去重）
            }
        """
        # Get current reality slice
        slice_info = cls._get_current_slice(date_str)

        if not slice_info:
            logger.warning("Cannot determine current market environment")
            return {
                "niche_signature": "",
                "regime": "",
                "theme": "",
                "style": "",
                "special": "",
                "matched_niches": [],
                "matched_species": [],
            }

        regime = slice_info.get("regime", "range")
        theme = slice_info.get("theme", "mixed")
        style = slice_info.get("style", "neutral")
        special = slice_info.get("special_flags", "")

        niche_signature = cls._build_signature(regime, theme, style, special)

        logger.info(
            f"Current environment: regime={regime}, theme={theme}, "
            f"style={style}, special={special}, signature={niche_signature}"
        )

        # Find matching niches by signature
        matched_df = NicheRegistry.get_by_signature(niche_signature)

        # If no exact signature match, try regime-only fallback
        if matched_df.is_empty():
            logger.info(f"No exact signature match for {niche_signature}, falling back to regime={regime}")
            matched_df = NicheRegistry.get_by_regime(regime)
            matched_df = matched_df.filter(pl.col("active"))

        # Build result
        matched_niches = []
        matched_species = []

        if not matched_df.is_empty():
            matched_df = matched_df.sort("fitness", descending=True)
            for row in matched_df.iter_rows(named=True):
                niche_dict = {
                    "niche_id": row.get("niche_id", ""),
                    "niche_name": row.get("niche_name", ""),
                    "niche_signature": row.get("niche_signature", ""),
                    "species_ids": row.get("species_ids", ""),
                    "fitness": row.get("fitness", 0.0),
                    "n_species": row.get("n_species", 0),
                }
                matched_niches.append(niche_dict)

                # Collect species IDs
                sids = row.get("species_ids", "")
                if sids:
                    for sid in sids.split(","):
                        sid = sid.strip()
                        if sid and sid not in matched_species:
                            matched_species.append(sid)

        logger.info(
            f"Market query result: {len(matched_niches)} niches, "
            f"{len(matched_species)} unique species"
        )

        return {
            "niche_signature": niche_signature,
            "regime": regime,
            "theme": theme,
            "style": style,
            "special": special,
            "matched_niches": matched_niches,
            "matched_species": matched_species,
        }

    @classmethod
    def get_niche_for_date(cls, date_str: str) -> dict:
        """获取指定日期的生态位信息。

        Args:
            date_str: 日期字符串 (YYYY-MM-DD 或 YYYYMMDD)。

        Returns:
            与 query_current_market 相同格式的字典。
        """
        return cls.query_current_market(date_str=date_str)

    @classmethod
    def health_check(cls) -> dict:
        """检查所有生态位的健康状态。

        Returns:
            包含健康状态摘要的字典。
        """
        registry = cls._load_registry()

        if registry.is_empty():
            return {
                "status": "empty",
                "total_niches": 0,
                "active_niches": 0,
                "issues": ["No niches registered"],
            }

        active = registry.filter(pl.col("active"))
        issues = []

        # Check 1: Minimum active niches
        if active.height < 5:
            issues.append(f"Too few active niches: {active.height} (minimum 5)")

        # Check 2: Fitness degradation
        if "fitness" in active.columns and active.height > 0:
            avg_fitness = float(active["fitness"].mean())
            if avg_fitness < 0.1:
                issues.append(f"Low average fitness: {avg_fitness:.4f}")

        # Check 3: Regime coverage
        if "regime" in active.columns:
            covered_regimes = set(active["regime"].unique().to_list())
            required_regimes = {"bull", "bear", "range"}
            missing = required_regimes - covered_regimes
            if missing:
                issues.append(f"Missing regime coverage: {missing}")

        # Check 4: Species coverage
        if "n_species" in active.columns:
            min_species = int(active["n_species"].min())
            if min_species < 1:
                issues.append("Some niches have no species assigned")

        # Check 5: Niche signature uniqueness
        if "niche_signature" in active.columns and active.height > 0:
            n_signatures = active["niche_signature"].n_unique()
            if n_signatures < active.height:
                issues.append(
                    f"Duplicate niche signatures: {active.height} niches but only {n_signatures} unique signatures"
                )

        # Check 6: Special flag coverage
        if "special" in active.columns and active.height > 0:
            has_special = active.filter(pl.col("special") != "").height
            if has_special == 0:
                issues.append("No niches have special flags defined")

        status = "healthy" if not issues else "warning"

        result = {
            "status": status,
            "total_niches": registry.height,
            "active_niches": active.height,
            "issues": issues,
        }

        if status == "healthy":
            logger.info(f"Niche health check: {status}")
        else:
            logger.warning(f"Niche health check: {status}, issues={issues}")

        return result

    @classmethod
    def stats(cls) -> dict:
        """返回生态位监控统计信息。

        Returns:
            统计字典。
        """
        registry = cls._load_registry()

        if registry.is_empty():
            return {
                "total_niches": 0,
                "active_niches": 0,
                "regime_coverage": [],
                "style_coverage": [],
                "special_coverage": [],
                "signature_count": 0,
                "fitness_stats": {},
            }

        active = registry.filter(pl.col("active"))

        regime_coverage = active["regime"].unique().to_list() if "regime" in active.columns else []
        style_coverage = active["style"].unique().to_list() if "style" in active.columns else []
        special_coverage = (
            active.filter(pl.col("special") != "")["special"].unique().to_list()
            if "special" in active.columns else []
        )
        signature_count = active["niche_signature"].n_unique() if "niche_signature" in active.columns else 0

        fitness_stats = {}
        if "fitness" in active.columns and not active.is_empty():
            fitness_stats = {
                "mean": float(active["fitness"].mean()),
                "min": float(active["fitness"].min()),
                "max": float(active["fitness"].max()),
                "std": float(active["fitness"].std()) if active.height > 1 else 0.0,
            }

        return {
            "total_niches": registry.height,
            "active_niches": active.height,
            "regime_coverage": regime_coverage,
            "style_coverage": style_coverage,
            "special_coverage": special_coverage,
            "signature_count": signature_count,
            "fitness_stats": fitness_stats,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_registry(cls) -> pl.DataFrame:
        """加载生态位注册表。"""
        return NicheRegistry.load()

    @classmethod
    def _get_current_slice(cls, date_str: Optional[str] = None) -> Optional[dict]:
        """获取当前市场 Reality Slice。

        通过 RealitySliceEngine.get_slice() 获取。

        Args:
            date_str: 日期字符串。不传则使用最新日期。

        Returns:
            包含 regime, theme, style, special_flags 的字典，或 None。
        """
        if date_str:
            # Normalize date format
            if len(date_str) == 8 and date_str.isdigit():
                date_str = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
            return RealitySliceEngine.get_slice(date_str)

        # No date specified: use latest slice from library
        library = RealitySliceEngine.load_library()
        if library.is_empty():
            return None

        library = library.sort("date", descending=True)
        row = library.head(1)

        return {
            "regime": str(row["regime"][0]),
            "theme": str(row["theme"][0]),
            "style": str(row["style"][0]),
            "special_flags": str(row["special_flags"][0]),
        }

    @staticmethod
    def _build_signature(regime: str, theme: str, style: str, special: str) -> str:
        """构建 niche_signature。

        格式: "{regime}|{theme}|{style}|{special}"

        Args:
            regime: Regime 名称。
            theme: Theme 名称。
            style: Style 名称。
            special: Special flags（逗号分隔，可能为空）。

        Returns:
            niche_signature 字符串。
        """
        return f"{regime}|{theme}|{style}|{special}"
