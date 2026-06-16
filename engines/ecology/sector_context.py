"""Sector Context — Hunter选股时的行业/概念上下文。

核心功能:
1. 识别当前最强行业/概念生态
2. 提供Hunter物种的行业偏好映射
3. 判断个股是否属于热门行业
4. 为Meta Allocation提供行业加成/降权

这是"市场→行业→个股"三级狩猎结构中"行业"层的关键接口。
"""
import polars as pl
from typing import Dict, List, Optional, Set
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger
from engines.ecology.index_classifier import (
    INDEX_REGISTRY, _SECTOR_CLUSTERS, _KEYWORD_RULES,
    build_full_registry, get_cluster_for_index,
)

logger = Logger.get_logger("sector_context", "trainhub")


_SPECIES_SECTOR_BIAS = {
    "smallcap_hunter": {
        "preferred_clusters": ["SMALLCAP_CLUSTER", "AI_CLUSTER", "SEMICONDUCTOR_CLUSTER"],
        "preferred_styles": ["tech_growth", "speculative_growth"],
        "sector_weight": 1.3,
    },
    "momentum_breakout": {
        "preferred_clusters": ["AI_CLUSTER", "SEMICONDUCTOR_CLUSTER", "NEW_ENERGY_CLUSTER"],
        "preferred_styles": ["tech_growth", "cyclical_beta", "new_energy"],
        "sector_weight": 1.2,
    },
    "liquidity_raider": {
        "preferred_clusters": ["SMALLCAP_CLUSTER", "CONSUMER_CLUSTER", "HEALTHCARE_CLUSTER"],
        "preferred_styles": ["tech_growth", "consumer", "healthcare"],
        "sector_weight": 1.1,
    },
    "sentiment_chaser": {
        "preferred_clusters": ["AI_CLUSTER", "SEMICONDUCTOR_CLUSTER", "MILITARY_CLUSTER"],
        "preferred_styles": ["speculative_growth", "tech_growth"],
        "sector_weight": 1.4,
    },
    "volatility_predator": {
        "preferred_clusters": ["RESOURCE_CLUSTER", "MILITARY_CLUSTER", "NEW_ENERGY_CLUSTER"],
        "preferred_styles": ["cyclical_beta", "military", "new_energy"],
        "sector_weight": 1.2,
    },
}


class SectorContext:
    """Hunter行业上下文"""

    @classmethod
    def get_hot_sectors(cls, n: int = 5, date_str: str = None) -> List[Dict]:
        """获取当前最热行业/概念。

        Returns:
            [{code, name, momentum, cluster, style}, ...]
        """
        from engines.ecology.market_feature_engine import MarketFeatureEngine

        features = MarketFeatureEngine.get_latest_features()
        if features is None or features.is_empty():
            return []

        sector_features = features.filter(
            pl.col("index_type").is_in(["industry", "concept"])
        ).sort("momentum_score", descending=True)

        results = []
        for row in sector_features.head(n).iter_rows(named=True):
            clusters = get_cluster_for_index(row["index_code"])
            results.append({
                "code": row["index_code"],
                "name": row.get("index_name", ""),
                "momentum": round(float(row.get("momentum_score", 0)), 4),
                "cluster": clusters[0] if clusters else "",
                "style": row.get("style", ""),
            })

        return results

    @classmethod
    def get_hot_clusters(cls, n: int = 3) -> List[Dict]:
        """获取当前最强Sector Cluster。

        Returns:
            [{cluster_name, display_name, avg_momentum, n_indices}, ...]
        """
        from engines.ecology.rotation_engine import RotationEngine

        top_clusters = RotationEngine.get_top_clusters(n)
        return top_clusters

    @classmethod
    def get_sector_bonus(cls, index_code: str, species_id: str) -> float:
        """计算指数对特定Hunter物种的行业加成。

        Args:
            index_code: 指数代码
            species_id: Hunter物种ID

        Returns:
            行业加成系数（0.0~1.0）
        """
        meta = INDEX_REGISTRY.get(index_code)
        if meta is None:
            return 0.0

        bias = _SPECIES_SECTOR_BIAS.get(species_id)
        if bias is None:
            return 0.0

        bonus = 0.0

        clusters = get_cluster_for_index(index_code)
        for cluster in clusters:
            if cluster in bias["preferred_clusters"]:
                bonus += 0.3
                break

        if meta.style and meta.style in bias.get("preferred_styles", []):
            bonus += 0.3

        if meta.is_hunter_sensitive:
            bonus += 0.2

        return min(1.0, bonus)

    @classmethod
    def get_hunter_sector_context(cls) -> Dict:
        """获取Hunter物种的完整行业上下文。

        Returns:
            {
                hot_sectors: [top5 sectors],
                hot_clusters: [top3 clusters],
                species_sector_map: {species_id: {preferred_clusters, bonus}},
                rotation_speed: float,
                sector_breadth: int,
            }
        """
        from engines.ecology.rotation_engine import RotationEngine

        hot_sectors = cls.get_hot_sectors(5)
        hot_clusters = cls.get_hot_clusters(3)

        rotation = RotationEngine.get_latest_rotation()
        rotation_speed = 0.0
        sector_breadth = 0
        if rotation:
            first_type = list(rotation.values())[0] if rotation else {}
            if isinstance(first_type, dict):
                rotation_speed = first_type.get("rotation_speed", 0.0)
                sector_breadth = first_type.get("sector_breadth", 0)

        species_sector_map = {}
        for species_id, bias in _SPECIES_SECTOR_BIAS.items():
            species_sector_map[species_id] = {
                "preferred_clusters": bias["preferred_clusters"],
                "preferred_styles": bias["preferred_styles"],
                "sector_weight": bias["sector_weight"],
            }

        return {
            "hot_sectors": hot_sectors,
            "hot_clusters": hot_clusters,
            "species_sector_map": species_sector_map,
            "rotation_speed": rotation_speed,
            "sector_breadth": sector_breadth,
        }

    @classmethod
    def is_in_hot_sector(cls, index_code: str, top_n: int = 10) -> bool:
        """判断指数是否在当前热门行业中。"""
        hot = cls.get_hot_sectors(top_n)
        hot_codes = {s["code"] for s in hot}
        return index_code in hot_codes

    @classmethod
    def get_stock_sector_bonus(cls, stock_concept_codes: List[str],
                               species_id: str) -> float:
        """根据股票所属概念/行业计算Hunter物种加成。"""
        if not stock_concept_codes:
            return 0.0

        max_bonus = 0.0
        for code in stock_concept_codes:
            bonus = cls.get_sector_bonus(code, species_id)
            max_bonus = max(max_bonus, bonus)

        return max_bonus

    @classmethod
    def get_stock_industry(cls, symbol: str) -> str:
        """获取股票所属行业名称。"""
        from engines.ecology.metadata_engine import MetadataEngine
        meta = MetadataEngine.load_stock_meta()
        if meta is None:
            return ""
        matched = meta.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return ""
        return matched["industry_name"][0] or ""

    @classmethod
    def get_stock_concept_codes(cls, symbol: str) -> List[str]:
        """获取股票所属概念代码列表。"""
        from engines.ecology.metadata_engine import MetadataEngine
        return MetadataEngine.get_stock_concepts(symbol)

    @classmethod
    def get_stock_industry_code(cls, symbol: str) -> str:
        """获取股票所属行业代码。"""
        from engines.ecology.metadata_engine import MetadataEngine
        meta = MetadataEngine.load_stock_meta()
        if meta is None:
            return ""
        matched = meta.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return ""
        return matched["industry_code"][0] or ""

    @classmethod
    def get_stock_size_class(cls, symbol: str) -> str:
        """获取股票大小盘分类。"""
        from engines.ecology.metadata_engine import MetadataEngine
        return MetadataEngine.get_stock_size_class(symbol)

    @classmethod
    def is_stock_in_hot_industry(cls, symbol: str, top_n: int = 10) -> bool:
        """判断股票是否属于当前热门行业。"""
        from engines.ecology.metadata_engine import MetadataEngine
        industry_code = cls.get_stock_industry_code(symbol)
        if not industry_code:
            return False
        hot = cls.get_hot_sectors(top_n)
        hot_codes = {s["code"] for s in hot}
        return industry_code in hot_codes

    @classmethod
    def get_stock_hunter_score(cls, symbol: str, species_id: str) -> Dict:
        """计算股票对特定Hunter物种的综合评分。

        Returns:
            {size_class, in_hot_industry, sector_bonus, hs300_member}
        """
        from engines.ecology.metadata_engine import MetadataEngine

        meta = MetadataEngine.load_stock_meta()
        if meta is None:
            return {"size_class": "unknown", "in_hot_industry": False,
                    "sector_bonus": 0.0, "hs300_member": False}

        matched = meta.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return {"size_class": "unknown", "in_hot_industry": False,
                    "sector_bonus": 0.0, "hs300_member": False}

        row = matched.row(0, named=True)
        size_class = row.get("size_class", "unknown")
        hs300_member = bool(row.get("in_hs300", 0))

        industry_code = row.get("industry_code", "") or ""
        concept_codes = row.get("concept_codes", []) or []

        all_sector_codes = [industry_code] + list(concept_codes)
        sector_bonus = cls.get_stock_sector_bonus(all_sector_codes, species_id)
        in_hot = cls.is_stock_in_hot_industry(symbol, 10)

        return {
            "size_class": size_class,
            "in_hot_industry": in_hot,
            "sector_bonus": round(sector_bonus, 4),
            "hs300_member": hs300_member,
        }
