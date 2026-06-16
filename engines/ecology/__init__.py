"""Ecology Engine — 市场生态层。

核心模块:
- IndexClassifier: 指数分类系统（5层分类+自动标签+SectorCluster）
- IndexRawEngine: 指数raw数据转换
- IndexFactorEngine: 指数因子计算
- RSMatrixEngine: 相对强弱矩阵
- MarketFeatureEngine: 每日指数市场特征
- RotationEngine: 行业/概念轮动引擎
- SectorContext: Hunter行业上下文
- MetadataEngine: 全A股元数据引擎
- ThemeEngine: 主题暴露度引擎
- MarketStyleEngine: 市场风格指标引擎V2
"""
from engines.ecology.index_classifier import (
    IndexMeta, INDEX_REGISTRY, RS_PAIRS,
    get_index_meta, get_indices_by_category, get_indices_by_type,
    get_indices_by_style, get_hunter_sensitive_indices,
    get_broad_market_indices, get_style_indices,
    get_tech_indices, get_cyclical_indices,
    get_defensive_indices, get_industry_indices,
    get_ecology_indices, get_rs_pair,
    get_sector_clusters, get_cluster_for_index,
    auto_classify_index, build_full_registry,
)
from engines.ecology.index_raw_engine import IndexRawEngine
from engines.ecology.index_factor_engine import IndexFactorEngine
from engines.ecology.rs_matrix import RSMatrixEngine
from engines.ecology.market_feature_engine import MarketFeatureEngine
from engines.ecology.rotation_engine import RotationEngine
from engines.ecology.sector_context import SectorContext
from engines.ecology.metadata_engine import MetadataEngine
from engines.ecology.theme_engine import ThemeEngine
from engines.ecology.market_style_engine import MarketStyleEngine

__all__ = [
    "IndexMeta", "INDEX_REGISTRY", "RS_PAIRS",
    "get_index_meta", "get_indices_by_category", "get_indices_by_type",
    "get_indices_by_style", "get_hunter_sensitive_indices",
    "get_broad_market_indices", "get_style_indices",
    "get_tech_indices", "get_cyclical_indices",
    "get_defensive_indices", "get_industry_indices",
    "get_ecology_indices", "get_rs_pair",
    "get_sector_clusters", "get_cluster_for_index",
    "auto_classify_index", "build_full_registry",
    "IndexRawEngine", "IndexFactorEngine", "RSMatrixEngine",
    "MarketFeatureEngine", "RotationEngine", "SectorContext",
    "MetadataEngine", "ThemeEngine", "MarketStyleEngine",
]
