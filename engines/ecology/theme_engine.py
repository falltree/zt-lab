"""Theme Engine — 主题暴露度引擎。

从880概念指数和881行业指数构建股票主题暴露度：
1. 定义10大主题（AI/机器人/算力/军工/黄金/消费/新能源/创新药/半导体/金融）
2. 每个主题关联一组概念/行业关键词
3. 为每只股票计算各主题的暴露度得分
4. 输出 theme_exposure.parquet

数据源:
- storage/meta/industry_map.parquet (881行业归属)
- storage/meta/concept_map.parquet (880概念归属)
"""
import polars as pl
from typing import Dict, List, Optional
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("theme_engine", "datahub")

_THEME_KEYWORDS = {
    "AI": ["人工智能", "AI", "ChatGPT", "大模型", "AIGC", "深度学习", "机器视觉", "智能驾驶",
           "智能医疗", "智能穿戴", "智慧城市", "智慧政务", "智慧停车"],
    "robot": ["机器人", "人形机器人", "工业母机", "智能制造", "自动化设备", "减速器", "伺服",
              "机器视觉", "工业互联网"],
    "computing": ["算力", "云计算", "数据中心", "服务器", "GPU", "光模块", "CPO", "东数西算",
                  "液冷", "IDC", "算力租赁", "英伟达"],
    "military": ["军工", "航天", "航空", "兵器", "船舶", "国防", "军民融合", "卫星导航",
                 "北斗", "大飞机", "无人机", "商业航天"],
    "gold": ["黄金", "贵金属", "有色金属", "稀土", "锂矿", "钴", "镍", "铜", "铝",
             "小金属", "能源金属"],
    "consumer": ["消费", "白酒", "食品", "饮料", "家电", "零售", "旅游", "酒店", "餐饮",
                 "免税", "化妆品", "服装", "猪肉", "乳业", "调味品", "啤酒", "预制菜"],
    "new_energy": ["新能源", "光伏", "风电", "储能", "锂电", "充电桩", "氢能源", "核电",
                   "碳中和", "绿电", "电池", "固态电池", "BC电池", "HJT电池", "TOPCon",
                   "新能源车", "智能汽车", "汽车整车", "汽车零部件", "特斯拉"],
    "biotech": ["创新药", "医药", "生物", "CRO", "CMO", "医疗器械", "中药", "疫苗",
                "基因", "体外诊断", "医美", "血制品", "医药商业", "医疗信息化"],
    "semiconductor": ["半导体", "芯片", "集成电路", "封测", "光刻", "EDA", "MCU", "FPGA",
                      "存储芯片", "功率半导体", "IGBT", "碳化硅", "氮化镓", "SiC",
                      "国产芯片", "先进封装", "HBM"],
    "finance": ["银行", "证券", "保险", "信托", "期货", "金融科技", "数字货币", "跨境支付",
                "互联网金融", "券商", "多元金融", "金融IT"],
}


class ThemeEngine:
    """主题暴露度引擎"""

    _theme_map_cache: Optional[pl.DataFrame] = None

    @classmethod
    def rebuild(cls) -> Dict:
        """全量重建主题暴露度。"""
        logger.info("Theme Engine: rebuild started")

        from engines.ecology.metadata_engine import MetadataEngine

        industry_map = MetadataEngine.load_industry_map()
        concept_map = MetadataEngine.load_concept_map()

        if (industry_map is None or industry_map.is_empty()) and \
           (concept_map is None or concept_map.is_empty()):
            logger.error("No industry/concept map data available")
            return {"status": "error", "message": "no sector map data"}

        theme_map = cls._build_theme_map(industry_map, concept_map)
        if theme_map is None or theme_map.is_empty():
            logger.error("Failed to build theme map")
            return {"status": "error", "message": "failed to build theme map"}

        meta_dir = PathGuard.get_project_root() / "storage" / "meta"
        PathGuard.ensure_dir(meta_dir)
        PathGuard.write_parquet(theme_map, meta_dir / "theme_exposure.parquet")

        n_stocks = theme_map.select("symbol").n_unique()
        n_themes = len([c for c in theme_map.columns if c.startswith("theme_")])

        logger.info(f"Theme map saved: {n_stocks} stocks, {n_themes} themes")

        cls._theme_map_cache = theme_map

        return {
            "status": "ok",
            "n_stocks": n_stocks,
            "n_themes": n_themes,
        }

    @classmethod
    def _build_theme_map(cls, industry_map: Optional[pl.DataFrame],
                         concept_map: Optional[pl.DataFrame]) -> Optional[pl.DataFrame]:
        """构建股票→主题暴露度映射。"""
        stock_sectors: Dict[str, List[str]] = {}

        if industry_map is not None and not industry_map.is_empty():
            for row in industry_map.iter_rows(named=True):
                sym = row["symbol"]
                name = row.get("sector_name", "")
                if sym not in stock_sectors:
                    stock_sectors[sym] = []
                stock_sectors[sym].append(name)

        if concept_map is not None and not concept_map.is_empty():
            for row in concept_map.iter_rows(named=True):
                sym = row["symbol"]
                name = row.get("sector_name", "")
                if sym not in stock_sectors:
                    stock_sectors[sym] = []
                stock_sectors[sym].append(name)

        if not stock_sectors:
            return None

        theme_scores = []
        for symbol, sector_names in stock_sectors.items():
            scores = {"symbol": symbol}
            for theme_name, keywords in _THEME_KEYWORDS.items():
                count = 0
                for kw in keywords:
                    for sn in sector_names:
                        if kw in sn:
                            count += 1
                            break
                scores[f"theme_{theme_name}"] = min(count / max(1, len(keywords) * 0.3), 1.0)
            theme_scores.append(scores)

        return pl.DataFrame(theme_scores)

    @classmethod
    def load_theme_exposure(cls) -> Optional[pl.DataFrame]:
        """加载主题暴露度。"""
        if cls._theme_map_cache is not None:
            return cls._theme_map_cache

        f = PathGuard.get_project_root() / "storage" / "meta" / "theme_exposure.parquet"
        if not f.exists():
            return None
        df = PathGuard.read_parquet(str(f))
        cls._theme_map_cache = df
        return df

    @classmethod
    def get_stock_themes(cls, symbol: str) -> Dict[str, float]:
        """获取股票的主题暴露度。"""
        theme_map = cls.load_theme_exposure()
        if theme_map is None:
            return {}
        matched = theme_map.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return {}
        row = matched.row(0, named=True)
        return {k.replace("theme_", ""): float(v) for k, v in row.items()
                if k.startswith("theme_") and v is not None}

    @classmethod
    def get_top_theme_stocks(cls, theme_name: str, n: int = 20) -> List[str]:
        """获取某主题暴露度最高的N只股票。"""
        theme_map = cls.load_theme_exposure()
        if theme_map is None:
            return []
        col = f"theme_{theme_name}"
        if col not in theme_map.columns:
            return []
        return theme_map.sort(col, descending=True).head(n)["symbol"].to_list()

    @classmethod
    def get_hot_themes(cls, n: int = 5) -> List[Dict]:
        """获取当前热门主题（基于市场特征）。"""
        from engines.ecology.market_feature_engine import MarketFeatureEngine

        features = MarketFeatureEngine.get_latest_features()
        if features is None or features.is_empty():
            return []

        theme_scores = {}
        for theme_name, keywords in _THEME_KEYWORDS.items():
            mask = pl.lit(False)
            for kw in keywords:
                mask = mask | pl.col("index_name").str.contains(kw)
            theme_indices = features.filter(mask)
            if not theme_indices.is_empty():
                avg_momentum = theme_indices["momentum_score"].mean()
                theme_scores[theme_name] = float(avg_momentum) if avg_momentum is not None else 0.0

        sorted_themes = sorted(theme_scores.items(), key=lambda x: x[1], reverse=True)
        return [{"theme": name, "momentum": round(score, 4)} for name, score in sorted_themes[:n]]
