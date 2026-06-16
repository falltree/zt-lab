"""Metadata Engine — 全A股元数据引擎。

从通达信板块文件构建完整的股票元数据系统：
1. 全A股基础信息（代码/名称/流通市值/行业/地区/上市日期/贝塔/估值/财务指标）
2. 行业归属（881行业指数→股票映射）
3. 概念归属（880概念指数→股票映射）
4. 指数成分归属（沪深300/中证500/中证1000/中证800/科创50/创业50→股票映射）
5. 大小盘分类（按流通市值分位数动态划分：mega/large/mid/small/micro）
6. 主题标签（行业+概念聚合）

字段覆盖:
- 基础: symbol, name, industry, region, list_date, is_st
- 市值: float_market_cap, total_market_cap, total_share, float_share
- 估值: pe_ttm, pb, ps, pcf, dividend_yield, turnover, beta
- 财务: roe, gross_margin, net_margin, profit_yoy, revenue_yoy
- 资产: asset_liability_ratio, shareholders, cashflow, total_assets, net_assets, net_profit

输出:
- storage/meta/stock_meta.parquet: 全A股元数据
- storage/meta/industry_map.parquet: 行业归属
- storage/meta/concept_map.parquet: 概念归属
- storage/meta/index_membership.parquet: 指数成分归属
- storage/meta/size_classification.parquet: 大小盘分类
"""
import polars as pl
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import defaultdict

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("metadata_engine", "datahub")

TDX_BK_PATH = Path("/home/falltree/tdxraw/bk")


class MetadataEngine:
    """全A股元数据引擎"""

    @classmethod
    def _safe_float(cls, val_str: str, default: float = 0.0) -> float:
        try:
            cleaned = val_str.replace("㈠", "").replace("--", "").replace("万", "").strip()
            if not cleaned:
                return default
            return float(cleaned)
        except (ValueError, AttributeError):
            return default

    @classmethod
    def rebuild(cls) -> Dict:
        """全量重建元数据。"""
        logger.info("Metadata Engine: rebuild started")

        meta_dir = PathGuard.get_project_root() / "storage" / "meta"
        PathGuard.ensure_dir(meta_dir)

        stock_meta = cls._build_stock_meta()
        if stock_meta is None or stock_meta.is_empty():
            return {"status": "error", "message": "failed to build stock meta"}

        n_stocks = stock_meta.height
        logger.info(f"Stock meta: {n_stocks} stocks")

        industry_map = cls._build_sector_map("行业板块.txt", "industry")
        concept_map = cls._build_sector_map("概念板块.txt", "concept")
        index_membership = cls._build_sector_map("指数板块.txt", "index")

        if industry_map is not None:
            PathGuard.write_parquet(industry_map, meta_dir / "industry_map.parquet")
            logger.info(f"Industry map: {industry_map.height} records")

        if concept_map is not None:
            PathGuard.write_parquet(concept_map, meta_dir / "concept_map.parquet")
            logger.info(f"Concept map: {concept_map.height} records")

        if index_membership is not None:
            PathGuard.write_parquet(index_membership, meta_dir / "index_membership.parquet")
            logger.info(f"Index membership: {index_membership.height} records")

        stock_meta = cls._enrich_with_sectors(stock_meta, industry_map, concept_map, index_membership)

        size_classification = cls._build_size_classification(stock_meta)
        if size_classification is not None:
            PathGuard.write_parquet(size_classification, meta_dir / "size_classification.parquet")
            logger.info(f"Size classification: {size_classification.height} records")

        stock_meta = cls._enrich_with_size(stock_meta, size_classification)

        PathGuard.write_parquet(stock_meta, meta_dir / "stock_meta.parquet")
        logger.info(f"Stock meta saved: {stock_meta.height} stocks, {len(stock_meta.columns)} columns")

        return {
            "status": "ok",
            "n_stocks": n_stocks,
            "n_industries": industry_map.height if industry_map is not None else 0,
            "n_concepts": concept_map.height if concept_map is not None else 0,
            "n_index_members": index_membership.height if index_membership is not None else 0,
        }

    @classmethod
    def _build_stock_meta(cls) -> Optional[pl.DataFrame]:
        """解析全A股文件。"""
        bk_dir = TDX_BK_PATH
        stock_files = sorted(bk_dir.glob("全部*股*.txt"), reverse=True)
        if not stock_files:
            logger.warning("No stock meta file found")
            return None

        latest = stock_files[0]
        logger.info(f"Parsing stock meta from: {latest.name}")

        rows = []
        with open(latest, "r", encoding="gbk", errors="ignore") as f:
            header = f.readline().strip().split("\t")
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cols = line.split("\t")
                if len(cols) < 19:
                    continue
                try:
                    code = cols[0].strip()
                    name = cols[1].strip()
                    if not code or len(code) != 6 or not code.isdigit():
                        continue

                    float_mkt_cap_str = cols[14].strip() if len(cols) > 14 else "0"
                    float_mkt_cap = cls._parse_market_cap(float_mkt_cap_str)

                    total_mkt_cap_str = cols[41].strip() if len(cols) > 41 else "0"
                    total_mkt_cap = cls._parse_market_cap(total_mkt_cap_str)

                    industry = cols[17].strip() if len(cols) > 17 else ""
                    region = cols[18].strip() if len(cols) > 18 else ""

                    list_date_str = cols[48].strip() if len(cols) > 48 else ""
                    list_date = cls._parse_list_date(list_date_str)

                    beta = cls._safe_float(cols[47].strip()) if len(cols) > 47 else 0.0
                    pe_ttm = cls._safe_float(cols[45].strip()) if len(cols) > 45 else 0.0
                    turnover = cls._safe_float(cols[9].strip()) if len(cols) > 9 else 0.0

                    total_share = cls._safe_float(cols[12].strip()) if len(cols) > 12 else 0.0
                    float_share = cls._safe_float(cols[13].strip()) if len(cols) > 13 else 0.0
                    pb = cls._safe_float(cols[76].strip()) if len(cols) > 76 else 0.0
                    ps = cls._safe_float(cols[78].strip()) if len(cols) > 78 else 0.0
                    pcf = cls._safe_float(cols[77].strip()) if len(cols) > 77 else 0.0
                    dividend_yield = cls._safe_float(cols[79].strip()) if len(cols) > 79 else 0.0
                    roe = cls._safe_float(cols[11].strip()) if len(cols) > 11 else 0.0
                    gross_margin = cls._safe_float(cols[84].strip()) if len(cols) > 84 else 0.0
                    net_margin = cls._safe_float(cols[86].strip()) if len(cols) > 86 else 0.0
                    profit_yoy = cls._safe_float(cols[74].strip()) if len(cols) > 74 else 0.0
                    revenue_yoy = cls._safe_float(cols[75].strip()) if len(cols) > 75 else 0.0
                    asset_liability_ratio = cls._safe_float(cols[52].strip()) if len(cols) > 52 else 0.0

                    shareholders = 0
                    if len(cols) > 71:
                        try:
                            shareholders = int(float(cols[71].strip()))
                        except (ValueError, IndexError):
                            pass

                    cashflow = cls._safe_float(cols[69].strip()) if len(cols) > 69 else 0.0
                    total_assets = cls._safe_float(cols[50].strip()) if len(cols) > 50 else 0.0
                    net_assets = cls._safe_float(cols[51].strip()) if len(cols) > 51 else 0.0
                    net_profit = cls._safe_float(cols[67].strip()) if len(cols) > 67 else 0.0

                    is_st = 1 if "ST" in name or "*ST" in name else 0

                    rows.append({
                        "symbol": code,
                        "name": name,
                        "industry": industry,
                        "region": region,
                        "float_market_cap": float_mkt_cap,
                        "total_market_cap": total_mkt_cap,
                        "list_date": list_date,
                        "beta": beta,
                        "pe_ttm": pe_ttm,
                        "turnover": turnover,
                        "is_st": is_st,
                        "total_share": total_share,
                        "float_share": float_share,
                        "pb": pb,
                        "ps": ps,
                        "pcf": pcf,
                        "dividend_yield": dividend_yield,
                        "roe": roe,
                        "gross_margin": gross_margin,
                        "net_margin": net_margin,
                        "profit_yoy": profit_yoy,
                        "revenue_yoy": revenue_yoy,
                        "asset_liability_ratio": asset_liability_ratio,
                        "shareholders": shareholders,
                        "cashflow": cashflow,
                        "total_assets": total_assets,
                        "net_assets": net_assets,
                        "net_profit": net_profit,
                    })
                except (ValueError, IndexError):
                    continue

        if not rows:
            return None

        df = pl.DataFrame(rows)
        return df

    @classmethod
    def _parse_market_cap(cls, cap_str: str) -> float:
        """解析市值字符串（如'2121.03亿'→212103.0万元）。"""
        try:
            cap_str = cap_str.replace(",", "").strip()
            if "万亿" in cap_str:
                return float(cap_str.replace("万亿", "")) * 100000000
            elif "亿" in cap_str:
                return float(cap_str.replace("亿", "")) * 10000
            elif "万" in cap_str:
                return float(cap_str.replace("万", ""))
            else:
                return float(cap_str)
        except (ValueError, AttributeError):
            return 0.0

    @classmethod
    def _parse_list_date(cls, date_str: str) -> Optional[date]:
        """解析上市日期。"""
        if not date_str:
            return None
        try:
            return datetime.strptime(date_str.strip(), "%Y%m%d").date()
        except (ValueError, AttributeError):
            try:
                return datetime.strptime(date_str.strip(), "%Y/%m/%d").date()
            except (ValueError, AttributeError):
                return None

    @classmethod
    def _build_sector_map(cls, filename: str, sector_type: str) -> Optional[pl.DataFrame]:
        """解析板块文件（行业/概念/指数）。"""
        filepath = TDX_BK_PATH / filename
        if not filepath.exists():
            logger.warning(f"Sector file not found: {filename}")
            return None

        rows = []
        with open(filepath, "r", encoding="gbk", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 4:
                    continue
                sector_code = parts[0].strip()
                sector_name = parts[1].strip()
                stock_code = parts[2].strip()
                stock_name = parts[3].strip()
                if len(stock_code) != 6 or not stock_code.isdigit():
                    continue
                rows.append({
                    "sector_code": sector_code,
                    "sector_name": sector_name,
                    "symbol": stock_code,
                    "stock_name": stock_name,
                    "sector_type": sector_type,
                })

        if not rows:
            return None

        return pl.DataFrame(rows)

    @classmethod
    def _enrich_with_sectors(cls, stock_meta: pl.DataFrame,
                             industry_map: Optional[pl.DataFrame],
                             concept_map: Optional[pl.DataFrame],
                             index_membership: Optional[pl.DataFrame]) -> pl.DataFrame:
        """为stock_meta添加行业/概念/指数归属列。"""

        if industry_map is not None and not industry_map.is_empty():
            ind_agg = industry_map.group_by("symbol").agg([
                pl.col("sector_code").first().alias("industry_code"),
                pl.col("sector_name").first().alias("industry_name"),
                pl.col("sector_code").alias("industry_codes"),
            ])
            stock_meta = stock_meta.join(
                ind_agg.select(["symbol", "industry_code", "industry_name"]),
                on="symbol", how="left"
            )
        else:
            stock_meta = stock_meta.with_columns([
                pl.lit(None).alias("industry_code"),
                pl.lit(None).alias("industry_name"),
            ])

        if concept_map is not None and not concept_map.is_empty():
            concept_agg = concept_map.group_by("symbol").agg([
                pl.col("sector_code").alias("concept_codes"),
                pl.col("sector_name").alias("concept_names"),
            ])
            stock_meta = stock_meta.join(concept_agg, on="symbol", how="left")
        else:
            stock_meta = stock_meta.with_columns([
                pl.lit(None).alias("concept_codes"),
                pl.lit(None).alias("concept_names"),
            ])

        if index_membership is not None and not index_membership.is_empty():
            idx_agg = index_membership.group_by("symbol").agg([
                pl.col("sector_code").alias("index_codes"),
                pl.col("sector_name").alias("index_names"),
            ])
            stock_meta = stock_meta.join(idx_agg, on="symbol", how="left")

            stock_meta = stock_meta.with_columns([
                pl.col("index_codes").map_elements(
                    lambda codes: 1 if codes is not None and "000300" in codes else 0,
                    return_dtype=pl.Int8
                ).alias("in_hs300"),
                pl.col("index_codes").map_elements(
                    lambda codes: 1 if codes is not None and "000905" in codes else 0,
                    return_dtype=pl.Int8
                ).alias("in_zz500"),
                pl.col("index_codes").map_elements(
                    lambda codes: 1 if codes is not None and "000852" in codes else 0,
                    return_dtype=pl.Int8
                ).alias("in_zz1000"),
                pl.col("index_codes").map_elements(
                    lambda codes: 1 if codes is not None and "000906" in codes else 0,
                    return_dtype=pl.Int8
                ).alias("in_zz800"),
                pl.col("index_codes").map_elements(
                    lambda codes: 1 if codes is not None and "000688" in codes else 0,
                    return_dtype=pl.Int8
                ).alias("in_kechuang50"),
                pl.col("index_codes").map_elements(
                    lambda codes: 1 if codes is not None and "399673" in codes else 0,
                    return_dtype=pl.Int8
                ).alias("in_chuangye50"),
            ])
        else:
            stock_meta = stock_meta.with_columns([
                pl.lit(None).alias("index_codes"),
                pl.lit(None).alias("index_names"),
                pl.lit(0).alias("in_hs300"),
                pl.lit(0).alias("in_zz500"),
                pl.lit(0).alias("in_zz1000"),
                pl.lit(0).alias("in_zz800"),
                pl.lit(0).alias("in_kechuang50"),
                pl.lit(0).alias("in_chuangye50"),
            ])

        return stock_meta

    @classmethod
    def _build_size_classification(cls, stock_meta: pl.DataFrame) -> Optional[pl.DataFrame]:
        """按总市值固定阈值划分大小盘。

        固定阈值（总市值，单位万元）:
        - mega_cap (超大盘): Top 10%分位数（流通市值）
        - large_cap (大盘股): 总市值 > 500亿
        - mid_cap (中盘股): 总市值 100亿~500亿
        - small_cap (小盘股): 总市值 40亿~100亿
        - micro_cap (微盘股): 总市值 < 40亿
        """
        cap_col = "total_market_cap"
        if cap_col not in stock_meta.columns:
            cap_col = "float_market_cap"

        valid = stock_meta.filter(pl.col(cap_col) > 0)
        if valid.is_empty():
            return None

        mega_threshold = None
        if "float_market_cap" in stock_meta.columns:
            float_caps = stock_meta.filter(pl.col("float_market_cap") > 0)["float_market_cap"].sort()
            if float_caps.len() > 0:
                mega_threshold = float_caps[int(float_caps.len() * 0.90)]

        LARGE_CAP_WAN = 5_000_000
        MID_CAP_WAN = 1_000_000
        SMALL_CAP_WAN = 400_000

        if mega_threshold is not None:
            logger.info(f"Size thresholds: mega(浮通Top10%)>={mega_threshold:.0f}万, "
                        f"large(总市值)>={LARGE_CAP_WAN}万, "
                        f"mid(总市值)>={MID_CAP_WAN}万, "
                        f"small(总市值)>={SMALL_CAP_WAN}万")
        else:
            mega_threshold = 10_000_000
            logger.info(f"Size thresholds: mega(总市值)>={mega_threshold}万, "
                        f"large(总市值)>={LARGE_CAP_WAN}万, "
                        f"mid(总市值)>={MID_CAP_WAN}万, "
                        f"small(总市值)>={SMALL_CAP_WAN}万")

        mega_col = "float_market_cap" if "float_market_cap" in stock_meta.columns else cap_col

        size_expr = (
            pl.when(pl.col(mega_col) >= mega_threshold).then(pl.lit("mega_cap"))
            .when(pl.col(cap_col) >= LARGE_CAP_WAN).then(pl.lit("large_cap"))
            .when(pl.col(cap_col) >= MID_CAP_WAN).then(pl.lit("mid_cap"))
            .when(pl.col(cap_col) >= SMALL_CAP_WAN).then(pl.lit("small_cap"))
            .otherwise(pl.lit("micro_cap"))
        )

        score_expr = (
            pl.when(pl.col(mega_col) >= mega_threshold).then(pl.lit(5))
            .when(pl.col(cap_col) >= LARGE_CAP_WAN).then(pl.lit(4))
            .when(pl.col(cap_col) >= MID_CAP_WAN).then(pl.lit(3))
            .when(pl.col(cap_col) >= SMALL_CAP_WAN).then(pl.lit(2))
            .otherwise(pl.lit(1))
        )

        result = stock_meta.select([
            "symbol",
            size_expr.alias("size_class"),
            score_expr.alias("size_score"),
            pl.col(cap_col).alias("cap_value"),
        ])

        return result

    @classmethod
    def _enrich_with_size(cls, stock_meta: pl.DataFrame,
                          size_classification: Optional[pl.DataFrame]) -> pl.DataFrame:
        """为stock_meta添加大小盘分类列。"""
        if size_classification is None:
            stock_meta = stock_meta.with_columns([
                pl.lit("unknown").alias("size_class"),
                pl.lit(0).alias("size_score"),
            ])
            return stock_meta

        stock_meta = stock_meta.join(
            size_classification.select(["symbol", "size_class", "size_score"]),
            on="symbol", how="left"
        )
        return stock_meta

    @classmethod
    def load_stock_meta(cls) -> Optional[pl.DataFrame]:
        """加载全A股元数据。"""
        meta_file = PathGuard.get_project_root() / "storage" / "meta" / "stock_meta.parquet"
        if not meta_file.exists():
            return None
        return PathGuard.read_parquet(str(meta_file))

    @classmethod
    def load_industry_map(cls) -> Optional[pl.DataFrame]:
        """加载行业归属。"""
        f = PathGuard.get_project_root() / "storage" / "meta" / "industry_map.parquet"
        if not f.exists():
            return None
        return PathGuard.read_parquet(str(f))

    @classmethod
    def load_concept_map(cls) -> Optional[pl.DataFrame]:
        """加载概念归属。"""
        f = PathGuard.get_project_root() / "storage" / "meta" / "concept_map.parquet"
        if not f.exists():
            return None
        return PathGuard.read_parquet(str(f))

    @classmethod
    def load_index_membership(cls) -> Optional[pl.DataFrame]:
        """加载指数成分归属。"""
        f = PathGuard.get_project_root() / "storage" / "meta" / "index_membership.parquet"
        if not f.exists():
            return None
        return PathGuard.read_parquet(str(f))

    @classmethod
    def load_size_classification(cls) -> Optional[pl.DataFrame]:
        """加载大小盘分类。"""
        f = PathGuard.get_project_root() / "storage" / "meta" / "size_classification.parquet"
        if not f.exists():
            return None
        return PathGuard.read_parquet(str(f))

    @classmethod
    def get_stock_industries(cls, symbol: str) -> List[str]:
        """获取股票所属行业代码列表。"""
        industry_map = cls.load_industry_map()
        if industry_map is None:
            return []
        matched = industry_map.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return []
        return matched["sector_code"].to_list()

    @classmethod
    def get_stock_concepts(cls, symbol: str) -> List[str]:
        """获取股票所属概念代码列表。"""
        concept_map = cls.load_concept_map()
        if concept_map is None:
            return []
        matched = concept_map.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return []
        return matched["sector_code"].to_list()

    @classmethod
    def get_stock_size_class(cls, symbol: str) -> str:
        """获取股票大小盘分类。"""
        meta = cls.load_stock_meta()
        if meta is None:
            return "unknown"
        matched = meta.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return "unknown"
        return matched["size_class"][0]

    @classmethod
    def get_index_stocks(cls, index_code: str) -> List[str]:
        """获取指数成分股列表。"""
        index_map = cls.load_index_membership()
        if index_map is None:
            return []
        matched = index_map.filter(pl.col("sector_code") == index_code)
        if matched.is_empty():
            return []
        return matched["symbol"].to_list()

    @classmethod
    def get_industry_stocks(cls, industry_code: str) -> List[str]:
        """获取行业成分股列表。"""
        industry_map = cls.load_industry_map()
        if industry_map is None:
            return []
        matched = industry_map.filter(pl.col("sector_code") == industry_code)
        if matched.is_empty():
            return []
        return matched["symbol"].to_list()

    @classmethod
    def get_concept_stocks(cls, concept_code: str) -> List[str]:
        """获取概念成分股列表。"""
        concept_map = cls.load_concept_map()
        if concept_map is None:
            return []
        matched = concept_map.filter(pl.col("sector_code") == concept_code)
        if matched.is_empty():
            return []
        return matched["concept_code"].to_list()

    @classmethod
    def is_hs300(cls, symbol: str) -> bool:
        """判断是否为沪深300成分股。"""
        meta = cls.load_stock_meta()
        if meta is None:
            return False
        matched = meta.filter(pl.col("symbol") == symbol)
        if matched.is_empty():
            return False
        return bool(matched["in_hs300"][0])

    @classmethod
    def get_hot_industries(cls, n: int = 10) -> List[Dict]:
        """获取热门行业（按成分股平均涨幅排名）。"""
        from engines.ecology.market_feature_engine import MarketFeatureEngine

        features = MarketFeatureEngine.get_latest_features()
        if features is None or features.is_empty():
            return []

        industry_features = features.filter(
            pl.col("index_type") == "industry"
        ).sort("momentum_score", descending=True)

        results = []
        for row in industry_features.head(n).iter_rows(named=True):
            results.append({
                "code": row["index_code"],
                "name": row.get("index_name", ""),
                "momentum": round(float(row.get("momentum_score", 0)), 4),
            })

        return results

    @classmethod
    def get_hot_concepts(cls, n: int = 10) -> List[Dict]:
        """获取热门概念。"""
        from engines.ecology.market_feature_engine import MarketFeatureEngine

        features = MarketFeatureEngine.get_latest_features()
        if features is None or features.is_empty():
            return []

        concept_features = features.filter(
            pl.col("index_type") == "concept"
        ).sort("momentum_score", descending=True)

        results = []
        for row in concept_features.head(n).iter_rows(named=True):
            results.append({
                "code": row["index_code"],
                "name": row.get("index_name", ""),
                "momentum": round(float(row.get("momentum_score", 0)), 4),
            })

        return results
