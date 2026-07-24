"""
Universe Engine V2 - 工业级股票池引擎
负责: symbol_metadata构建/更新, production/train universe生成, 过滤规则配置化
"""
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("universe_engine", "datahub")

TDX_DAILY_DIR = Path("/home/falltree/tdxraw/daily")

# 默认过滤配置
DEFAULT_UNIVERSE_CONFIG = {
    "exclude_st": True,
    "exclude_suspend": True,
    "exclude_delisting": True,
    "exclude_bj": True,
    "exclude_untradable_limit_up": True,  # 只排除一字板涨停, 不排除普通涨停
    "min_list_days_production": 120,   # 生产: 120交易日
    "min_list_days_train": 120,        # 训练: 120交易日
    "min_avg_amount_20d": 2000,        # 20日平均成交额(万元), 适合小资金量化
    "min_price": 2.0,                  # 最低价格
}


class UniverseEngine:
    """工业级股票池引擎"""

    _metadata_cache: Optional[pl.DataFrame] = None

    # ================================================================
    # Metadata 构建 (从TDX源数据)
    # ================================================================

    @classmethod
    def build_symbol_metadata(cls, force: bool = False) -> pl.DataFrame:
        """从TDX源数据构建symbol_metadata.parquet"""
        meta_path = PathGuard.get_meta_path("symbol_metadata.parquet")

        if not force and PathGuard.exists(meta_path):
            existing = pl.scan_parquet(str(meta_path)).collect(streaming=True)
            if not existing.is_empty():
                logger.info(f"Loaded existing metadata: {len(existing)} symbols")
                cls._metadata_cache = existing
                return existing

        logger.info("Building symbol metadata from TDX raw data...")
        records = []

        if not TDX_DAILY_DIR.exists():
            logger.error(f"TDX daily dir not found: {TDX_DAILY_DIR}")
            return pl.DataFrame()

        txt_files = sorted(TDX_DAILY_DIR.glob("*.txt"))
        for txt_file in txt_files:
            try:
                exchange, symbol_code = cls._parse_filename(txt_file.name)
                if not symbol_code:
                    continue

                name, list_date, last_date = cls._read_tdx_info(txt_file)
                if not name:
                    continue

                board = cls._classify_board(symbol_code, exchange)
                is_st = cls._check_st(name)
                is_bj = exchange == "BJ"

                # Determine if new stock: list_date after 2022 means real IPO date
                # (前复权 data for old stocks starts from 2015, not real IPO)
                # 使用last_date(数据最后日期)替代date.today()，确保is_new_stock
                # 基于数据时间而非构建时间判断
                is_new_stock = False
                if list_date and list_date > date(2022, 1, 1):
                    ref_date = last_date or date.today()
                    days_since_ipo = (ref_date - list_date).days
                    is_new_stock = days_since_ipo < 180  # < 180 calendar days ≈ 120 trading days

                records.append({
                    "symbol": symbol_code,
                    "name": name,
                    "list_date": list_date,
                    "exchange": exchange,
                    "board": board,
                    "is_st": is_st,
                    "is_bj": is_bj,
                    "is_new_stock": is_new_stock,
                })
            except Exception as e:
                continue

        if not records:
            logger.error("No records built from TDX")
            return pl.DataFrame()

        df = pl.DataFrame(records)

        # Sort and save
        df = df.sort("symbol")
        PathGuard.ensure_dir(Path(meta_path).parent)
        PathGuard.write_parquet(df, meta_path)

        st_count = df.filter(pl.col("is_st")).height
        bj_count = df.filter(pl.col("is_bj")).height
        no_list_date = df.filter(pl.col("list_date").is_null()).height
        logger.info(f"Built metadata: {len(df)} symbols, ST={st_count}, BJ={bj_count}, no_list_date={no_list_date}")

        cls._metadata_cache = df
        return df

    @classmethod
    def get_metadata(cls) -> pl.DataFrame:
        """获取symbol metadata (带缓存)"""
        if cls._metadata_cache is not None:
            return cls._metadata_cache

        meta_path = PathGuard.get_meta_path("symbol_metadata.parquet")
        if PathGuard.exists(meta_path):
            cls._metadata_cache = pl.scan_parquet(str(meta_path)).collect(streaming=True)
            return cls._metadata_cache

        return cls.build_symbol_metadata()

    @classmethod
    def get_name_map(cls) -> Dict[str, str]:
        """获取 symbol → name 映射"""
        meta = cls.get_metadata()
        if meta.is_empty():
            return {}
        return dict(zip(meta["symbol"].to_list(), meta["name"].to_list()))

    @classmethod
    def get_symbol_info(cls, symbol: str) -> Optional[dict]:
        """获取单个股票的元信息"""
        meta = cls.get_metadata()
        if meta.is_empty():
            return None
        row = meta.filter(pl.col("symbol") == symbol)
        if row.is_empty():
            return None
        return row.row(0, named=True)

    # ================================================================
    # Production Universe (生产预测用)
    # ================================================================

    @classmethod
    def build_production_universe(
        cls,
        target_date: date,
        cs_df: Optional[pl.DataFrame] = None,
        config: Optional[dict] = None,
    ) -> Set[str]:
        """构建生产可交易股票池

        过滤顺序:
        1. 排除北交所 (exclude_bj)
        2. 排除ST (exclude_st)
        3. 排除退市整理 (exclude_delisting)
        4. 排除新股 (min_list_days)
        5. 排除停牌/涨跌停/低流动性 (来自MarketStateEngine)
        """
        cfg = {**DEFAULT_UNIVERSE_CONFIG, **(config or {})}
        meta = cls.get_metadata()

        if meta.is_empty():
            logger.warning("No metadata available, returning empty universe")
            return set()

        # Start with all symbols
        filtered = meta

        # 1. 排除北交所
        if cfg["exclude_bj"]:
            before = filtered.height
            filtered = filtered.filter(~pl.col("is_bj"))
            logger.info(f"  BJ排除: {before} → {filtered.height}")

        # 2. 排除ST
        if cfg["exclude_st"]:
            before = filtered.height
            filtered = filtered.filter(~pl.col("is_st"))
            logger.info(f"  ST排除: {before} → {filtered.height}")

        # 3. 排除退市整理 (名称含"退")
        if cfg["exclude_delisting"]:
            before = filtered.height
            filtered = filtered.filter(~pl.col("name").str.contains("退"))
            logger.info(f"  退市排除: {before} → {filtered.height}")

        # 4. 排除新股 (上市不足N交易日)
        min_list_days = cfg["min_list_days_production"]
        if min_list_days > 0:
            before = filtered.height
            filtered = filtered.filter(~pl.col("is_new_stock"))
            min_calendar_days = int(min_list_days * 1.5)
            min_list_date = target_date - timedelta(days=min_calendar_days)
            filtered = filtered.filter(
                pl.col("list_date").is_not_null() & (pl.col("list_date") <= min_list_date)
            )
            logger.info(f"  新股排除(<{min_list_days}日): {before} → {filtered.height}")

        universe_symbols = set(filtered["symbol"].to_list())

        # 5. 从MarketStateEngine获取当日tradability (优先于cs_df)
        from engines.market_state.market_state_engine import MarketStateEngine
        market_state = MarketStateEngine.load_snapshot(target_date)

        if market_state is not None and not market_state.is_empty():
            # 使用MarketStateEngine的amount数据 (工业级)
            ms_symbols = market_state["symbol"].to_list()

            # 停牌排除
            if cfg["exclude_suspend"]:
                active = market_state.filter(~pl.col("is_suspend"))["symbol"].to_list()
                before = len(universe_symbols)
                universe_symbols &= set(active)
                logger.info(f"  停牌排除: {before} → {len(universe_symbols)}")

            # 一字板涨停排除 (只排除不可成交的, 不排除普通涨停)
            if cfg.get("exclude_untradable_limit_up", True):
                tradable_limit = market_state.filter(~pl.col("is_untradable_limit_up"))["symbol"].to_list()
                before = len(universe_symbols)
                universe_symbols &= set(tradable_limit)
                n_untradable = market_state.filter(pl.col("is_untradable_limit_up")).height
                logger.info(f"  一字板排除: {before} → {len(universe_symbols)} (一字板{n_untradable}只)")

            # 低流动性: 使用20日平均成交额
            min_amount = cfg["min_avg_amount_20d"]
            if min_amount > 0:
                liquid = market_state.filter(
                    pl.col("avg_amount_20d") >= min_amount
                )["symbol"].to_list()
                before = len(universe_symbols)
                universe_symbols &= set(liquid)
                logger.info(f"  低流动性排除(avg_amount_20d<{min_amount}万): {before} → {len(universe_symbols)}")

        elif cs_df is not None and not cs_df.is_empty():
            # Fallback: 使用cs_df (兼容旧逻辑)
            day_data = cs_df.filter(pl.col("date") == target_date) if "date" in cs_df.columns else cs_df

            if not day_data.is_empty():
                if cfg["exclude_suspend"] and "vol" in day_data.columns:
                    active = day_data.filter(pl.col("vol") > 0)["symbol"].to_list()
                    before = len(universe_symbols)
                    universe_symbols &= set(active)
                    logger.info(f"  停牌排除(cs_df fallback): {before} → {len(universe_symbols)}")

                min_amount = cfg["min_avg_amount_20d"]
                if min_amount > 0:
                    if "amount" in day_data.columns:
                        liquid = day_data.filter(pl.col("amount") >= min_amount)["symbol"].to_list()
                        before = len(universe_symbols)
                        universe_symbols &= set(liquid)
                        logger.info(f"  低流动性排除(amount<{min_amount}万, cs_df fallback): {before} → {len(universe_symbols)}")
                    elif "mavol35" in day_data.columns:
                        min_vol_proxy = cfg.get("min_avg_vol_20d", 5000)
                        liquid = day_data.filter(pl.col("mavol35") >= min_vol_proxy)["symbol"].to_list()
                        before = len(universe_symbols)
                        universe_symbols &= set(liquid)
                        logger.info(f"  低流动性排除(mavol35<{min_vol_proxy}手, cs_df fallback): {before} → {len(universe_symbols)}")

        logger.info(f"  Production universe: {len(universe_symbols)} symbols")
        return universe_symbols

    # ================================================================
    # Train Universe (训练用)
    # ================================================================

    @classmethod
    def build_train_universe(
        cls,
        cs_df: pl.DataFrame,
        config: Optional[dict] = None,
    ) -> pl.DataFrame:
        """构建训练用股票池 - 在CS DataFrame上过滤

        返回过滤后的cs_df (只包含可交易股票)
        """
        cfg = {**DEFAULT_UNIVERSE_CONFIG, **(config or {})}
        meta = cls.get_metadata()

        if meta.is_empty():
            return cs_df

        # Get excluded symbols from metadata
        excluded = set()

        if cfg["exclude_bj"]:
            excluded |= set(meta.filter(pl.col("is_bj"))["symbol"].to_list())

        if cfg["exclude_st"]:
            excluded |= set(meta.filter(pl.col("is_st"))["symbol"].to_list())

        if cfg["exclude_delisting"]:
            excluded |= set(meta.filter(pl.col("name").str.contains("退"))["symbol"].to_list())

        # Filter new stocks
        min_list_days = cfg["min_list_days_train"]
        if min_list_days > 0:
            # Use the latest date in cs_df as reference
            latest_date = cs_df["date"].max()
            min_calendar_days = int(min_list_days * 1.5)
            min_list_date = latest_date - timedelta(days=min_calendar_days)
            new_stocks = meta.filter(
                pl.col("list_date").is_not_null() & (pl.col("list_date") > min_list_date)
            )["symbol"].to_list()
            excluded |= set(new_stocks)

        # Apply exclusion
        before = cs_df.height
        result = cs_df.filter(~pl.col("symbol").is_in(excluded))

        # Also filter suspended (volume=0) on each date
        if cfg["exclude_suspend"] and "vol" in result.columns:
            result = result.filter(pl.col("vol") > 0)
            logger.info(f"  停牌过滤(vol=0): applied")

        logger.info(f"  Train universe: {before} → {result.height} rows (excluded {len(excluded)} symbols)")
        return result

    # ================================================================
    # Universe Row Filter (factor/CS引擎共享的行级过滤)
    # ================================================================

    @staticmethod
    def filter_universe_rows(df: pl.DataFrame, freq: str = "daily") -> pl.DataFrame:
        """对factor/CS DataFrame进行行级universe过滤。

        过滤规则:
        1. 静态排除: ST + 退市 + 北交所 (来自metadata)
        2. 动态排除: 新股 (list_date距row date不足180日历天)
           - list_date > 2022-01-01 才是真实IPO日期 (TDX前复权对老股从2015年开始)
           - list_date <= 2022-01-01 的老股跳过180天检查
           - list_date为null的股票保守排除
        3. 动态排除: 停牌股 (vol=0，仅当vol列存在时)

        对日线和60分钟数据均过滤。
        """
        time_col = "datetime" if "datetime" in df.columns else "date"
        if time_col not in df.columns:
            return df

        try:
            meta = UniverseEngine.get_metadata()
            if meta is None or meta.is_empty():
                logger.warning("filter_universe_rows: no metadata, only filtering suspended")
                if "vol" in df.columns:
                    before = df.height
                    df = df.filter(pl.col("vol") > 0)
                    if before - df.height > 0:
                        logger.info(f"  停牌过滤: {before} → {df.height}")
                return df

            before = df.height

            # 1. 静态排除: ST + 退市 + 北交所
            excluded = meta.filter(
                pl.col("is_st")
                | pl.col("name").str.contains("退")
                | pl.col("is_bj")
            )
            excluded_symbols = set(excluded["symbol"].to_list())
            if excluded_symbols:
                df = df.filter(~pl.col("symbol").is_in(excluded_symbols))

            # 2. 动态排除: 新股 (list_date距row date不足180日历天)
            # 对于datetime列，先转为date再与list_date比较
            list_date_map = meta.select(["symbol", "list_date"])
            df = df.join(list_date_map, on="symbol", how="left")
            min_calendar_days = 180  # 120交易日 * 1.5
            real_ipo_threshold = date(2022, 1, 1)

            if time_col == "datetime":
                row_date_expr = pl.col(time_col).dt.date()
            else:
                row_date_expr = pl.col(time_col)

            df = df.filter(
                pl.col("list_date").is_not_null()
                & (
                    # 老股票(list_date <= 2022-01-01): list_date非真实IPO日，跳过检查
                    (pl.col("list_date") <= pl.lit(real_ipo_threshold))
                    # 新股票(list_date > 2022-01-01): list_date为真实IPO日，执行180天检查
                    | ((row_date_expr - pl.col("list_date")).dt.total_days() >= min_calendar_days)
                )
            )
            df = df.drop("list_date")

            # 3. 动态排除: 停牌股 (vol=0)
            if "vol" in df.columns:
                df = df.filter(pl.col("vol") > 0)

            removed = before - df.height
            if removed > 0:
                logger.info(f"  Universe filter ({freq}): {before} → {df.height} (removed {removed} ST/退市/北交所/新股/停牌)")

            return df

        except Exception as e:
            logger.warning(f"filter_universe_rows failed: {e}, skipping filter")
            if "vol" in df.columns:
                df = df.filter(pl.col("vol") > 0)
            return df

    # ================================================================
    # 辅助方法
    # ================================================================

    @staticmethod
    def _parse_filename(filename: str):
        name = filename.replace(".txt", "")
        if "#" in name:
            exchange, code = name.split("#", 1)
            return exchange.upper(), code
        return None, name

    @staticmethod
    def _read_tdx_info(filepath: Path):
        """读取TDX文件获取名称和上市日期

        前复权数据的第一行是数据最早日期(可能不是真实IPO日期)。
        对于老股票，前复权从2015年开始；对于新股票，第一行就是IPO日期。
        因此list_date是"数据中最早日期"，用于新股过滤时需结合交易天数。

        返回: (name, list_date, last_date)
        - list_date: 第一条数据日期（新股=IPO日期，老股≈2015年）
        - last_date: 最后一条数据日期（用于判断is_new_stock，替代date.today()）
        """
        try:
            with open(filepath, "r", encoding="gbk", errors="ignore") as f:
                first_line = f.readline().strip()
                lines = f.readlines()

            # Parse name: "600000 浦发银行 日线 前复权"
            m = re.match(r'(\d{6})\s+(.+?)\s+(?:日线|5分钟线|周线|月线)', first_line)
            if not m:
                return None, None, None

            name = m.group(2).replace(' ', '')
            # Remove prefixes like XD, XR, DR, N, C
            name = re.sub(r'^(XD|XR|DR|N|C)', '', name)

            # Parse list_date from first data line
            # lines[0] = header, lines[1] = first data
            list_date = None
            last_date = None
            if len(lines) >= 2:
                first_data = lines[1].strip()
                date_match = re.match(r'(\d{4}/\d{2}/\d{2})', first_data)
                if date_match:
                    list_date = datetime.strptime(date_match.group(1), "%Y/%m/%d").date()

                # Parse last_date from last non-comment data line
                for line in reversed(lines):
                    line = line.strip()
                    if line and not line.startswith("#"):
                        date_match = re.match(r'(\d{4}/\d{2}/\d{2})', line)
                        if date_match:
                            last_date = datetime.strptime(date_match.group(1), "%Y/%m/%d").date()
                        break

            return name if name else None, list_date, last_date
        except Exception:
            return None, None, None

    @staticmethod
    def _classify_board(symbol: str, exchange: str) -> str:
        """根据代码分类板块"""
        if exchange == "BJ":
            return "bj"
        if symbol.startswith("688"):
            return "star"  # 科创板
        if symbol.startswith("300"):
            return "gem"   # 创业板
        if symbol.startswith("00"):
            return "main"  # 主板
        if symbol.startswith("60"):
            return "main"  # 主板
        return "other"

    @staticmethod
    def _check_st(name: str) -> bool:
        """检查是否为ST股票"""
        if not name:
            return False
        name_upper = name.upper()
        # Match: ST, *ST, SST, S*ST, S*ST等
        return bool(re.search(r'(\*?S\s*T|S\s*\*?\s*T|SST)', name_upper))
