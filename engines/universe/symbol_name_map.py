import re
from pathlib import Path
from typing import Dict, Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("symbol_name_map", "datahub")

TDX_DAILY_DIR = Path("/home/falltree/tdxraw/daily")


class SymbolNameMap:
    _instance = None
    _name_map: Dict[str, str] = {}
    _loaded: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def load(cls, force_rebuild: bool = False) -> None:
        if cls._loaded and not force_rebuild:
            return

        cache_path = PathGuard.get_meta_path("symbol_name_map.parquet")
        if not force_rebuild and PathGuard.exists(cache_path):
            try:
                df = PathGuard.read_parquet(cache_path)
                cls._name_map = dict(zip(df["symbol"].to_list(), df["name"].to_list()))
                cls._loaded = True
                logger.info(f"Loaded {len(cls._name_map)} symbol names from cache")
                return
            except Exception:
                pass

        cls._rebuild_from_tdx()
        cls._save_cache()
        cls._loaded = True

    @classmethod
    def get_name(cls, symbol: str) -> str:
        cls.load()
        return cls._name_map.get(symbol, symbol)

    @classmethod
    def get_name_map(cls) -> Dict[str, str]:
        cls.load()
        return cls._name_map.copy()

    @classmethod
    def join_names(cls, df: pl.DataFrame, symbol_col: str = "symbol") -> pl.DataFrame:
        cls.load()

        if symbol_col not in df.columns:
            return df

        if "name" in df.columns:
            return df

        symbols = df[symbol_col].to_list()
        names = [cls._name_map.get(s, s) for s in symbols]
        return df.with_columns(pl.Series("name", names))

    @classmethod
    def rebuild(cls) -> int:
        cls._rebuild_from_tdx()
        cls._save_cache()
        cls._loaded = True
        return len(cls._name_map)

    @classmethod
    def _rebuild_from_tdx(cls):
        cls._name_map = {}

        # 优先从"全部A股"文件读取名称（名称完整，无XD/XR截断问题）
        # 通达信日线文件头部名称字段为8字节固定宽度，XD/XR/DR前缀会截断名称
        # 全部A股文件的名称字段更宽，不会截断
        bk_dir = Path("/home/falltree/tdxraw/bk")
        if bk_dir.exists():
            bk_files = sorted(bk_dir.glob("全部*.txt"))
            if bk_files:
                # 使用最新的文件
                latest_bk = bk_files[-1]
                try:
                    cls._read_names_from_bk(latest_bk)
                    logger.info(f"Loaded {len(cls._name_map)} names from {latest_bk.name}")
                except Exception as e:
                    logger.warning(f"Failed to read BK file: {e}")

        # 用日线文件补充BK文件中没有的股票
        if TDX_DAILY_DIR.exists():
            txt_files = list(TDX_DAILY_DIR.glob("*.txt"))
            added = 0
            for txt_file in txt_files:
                try:
                    exchange, symbol_code = cls._parse_filename(txt_file.name)
                    if not symbol_code:
                        continue
                    if symbol_code in cls._name_map:
                        continue
                    name = cls._read_name_from_tdx(txt_file)
                    if name:
                        cls._name_map[symbol_code] = name
                        added += 1
                except Exception:
                    continue
            if added > 0:
                logger.info(f"Added {added} names from TDX daily files")

        logger.info(f"Built name map: {len(cls._name_map)} symbols")

    @classmethod
    def _read_names_from_bk(cls, bk_file: Path):
        """从'全部A股'文件读取股票名称。

        处理XD/XR/DR截断问题：
        - 通达信名称字段8字节固定宽度，XD/XR/DR前缀会挤掉末尾字符
        - 例如：XD兴业银（截断）→ 兴业银行（完整）
        - 策略：遍历所有BK文件，优先使用非XD/XR/DR的完整名称
        - 如果只有XD版本，保留原始名称（如 XD兴业银），不做截断
        """
        bk_dir = bk_file.parent
        bk_files = sorted(bk_dir.glob("全部*.txt"))

        # 两轮扫描：
        # 第一轮：收集所有非XD/XR/DR的名称（完整名称）
        # 第二轮：用XD/XR/DR名称补充没有完整名称的股票
        clean_names = {}  # code → name (非XD/XR/DR)
        xd_names = {}     # code → name (带XD/XR/DR前缀)

        for f in reversed(bk_files):
            try:
                with open(f, "r", encoding="gbk", errors="ignore") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        # 全部A股文件使用制表符分隔
                        parts = line.split('\t')
                        if len(parts) < 2:
                            continue
                        code = parts[0].strip()
                        name = parts[1].strip()
                        if code == "代码" or not code.isdigit():
                            continue

                        has_xd_prefix = any(name.startswith(p) for p in ('XD', 'XR', 'DR'))

                        if has_xd_prefix:
                            # XD/XR/DR版本：名称可能被截断，仅作备选
                            if code not in xd_names:
                                xd_names[code] = name
                        else:
                            # 非XD版本：完整名称，优先使用
                            if code not in clean_names:
                                clean_names[code] = name
            except Exception:
                continue

        # 合并：优先使用完整名称，其次使用XD版本（保留原始，不去除前缀）
        for code, name in clean_names.items():
            cls._name_map[code] = name
        for code, name in xd_names.items():
            if code not in cls._name_map:
                cls._name_map[code] = name

    @classmethod
    def _parse_filename(cls, filename: str):
        name = filename.replace(".txt", "")
        if "#" in name:
            exchange, code = name.split("#", 1)
            return exchange.upper(), code
        return None, name

    @classmethod
    def _read_name_from_tdx(cls, filepath: Path) -> Optional[str]:
        try:
            with open(filepath, "r", encoding="gbk", errors="ignore") as f:
                first_line = f.readline().strip()

            m = re.match(r'\d{6}\s+(.+?)\s+(?:日线|5分钟线|周线|月线)', first_line)
            if not m:
                return None

            name = m.group(1).replace(' ', '')
            # 不去除XD/XR/DR前缀——保留原始名称，避免截断后信息丢失
            # 例如：XD兴业银 比 兴业银 更好（至少知道是除权日）
            return name if name else None

        except Exception:
            return None

    @classmethod
    def _save_cache(cls):
        if not cls._name_map:
            return

        df = pl.DataFrame({
            "symbol": list(cls._name_map.keys()),
            "name": list(cls._name_map.values()),
        })

        cache_path = PathGuard.get_meta_path("symbol_name_map.parquet")
        PathGuard.ensure_dir(cache_path.parent)
        PathGuard.write_parquet(df, cache_path)
        logger.info(f"Saved {len(df)} symbol names to cache")
