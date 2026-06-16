"""Index Raw Engine — 指数原始数据转换引擎。

通达信指数日线txt → 标准化parquet

流程:
1. 读取 /home/falltree/tdxraw/index_daily/*.txt
2. GBK解码，解析7列（日期/开盘/最高/最低/收盘/成交量/成交额）
3. 单位转换：成交量/100（股→手），成交额/10000（元→万元）
4. 流式按月分区写入 storage/raw/index_daily/
5. 增量更新：只追加新日期数据
"""
import polars as pl
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import defaultdict

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("index_raw_engine", "datahub")

TDX_INDEX_PATH = Path("/home/falltree/tdxraw/index_daily")


class IndexRawEngine:
    """指数原始数据转换引擎"""

    @classmethod
    def rebuild(cls) -> Dict:
        """全量重建指数raw数据（流式按月分区写入）。"""
        logger.info("Index Raw Engine: rebuild started")

        files = sorted(TDX_INDEX_PATH.glob("*.txt"))
        if not files:
            logger.warning("No index files found")
            return {"status": "error", "message": "no index files"}

        output_dir = PathGuard.get_project_root() / "storage" / "raw" / "index_daily"
        PathGuard.ensure_dir(output_dir)

        month_buffers: Dict[Tuple[int, int], List] = defaultdict(list)
        parsed = 0
        skipped = 0
        all_codes = set()
        global_min_date = None
        global_max_date = None
        total_rows = 0

        for txt_file in files:
            rows = cls._parse_index_file_rows(txt_file)
            if not rows:
                skipped += 1
                continue

            parsed += 1
            code = rows[0]["index_code"]
            all_codes.add(code)

            for row in rows:
                y, m = row["_year"], row["_month"]
                month_buffers[(y, m)].append({
                    "date": row["date"],
                    "index_code": row["index_code"],
                    "index_name": row["index_name"],
                    "open": row["open"],
                    "high": row["high"],
                    "low": row["low"],
                    "close": row["close"],
                    "volume": row["volume"],
                    "amount": row["amount"],
                    "year": y,
                    "month": m,
                })
                total_rows += 1
                d = row["date"]
                if global_min_date is None or d < global_min_date:
                    global_min_date = d
                if global_max_date is None or d > global_max_date:
                    global_max_date = d

        if not month_buffers:
            logger.warning("No valid index data parsed")
            return {"status": "error", "message": "no valid data"}

        for (y, m), rows in sorted(month_buffers.items()):
            month_df = pl.DataFrame(rows)
            part_dir = output_dir / f"year={y}" / f"month={m:02d}"
            PathGuard.ensure_dir(part_dir)
            PathGuard.write_parquet(month_df, part_dir / "data.parquet")

        n_indices = len(all_codes)
        logger.info(f"Index Raw Engine: rebuild complete - {n_indices} indices, "
                     f"{total_rows} rows, {global_min_date} ~ {global_max_date}")

        return {
            "status": "ok",
            "n_indices": n_indices,
            "n_rows": total_rows,
            "date_range": (str(global_min_date), str(global_max_date)),
            "parsed": parsed,
            "skipped": skipped,
        }

    @classmethod
    def update(cls, last_date: str = None) -> Dict:
        """增量更新指数raw数据。"""
        logger.info("Index Raw Engine: update started")

        output_dir = PathGuard.get_project_root() / "storage" / "raw" / "index_daily"
        if not output_dir.exists():
            logger.info("No existing index raw data, running rebuild instead")
            return cls.rebuild()

        existing_max = cls._get_max_date(output_dir)
        if existing_max is None:
            return cls.rebuild()

        start_date = existing_max
        logger.info(f"Index Raw Engine: updating from {start_date}")

        files = sorted(TDX_INDEX_PATH.glob("*.txt"))
        all_dfs = []

        for txt_file in files:
            df = cls._parse_index_file(txt_file, start_date=start_date)
            if df is None or df.is_empty():
                continue
            all_dfs.append(df)

        if not all_dfs:
            logger.info("Index Raw Engine: no new data to update")
            return {"status": "ok", "n_new_rows": 0}

        new_data = pl.concat(all_dfs, how="diagonal_relaxed")
        cls._merge_incremental(new_data, output_dir)

        n_new = new_data.height
        logger.info(f"Index Raw Engine: update complete - {n_new} new rows")

        return {"status": "ok", "n_new_rows": n_new}

    @classmethod
    def _parse_index_file_rows(cls, file_path: Path) -> List[Dict]:
        """解析单个指数txt文件为行列表（用于流式写入）。"""
        try:
            with open(file_path, "r", encoding="gbk", errors="ignore") as f:
                lines = f.readlines()
        except Exception as e:
            logger.warning(f"Failed to read {file_path.name}: {e}")
            return []

        if len(lines) < 3:
            return []

        header_line = lines[0].strip()
        parts = header_line.split()
        if len(parts) < 2:
            return []

        index_code = parts[0]
        index_name = parts[1]

        rows = []
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            if ',' in line:
                cols = line.split(',')
            else:
                cols = line.split()
            if len(cols) < 7:
                continue
            try:
                trade_date = datetime.strptime(cols[0], "%Y/%m/%d").date()
                rows.append({
                    "date": trade_date,
                    "index_code": index_code,
                    "index_name": index_name,
                    "open": float(cols[1]),
                    "high": float(cols[2]),
                    "low": float(cols[3]),
                    "close": float(cols[4]),
                    "volume": round(float(cols[5]) / 100),
                    "amount": round(float(cols[6]) / 10000),
                    "_year": trade_date.year,
                    "_month": trade_date.month,
                })
            except (ValueError, IndexError):
                continue

        return rows

    @classmethod
    def _parse_index_file(cls, file_path: Path,
                          start_date: str = None) -> Optional[pl.DataFrame]:
        """解析单个指数txt文件。"""
        try:
            with open(file_path, "r", encoding="gbk", errors="ignore") as f:
                lines = f.readlines()
        except Exception as e:
            logger.warning(f"Failed to read {file_path.name}: {e}")
            return None

        if len(lines) < 3:
            return None

        header_line = lines[0].strip()
        parts = header_line.split()
        if len(parts) < 2:
            return None

        index_code = parts[0]
        index_name = parts[1]

        rows = []
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            if ',' in line:
                cols = line.split(',')
            else:
                cols = line.split()
            if len(cols) < 7:
                continue
            try:
                trade_date = datetime.strptime(cols[0], "%Y/%m/%d").date()
                if start_date and str(trade_date) <= start_date:
                    continue
                rows.append({
                    "date": trade_date,
                    "index_code": index_code,
                    "index_name": index_name,
                    "open": float(cols[1]),
                    "high": float(cols[2]),
                    "low": float(cols[3]),
                    "close": float(cols[4]),
                    "volume": round(float(cols[5]) / 100),
                    "amount": round(float(cols[6]) / 10000),
                })
            except (ValueError, IndexError):
                continue

        if not rows:
            return None

        df = pl.DataFrame(rows)
        df = df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ])

        return df

    @classmethod
    def _get_max_date(cls, output_dir: Path) -> Optional[str]:
        """获取已有数据的最大日期。"""
        parquet_files = list(output_dir.rglob("data.parquet"))
        if not parquet_files:
            return None

        max_date = None
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(str(pf), columns=["date"])
                if df.height > 0:
                    d = df["date"].max()
                    if max_date is None or d > max_date:
                        max_date = d
            except Exception:
                continue

        return str(max_date) if max_date else None

    @classmethod
    def _merge_incremental(cls, new_data: pl.DataFrame, output_dir: Path):
        """合并增量数据到已有分区。"""
        months = new_data.select(["year", "month"]).unique().sort(["year", "month"])

        for row in months.iter_rows():
            y, m = int(row[0]), int(row[1])
            month_new = new_data.filter(
                (pl.col("year") == y) & (pl.col("month") == m)
            )
            part_dir = output_dir / f"year={y}" / f"month={m:02d}"
            parquet_file = part_dir / "data.parquet"

            if parquet_file.exists():
                try:
                    existing = PathGuard.read_parquet(str(parquet_file))
                    combined = pl.concat([existing, month_new], how="diagonal_relaxed")
                    combined = combined.unique(subset=["date", "index_code"])
                    combined = combined.sort(["date", "index_code"])
                    PathGuard.ensure_dir(part_dir)
                    PathGuard.write_parquet(combined, parquet_file)
                except Exception as e:
                    logger.warning(f"Merge failed for {y}-{m:02d}: {e}")
                    PathGuard.ensure_dir(part_dir)
                    PathGuard.write_parquet(month_new, parquet_file)
            else:
                PathGuard.ensure_dir(part_dir)
                PathGuard.write_parquet(month_new, parquet_file)

    @classmethod
    def load_index_data(cls, index_code: str = None,
                        start_date: str = None,
                        end_date: str = None) -> Optional[pl.DataFrame]:
        """加载指数raw数据。"""
        output_dir = PathGuard.get_project_root() / "storage" / "raw" / "index_daily"
        if not output_dir.exists():
            return None

        parquet_files = sorted(output_dir.rglob("data.parquet"))
        if not parquet_files:
            return None

        dfs = []
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(str(pf))
                dfs.append(df)
            except Exception:
                continue

        if not dfs:
            return None

        combined = pl.concat(dfs, how="diagonal_relaxed")

        if index_code:
            combined = combined.filter(pl.col("index_code") == index_code)

        if start_date:
            sd = cls._parse_date(start_date)
            if sd:
                combined = combined.filter(pl.col("date") >= sd)

        if end_date:
            ed = cls._parse_date(end_date)
            if ed:
                combined = combined.filter(pl.col("date") <= ed)

        return combined.sort(["index_code", "date"])

    @classmethod
    def load_index_catalog(cls) -> Optional[pl.DataFrame]:
        """加载指数目录（code+name+type），不加载全部数据。"""
        output_dir = PathGuard.get_project_root() / "storage" / "raw" / "index_daily"
        if not output_dir.exists():
            return None

        parquet_files = sorted(output_dir.rglob("data.parquet"))
        if not parquet_files:
            return None

        dfs = []
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(str(pf), columns=["index_code", "index_name"])
                dfs.append(df)
            except Exception:
                continue

        if not dfs:
            return None

        combined = pl.concat(dfs, how="diagonal_relaxed")
        catalog = combined.unique(subset=["index_code"]).sort("index_code")
        return catalog

    @classmethod
    def _parse_date(cls, date_str: str):
        """解析日期字符串为date对象。"""
        from datetime import date as dt_date
        try:
            if len(date_str) == 8 and date_str.isdigit():
                return dt_date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
            return dt_date.fromisoformat(date_str)
        except (ValueError, IndexError):
            return None
