"""
Propagation Event Engine - ACOS 2.1
Layer 4 传播事件检测: 价格变动从龙头股向跟风股扩散的早期信号

传播事件概念:
  Day 1: 概念板块龙头股异动 (如 低空经济 的 宗申动力, 万丰奥威)
  Day 2: 同概念跟风股开始异动 (如 中信海直, 建新股份)
  Day 3: 整个概念板块爆发

Alpha 在于捕捉 Day 2 (跟风阶段), 而非 Day 1 (龙头) 或 Day 3 (太迟)

事件类型:
  - propagation_expanding: 概念板块活跃度正在扩张 (今日异动股 > 昨日异动股)
  - propagation_leader:   该股是扩张板块中的龙头
  - propagation_follower: 该股尚未异动但其板块正在扩张 → 买入信号

输入: CS因子数据 (symbol, date, close, ...) + concept_map/industry_map
输出: [date, code, event_type, event_name, intensity]
"""
from __future__ import annotations

from typing import Dict, List, Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("propagation_event_engine", "trainhub")

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

_EVENT_SCHEMA: Dict[str, pl.DataType] = {
    "date": pl.Date,
    "code": pl.Utf8,
    "event_type": pl.Utf8,
    "event_name": pl.Utf8,
    "intensity": pl.Float32,
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# 龙头异动阈值: 日涨跌幅绝对值超过此比例视为异动
DEFAULT_LEADER_MOVE_THRESHOLD: float = 0.03

# 最小板块规模: 低于此数量的板块不参与传播检测
MIN_CONCEPT_SIZE: int = 3

# 最大板块规模: 超过此数量的板块过滤掉 (过大板块噪音太多)
MAX_CONCEPT_SIZE: int = 80


class PropagationEventEngine:
    """ACOS 2.1 Propagation Event Engine

    Detects Layer 4 "Propagation Events" — when price changes spread
    from leader stocks to follower stocks within the same concept/sector.
    """

    # ==================================================================
    # Public API
    # ==================================================================

    @staticmethod
    def compute_events(
        cs_df: pl.DataFrame,
        leader_threshold: float = DEFAULT_LEADER_MOVE_THRESHOLD,
    ) -> pl.DataFrame:
        """Compute propagation events from CS data + symbol map.

        Args:
            cs_df: DataFrame with columns [symbol, date, close, ...]
                   close column is required for price change detection.
                   If 'close' is missing, will attempt to load from raw daily.
            leader_threshold: Minimum |pct_change| to count as "leader move".
                              Default 0.03 (3%).

        Returns:
            DataFrame with schema [date, code, event_type, event_name, intensity]
        """
        logger.info(f"Computing propagation events from {len(cs_df):,} rows")

        if cs_df.is_empty():
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        # Ensure close column exists
        df = PropagationEventEngine._ensure_close(cs_df)
        if df.is_empty() or "close" not in df.columns:
            logger.warning("No close prices available, cannot compute propagation events")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        # Load concept/industry grouping
        concept_df = PropagationEventEngine._load_concept_map()
        if concept_df.is_empty():
            logger.warning("No concept/industry mapping available, using code prefix fallback")
            concept_df = PropagationEventEngine._build_prefix_fallback(df)

        # Merge concept grouping into price data
        df = df.join(
            concept_df.select(["symbol", "concept"]).unique(),
            on="symbol",
            how="left",
        )

        # Fallback: assign prefix-based concept for unmatched symbols
        df = df.with_columns(
            pl.when(pl.col("concept").is_null())
            .then(
                pl.when(pl.col("symbol").str.starts_with("6"))
                .then(pl.lit("SH_MAIN"))
                .when(pl.col("symbol").str.starts_with("00"))
                .then(pl.lit("SZ_MAIN"))
                .when(pl.col("symbol").str.starts_with("30"))
                .then(pl.lit("SZ_GEM"))
                .when(pl.col("symbol").str.starts_with("68"))
                .then(pl.lit("SH_STAR"))
                .when(pl.col("symbol").str.starts_with("8"))
                .then(pl.lit("BJ_MAIN"))
                .when(pl.col("symbol").str.starts_with("4"))
                .then(pl.lit("BJ_MAIN"))
                .when(pl.col("symbol").str.starts_with("9"))
                .then(pl.lit("BJ_MAIN"))
                .otherwise(pl.lit("OTHER"))
            )
            .otherwise(pl.col("concept"))
            .alias("concept")
        )

        # Drop rows without concept
        df = df.filter(pl.col("concept").is_not_null())

        # Sort for correct rolling/shift operations
        df = df.sort(["symbol", "date"])

        # Step 1: Detect leader movement per stock per day
        df = df.with_columns([
            (pl.col("close").pct_change().over("symbol").abs() > leader_threshold)
            .cast(pl.Int32)
            .alias("leader_move"),
        ])

        # Step 2: Compute concept-level aggregation per day
        # - concept_leader_count: number of stocks with leader_move today
        # - concept_size: total stocks in concept on that day
        df = df.with_columns([
            pl.col("leader_move").sum().over(["date", "concept"]).alias("concept_leader_count"),
            pl.col("symbol").count().over(["date", "concept"]).alias("concept_size"),
        ])

        # Filter by concept size
        df = df.filter(
            (pl.col("concept_size") >= MIN_CONCEPT_SIZE)
            & (pl.col("concept_size") <= MAX_CONCEPT_SIZE)
        )

        # Step 3: Get yesterday's concept leader count (shift by 1 day per concept)
        df = df.sort(["concept", "date"]).with_columns([
            pl.col("concept_leader_count").shift(1).over("concept").alias("concept_leader_count_prev"),
        ])

        # Step 4: Detect propagation expansion
        # Propagation = today's count > yesterday's count AND yesterday's count >= 1
        df = df.with_columns([
            (
                (pl.col("concept_leader_count") > pl.col("concept_leader_count_prev"))
                & (pl.col("concept_leader_count_prev") >= 1)
            )
            .cast(pl.Int32)
            .alias("propagation_expanding"),
        ])

        # Compute propagation strength
        df = df.with_columns([
            (
                (pl.col("concept_leader_count") - pl.col("concept_leader_count_prev"))
                / (pl.col("concept_size") + 1e-8)
            )
            .clip(0.0, 1.0)
            .alias("propagation_strength"),
        ])

        # Step 5: Tag individual stocks with roles
        # - leader: stock moved today AND group is expanding
        # - follower: stock didn't move today BUT group is expanding → BUY SIGNAL
        # - early_follower: stock moved yesterday AND group is expanding today
        df = df.sort(["symbol", "date"]).with_columns([
            pl.col("leader_move").shift(1).over("symbol").alias("leader_move_prev"),
        ])

        df = df.with_columns([
            (
                (pl.col("leader_move") == 1)
                & (pl.col("propagation_expanding") == 1)
            )
            .cast(pl.Int32)
            .alias("is_leader"),
            (
                (pl.col("leader_move") == 0)
                & (pl.col("propagation_expanding") == 1)
            )
            .cast(pl.Int32)
            .alias("is_follower"),
            (
                (pl.col("leader_move_prev") == 1)
                & (pl.col("propagation_expanding") == 1)
            )
            .cast(pl.Int32)
            .alias("is_early_follower"),
        ])

        # Build output fragments
        fragments: List[pl.DataFrame] = []

        # --- propagation_expanding events ---
        expanding = df.filter(pl.col("propagation_expanding") == 1)
        if not expanding.is_empty():
            expanding_events = expanding.with_columns([
                pl.col("propagation_strength").cast(pl.Float32).alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("propagation", dtype=pl.Utf8).alias("event_type"),
                pl.lit("propagation_expanding", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])
            fragments.append(expanding_events)

        # --- propagation_leader events ---
        leaders = df.filter(pl.col("is_leader") == 1)
        if not leaders.is_empty():
            leader_events = leaders.with_columns([
                # Leader intensity: combination of move magnitude and propagation strength
                (
                    pl.col("propagation_strength") * 0.6
                    + pl.col("close").pct_change().over("symbol").abs().clip(0.0, 0.1) / 0.1 * 0.4
                )
                .cast(pl.Float32)
                .clip(0.0, 1.0)
                .alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("propagation", dtype=pl.Utf8).alias("event_type"),
                pl.lit("propagation_leader", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])
            fragments.append(leader_events)

        # --- propagation_follower events (the key BUY SIGNAL) ---
        followers = df.filter(pl.col("is_follower") == 1)
        if not followers.is_empty():
            follower_events = followers.with_columns([
                # Follower intensity: pure propagation strength (higher = more stocks moving = stronger signal)
                pl.col("propagation_strength").cast(pl.Float32).alias("intensity"),
            ]).select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
                pl.lit("propagation", dtype=pl.Utf8).alias("event_type"),
                pl.lit("propagation_follower", dtype=pl.Utf8).alias("event_name"),
                pl.col("intensity"),
            ])
            fragments.append(follower_events)

        if not fragments:
            logger.info("No propagation events detected")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        result = pl.concat(fragments, how="diagonal_relaxed").sort(
            ["date", "code", "event_name"]
        )
        # Drop rows with null intensity
        result = result.filter(pl.col("intensity").is_not_null())
        logger.info(f"Produced {len(result):,} propagation event rows")
        return result

    @staticmethod
    def save_events(events_df: pl.DataFrame) -> None:
        """Save events to parquet, partitioned by year/month.

        Args:
            events_df: DataFrame with propagation event schema
        """
        if events_df.is_empty():
            logger.warning("No propagation events to save")
            return

        df = events_df.with_columns([
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ])

        for (year, month), group in df.group_by(["year", "month"]):
            y = year if isinstance(year, int) else int(year)
            m = month if isinstance(month, int) else int(month)
            out_path = PathGuard.get_events_path(
                "propagation",
                f"year={y}/month={m:02d}/data.parquet",
            )
            PathGuard.ensure_dir(out_path.parent)
            PathGuard.write_parquet(
                group.drop(["year", "month"]),
                out_path,
                compression="zstd",
            )
            logger.info(f"Saved {len(group):,} propagation events to {out_path}")

    @staticmethod
    def load_events(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pl.DataFrame:
        """Load events from parquet partitions.

        Args:
            start_date: Start date string (YYYY-MM-DD), inclusive
            end_date: End date string (YYYY-MM-DD), inclusive

        Returns:
            DataFrame with propagation event schema
        """
        base = PathGuard.get_events_path("propagation")
        if not base.exists():
            logger.warning(f"Propagation events path does not exist: {base}")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        parquet_files = sorted(base.glob("**/data.parquet"))
        if not parquet_files:
            logger.warning("No propagation event parquet files found")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        # Filter by year/month from path if date range specified
        if start_date or end_date:
            filtered = []
            for pf in parquet_files:
                parts = pf.parts
                y_val = m_val = None
                for i, p in enumerate(parts):
                    if p.startswith("year="):
                        y_val = int(p.split("=")[1])
                        m_val = int(parts[i + 1].split("=")[1].split("/")[0])
                        break
                if y_val is None:
                    filtered.append(pf)
                    continue
                if start_date:
                    sy = int(start_date[:4])
                    sm = int(start_date[5:7]) if len(start_date) > 7 else 1
                    if (y_val, m_val) < (sy, sm):
                        continue
                if end_date:
                    ey = int(end_date[:4])
                    em = int(end_date[5:7]) if len(end_date) > 7 else 12
                    if (y_val, m_val) > (ey, em):
                        continue
                filtered.append(pf)
            parquet_files = filtered

        if not parquet_files:
            logger.info("No propagation event files in specified date range")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        dfs = [PathGuard.read_parquet(f) for f in parquet_files]
        result = pl.concat(dfs, how="diagonal_relaxed")

        # Fine-grained date filter
        if start_date:
            result = result.filter(
                pl.col("date") >= pl.lit(start_date).str.to_date()
            )
        if end_date:
            result = result.filter(
                pl.col("date") <= pl.lit(end_date).str.to_date()
            )

        logger.info(
            f"Loaded {len(result):,} propagation events from "
            f"{len(parquet_files)} partitions"
        )
        return result

    @staticmethod
    def compute_events_incremental(last_date: Optional[str] = None) -> pl.DataFrame:
        """Incrementally compute events from CS data newer than last_date.

        Processes CS data month-by-month to avoid memory issues.
        Note: Propagation detection needs the previous day's data for shift(1),
        so we always include the month prior to last_date to ensure continuity.

        Args:
            last_date: Last processed date (YYYY-MM-DD). If None, processes all.

        Returns:
            Empty DataFrame (events are saved directly per-month partition)
        """
        cs_base = PathGuard.get_cs_path("daily")
        if not cs_base.exists():
            logger.warning("CS daily path does not exist")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        parquet_files = sorted(cs_base.glob("**/data.parquet"))
        if not parquet_files:
            logger.warning("No CS daily parquet files found")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        # For propagation detection, we need the previous day's data.
        # Include one extra month before last_date for shift(1) continuity.
        if last_date:
            filtered = []
            for pf in parquet_files:
                parts = pf.parts
                for i, p in enumerate(parts):
                    if p.startswith("year="):
                        y_val = int(p.split("=")[1])
                        m_val = int(parts[i + 1].split("=")[1].split("/")[0])
                        break
                else:
                    continue
                sy = int(last_date[:4])
                sm = int(last_date[5:7]) if len(last_date) > 7 else 1
                # Include one month before for shift continuity
                pm = sm - 1
                py = sy
                if pm == 0:
                    pm = 12
                    py = sy - 1
                if (y_val, m_val) >= (py, pm):
                    filtered.append(pf)
            parquet_files = filtered

        if not parquet_files:
            logger.info("No new CS data to process for propagation events")
            return pl.DataFrame(schema=_EVENT_SCHEMA)

        # Process month-by-month to avoid memory issues
        total_rows = 0
        for pf in parquet_files:
            cs_df = PathGuard.read_parquet(pf)

            # Fine-grained date filter (keep one extra day for shift)
            if last_date:
                from datetime import timedelta
                cutoff = pl.lit(last_date).str.to_date() - timedelta(days=1)
                cs_df = cs_df.filter(pl.col("date") >= cutoff)

            if cs_df.is_empty():
                continue

            # Compute events for this month
            events_df = PropagationEventEngine.compute_events(cs_df)
            del cs_df

            if events_df.is_empty():
                continue

            # Filter out events before last_date (from overlap period)
            if last_date:
                events_df = events_df.filter(
                    pl.col("date") > pl.lit(last_date).str.to_date()
                )

            if events_df.is_empty():
                del events_df
                continue

            # Save immediately (month partition)
            PropagationEventEngine.save_events(events_df)
            total_rows += len(events_df)
            del events_df

        logger.info(
            f"Propagation event incremental computation complete: "
            f"{total_rows:,} total events"
        )
        return pl.DataFrame(schema=_EVENT_SCHEMA)

    # ==================================================================
    # Internal: Data Loading
    # ==================================================================

    @staticmethod
    def _ensure_close(cs_df: pl.DataFrame) -> pl.DataFrame:
        """Ensure the DataFrame has a 'close' column.

        If 'close' is missing, attempt to load from raw daily data and join.

        Args:
            cs_df: CS DataFrame that may or may not have 'close'

        Returns:
            DataFrame with 'close' column, or empty if unavailable
        """
        if "close" in cs_df.columns:
            return cs_df

        logger.info("CS data missing 'close' column, loading from raw daily data")

        raw_base = PathGuard.get_raw_path("daily")
        if not raw_base.exists():
            logger.warning("Raw daily path does not exist")
            return pl.DataFrame()

        # Load close prices from raw daily partitions
        # Only load partitions that overlap with cs_df dates
        if "date" not in cs_df.columns:
            logger.warning("CS data missing 'date' column")
            return pl.DataFrame()

        min_date = cs_df.select(pl.col("date").min()).item()
        max_date = cs_df.select(pl.col("date").max()).item()

        raw_files = sorted(raw_base.glob("**/data.parquet"))
        if not raw_files:
            logger.warning("No raw daily parquet files found")
            return pl.DataFrame()

        # Filter raw files by date range (rough filter by year/month path)
        close_dfs: List[pl.DataFrame] = []
        for rf in raw_files:
            parts = rf.parts
            y_val = None
            for p in parts:
                if p.startswith("year="):
                    y_val = int(p.split("=")[1])
                    break
            if y_val is None:
                continue
            if min_date and y_val < min_date.year:
                continue
            if max_date and y_val > max_date.year:
                continue

            try:
                raw_df = PathGuard.read_parquet(rf, columns=["symbol", "date", "close"])
                close_dfs.append(raw_df)
            except Exception as e:
                logger.warning(f"Error reading {rf}: {e}")

        if not close_dfs:
            logger.warning("No close price data loaded from raw daily")
            return pl.DataFrame()

        close_df = pl.concat(close_dfs, how="diagonal_relaxed")

        # Fine-grained date filter
        if min_date:
            close_df = close_df.filter(pl.col("date") >= min_date)
        if max_date:
            close_df = close_df.filter(pl.col("date") <= max_date)

        # Join close prices to CS data
        result = cs_df.join(
            close_df,
            on=["symbol", "date"],
            how="left",
        )

        null_count = result["close"].null_count()
        if null_count > 0:
            logger.info(
                f"Close prices joined: {null_count} nulls out of {len(result)} rows"
            )

        return result

    @staticmethod
    def _load_concept_map() -> pl.DataFrame:
        """Load concept/industry mapping from storage/meta/.

        Priority:
        1. concept_map.parquet (concept-level grouping)
        2. industry_map.parquet (industry-level grouping)
        3. Fallback to code prefix

        Returns:
            DataFrame with columns [symbol, concept]
        """
        # Try concept_map first
        concept_path = PathGuard.get_meta_path("concept_map.parquet")
        if PathGuard.exists(concept_path):
            try:
                df = PathGuard.read_parquet(concept_path)
                if "symbol" in df.columns and "sector_name" in df.columns:
                    result = df.select([
                        pl.col("symbol"),
                        pl.col("sector_name").alias("concept"),
                    ])
                    logger.info(
                        f"Loaded concept map: {result['concept'].n_unique()} concepts, "
                        f"{result['symbol'].n_unique()} symbols"
                    )
                    return result
            except Exception as e:
                logger.warning(f"Error loading concept_map: {e}")

        # Try industry_map
        industry_path = PathGuard.get_meta_path("industry_map.parquet")
        if PathGuard.exists(industry_path):
            try:
                df = PathGuard.read_parquet(industry_path)
                if "symbol" in df.columns and "sector_name" in df.columns:
                    result = df.select([
                        pl.col("symbol"),
                        pl.col("sector_name").alias("concept"),
                    ])
                    logger.info(
                        f"Loaded industry map: {result['concept'].n_unique()} industries, "
                        f"{result['symbol'].n_unique()} symbols"
                    )
                    return result
            except Exception as e:
                logger.warning(f"Error loading industry_map: {e}")

        logger.warning("No concept/industry map available")
        return pl.DataFrame(schema={"symbol": pl.Utf8, "concept": pl.Utf8})

    @staticmethod
    def _build_prefix_fallback(df: pl.DataFrame) -> pl.DataFrame:
        """Build concept grouping from stock code prefix as fallback.

        SH6xx → SH_MAIN (上海主板)
        SZ00x → SZ_MAIN (深圳主板)
        SZ30x → SZ_GEM  (创业板)
        SH68x → SH_STAR (科创板)
        BJ8xx/4xx/9xx → BJ_MAIN (北交所)

        Args:
            df: DataFrame with 'symbol' column

        Returns:
            DataFrame with columns [symbol, concept]
        """
        symbols = df.select("symbol").unique()
        result = symbols.with_columns(
            pl.when(pl.col("symbol").str.starts_with("6"))
            .then(pl.lit("SH_MAIN"))
            .when(pl.col("symbol").str.starts_with("00"))
            .then(pl.lit("SZ_MAIN"))
            .when(pl.col("symbol").str.starts_with("30"))
            .then(pl.lit("SZ_GEM"))
            .when(pl.col("symbol").str.starts_with("68"))
            .then(pl.lit("SH_STAR"))
            .when(pl.col("symbol").str.starts_with("8"))
            .then(pl.lit("BJ_MAIN"))
            .when(pl.col("symbol").str.starts_with("4"))
            .then(pl.lit("BJ_MAIN"))
            .when(pl.col("symbol").str.starts_with("9"))
            .then(pl.lit("BJ_MAIN"))
            .otherwise(pl.lit("OTHER"))
            .alias("concept")
        )
        logger.info(f"Built prefix fallback: {result['concept'].n_unique()} groups")
        return result

    # ==================================================================
    # Stats
    # ==================================================================

    @staticmethod
    def stats() -> Dict:
        """Return statistics about stored propagation events.

        Returns:
            Dict with stats
        """
        base = PathGuard.get_events_path("propagation")
        result: Dict = {
            "partition_count": 0,
            "total_records": 0,
            "event_names": {
                "propagation_expanding": 0,
                "propagation_leader": 0,
                "propagation_follower": 0,
            },
        }

        if not base.exists():
            return result

        parquet_files = sorted(base.glob("**/data.parquet"))
        result["partition_count"] = len(parquet_files)

        total = 0
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(pf, columns=["date", "event_name"])
                total += len(df)
            except Exception as e:
                logger.warning(f"Error reading {pf}: {e}")

        result["total_records"] = total
        return result
