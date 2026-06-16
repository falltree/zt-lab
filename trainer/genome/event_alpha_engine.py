"""
Event Alpha Engine - ACOS 3.0 事件驱动Alpha引擎

正确流程:
  Event → 正IC事件筛选 → Combo发现 → Genome → Embryo → Species → Regime预测

核心逻辑:
  1. 从4层事件中计算每个事件类型的IC (Spearman rank IC vs fwd_ret_5d)
  2. 筛选正IC事件 (IC > 0 且 stability > 50%)
  3. 发现事件Combo (2-3个事件AND, combo IC > 单事件IC)
  4. Genome = 正IC事件组合 (单事件或Combo)
  5. Embryo = 正IC Genome组合 (2-3个Genome OR)
  6. Species = 适应特定市场Regime的Embryo
  7. 预测: 检测事件 → 识别Regime → 选择Species → 计算alpha_score → 排名

alpha_score = Σ(event_ic × event_intensity) for all active events in species

关键区别于旧系统:
  - 旧: factor_value × weight → rank (因子绝对值排名)
  - 新: event_ic × event_intensity → rank (事件信号驱动)
  - 旧: 确认事件为主 (价格已变才触发)
  - 新: 临界事件为主 (价格未变但因子状态已变)

4层事件架构:
  Layer 1: State Event    — 因子当前状态 (是什么)
  Layer 2: Transition Event — 状态转变 (正在改变什么)
  Layer 3: Critical Event — 临界信号 (即将发生什么) ← 核心Alpha来源
  Layer 4: Propagation Event — 传播信号 (是否开始扩散)

性能优化:
  - 事件以宽格式计算 (date, code, event_1, event_2, ...)
  - 避免长格式82.5M行的melt+pivot开销
  - IC计算直接在宽格式上进行
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple
from itertools import combinations
from datetime import datetime, timedelta

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("event_alpha_engine", "trainhub")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# IC筛选阈值
IC_THRESHOLD = 0.005        # 最低IC绝对值
STABILITY_THRESHOLD = 0.45  # IC正率最低值
MIN_SUPPORT = 20            # 最少有效天数

# Combo筛选阈值
COMBO_IC_THRESHOLD = 0.005
COMBO_LIFT_THRESHOLD = 1.0  # combo IC / avg single IC > 1.0

# Genome/Embryo上限
MAX_GENOMES = 100
MAX_EMBRYOS = 50
MAX_SPECIES = 20

# Walk-forward参数
WF_TRAIN_DAYS = 500   # 训练窗口
WF_TEST_DAYS = 60     # 测试窗口
WF_STEP_DAYS = 30     # 步进天数

# ---------------------------------------------------------------------------
# Schema definitions
# ---------------------------------------------------------------------------

_EVENT_IC_SCHEMA = {
    "event_name": pl.Utf8,
    "ic": pl.Float64,
    "stability": pl.Float64,
    "support": pl.Int64,
    "layer": pl.Utf8,
    "direction": pl.Utf8,  # "bull" / "bear" / "neutral"
}

_GENOME_SCHEMA = {
    "genome_id": pl.Utf8,
    "event_set": pl.Utf8,      # +分隔的事件名
    "ic": pl.Float64,
    "stability": pl.Float64,
    "support": pl.Int64,
    "lift": pl.Float64,        # vs 单事件平均IC
    "fitness": pl.Float64,
    "n_events": pl.Int32,
    "direction": pl.Utf8,
}

_EMBRYO_SCHEMA = {
    "embryo_id": pl.Utf8,
    "genome_ids": pl.Utf8,     # +分隔的genome_id
    "event_union": pl.Utf8,    # 所有事件的并集
    "combined_ic": pl.Float64,
    "regime_affinity": pl.Utf8,  # bull/bear/sideways/volatile
    "fitness": pl.Float64,
}

_SPECIES_SCHEMA = {
    "species_id": pl.Utf8,
    "embryo_id": pl.Utf8,
    "regime": pl.Utf8,
    "event_set": pl.Utf8,      # 该物种使用的所有事件
    "event_ic_map": pl.Utf8,   # JSON: event_name -> ic
    "survival_score": pl.Float64,
    "performance_score": pl.Float64,
    "fitness": pl.Float64,
    "active": pl.Boolean,
}

# ---------------------------------------------------------------------------
# Direction inference from event name
# ---------------------------------------------------------------------------

_BULL_KEYWORDS = [
    "oversold", "bounce", "decel_bull", "div_build_bull", "sync_bull",
    "compression_setup", "expanding", "follower", "leader",
    "POSITIVE", "RISING", "STRONG", "BULLISH", "SURGE", "ABOVE",
    "RECOVERING", "TRENDING",  # pdi>mdi
]

_BEAR_KEYWORDS = [
    "overbought", "collapse", "decel_bear", "div_build_bear", "sync_bear",
    "NEGATIVE", "FALLING", "WEAK", "BEARISH", "DRY", "BELOW",
    "EXHAUSTING", "DECLINE", "EXTREME_HIGH", "SQUEEZE",
]


def _infer_direction(event_name: str) -> str:
    """从事件名推断方向 (bull/bear/neutral)"""
    ev_lower = event_name.lower()
    for kw in _BULL_KEYWORDS:
        if kw.lower() in ev_lower:
            return "bull"
    for kw in _BEAR_KEYWORDS:
        if kw.lower() in ev_lower:
            return "bear"
    return "neutral"


def _infer_layer(event_name: str) -> str:
    """从事件名推断层级"""
    if event_name.startswith("L3_"):
        return "L3"
    if event_name.startswith("L4_"):
        return "L4"
    return "L1L2"


class EventAlphaEngine:
    """ACOS 3.0 事件驱动Alpha引擎

    正确流程: Event → 正IC事件 → Combo → Genome → Embryo → Species → Regime预测

    关键改进:
    - 事件从CS数据直接计算(宽格式), 不依赖磁盘预计算
    - Layer 3 Critical Event使用LEADING信号(非确认信号)
    - alpha_score = Σ(event_ic × event_intensity), 替代因子绝对值排名
    """

    # ================================================================
    # Public API: Full Pipeline
    # ================================================================

    def discover_and_build(self) -> None:
        """完整发现和构建管线

        1. 加载CS数据 + 计算前向收益
        2. 从CS数据计算4层事件(宽格式)
        3. 计算事件IC
        4. 筛选正IC事件
        5. 发现Combo
        6. 构建Genome
        7. 构建Embryo
        8. 构建Species
        9. 保存结果
        """
        logger.info("=" * 60)
        logger.info("Event Alpha Engine - ACOS 3.0 Full Pipeline")
        logger.info("=" * 60)

        # Step 1: 加载数据
        cs_df = self._load_cs_with_returns()
        if cs_df.is_empty():
            logger.error("No CS data available")
            return

        # Step 2: 计算4层事件(宽格式)
        logger.info("Step 2: Computing 4-layer events from CS data...")
        events_wide = self._compute_events_wide(cs_df)
        event_cols = [c for c in events_wide.columns if c not in ("date", "code")]
        logger.info(f"  Events computed: {len(event_cols)} event types, "
                    f"{events_wide.height} rows")

        if not event_cols:
            logger.error("No events available")
            return

        # Step 3: 计算事件IC (宽格式直接计算)
        logger.info("Step 3: Computing event IC from wide format...")
        event_ic_df = self._compute_all_event_ic(events_wide, cs_df)
        logger.info(f"  Event IC computed: {event_ic_df.height} event types")

        # Step 4: 筛选正IC事件
        logger.info("Step 4: Screening positive IC events...")
        positive_ic_events = self._screen_positive_ic_events(event_ic_df)
        logger.info(f"  Positive IC events: {positive_ic_events.height}")

        if positive_ic_events.height == 0:
            logger.warning("No positive IC events found, cannot build genomes")
            self._save_event_ic(event_ic_df)
            return

        # Step 5: 发现Combo (宽格式)
        logger.info("Step 5: Discovering event combos...")
        combo_df = self._discover_combos(positive_ic_events, events_wide, cs_df)
        logger.info(f"  Combos discovered: {combo_df.height}")

        # Step 6: 构建Genome
        logger.info("Step 6: Building genomes...")
        genome_df = self._build_genomes(positive_ic_events, combo_df)
        logger.info(f"  Genomes built: {genome_df.height}")

        # Step 7: 构建Embryo
        logger.info("Step 7: Building embryos...")
        embryo_df = self._build_embryos(genome_df)
        logger.info(f"  Embryos built: {embryo_df.height}")

        # Step 8: 构建Species
        logger.info("Step 8: Building species...")
        species_df = self._build_species(embryo_df)
        logger.info(f"  Species built: {species_df.height}")

        # Step 9: 保存
        self._save_event_ic(event_ic_df)
        self._save_genomes(genome_df)
        self._save_embryos(embryo_df)
        self._save_species(species_df)

        logger.info("=" * 60)
        logger.info("Event Alpha Engine pipeline complete!")
        logger.info(f"  Events evaluated: {event_ic_df.height}")
        logger.info(f"  Positive IC events: {positive_ic_events.height}")
        logger.info(f"  Combos: {combo_df.height}")
        logger.info(f"  Genomes: {genome_df.height}")
        logger.info(f"  Embryos: {embryo_df.height}")
        logger.info(f"  Species: {species_df.height}")
        logger.info("=" * 60)

    # ================================================================
    # Public API: Prediction
    # ================================================================

    def predict(self, date_str: str, top_n: int = 20) -> pl.DataFrame:
        """事件驱动预测: 检测事件 → 识别Regime → 选择Species → 排名

        Args:
            date_str: 预测日期 (YYYY-MM-DD)
            top_n: 返回Top N股票

        Returns:
            DataFrame with [symbol, alpha_score, rank, active_events, species_id]
        """
        # 加载Species
        species_df = self._load_species()
        if species_df.is_empty() or species_df.filter(pl.col("active")).is_empty():
            logger.warning("No active species available, using fallback")
            return self._predict_fallback(date_str, top_n)

        # 加载当日CS数据 (需要lookback来计算事件)
        cs_df = self._load_cs_for_events(date_str, lookback_days=180)
        if cs_df.is_empty():
            logger.warning(f"No CS data for {date_str}")
            return self._predict_fallback(date_str, top_n)

        # 只保留当日数据用于排名
        day_cs = cs_df.filter(
            pl.col("date") == pl.lit(date_str).str.to_date()
        )
        if day_cs.is_empty():
            return self._predict_fallback(date_str, top_n)

        # 识别Regime
        regime = self._detect_regime(cs_df, date_str)
        logger.info(f"Detected regime: {regime}")

        # 选择适配Regime的Species
        active_species = species_df.filter(
            pl.col("active") & (pl.col("regime") == regime)
        )
        if active_species.is_empty():
            # Fallback: 使用所有active species
            active_species = species_df.filter(pl.col("active"))

        if active_species.is_empty():
            return self._predict_fallback(date_str, top_n)

        # 从CS数据计算当日事件(宽格式)
        events_wide = self._compute_events_wide(cs_df)
        day_events = events_wide.filter(
            pl.col("date") == pl.lit(date_str).str.to_date()
        )

        if day_events.is_empty():
            logger.warning(f"No events for {date_str}")
            return self._predict_fallback(date_str, top_n)

        # 为每只股票计算事件驱动alpha_score
        alpha_scores = self._compute_alpha_scores(day_cs, day_events, active_species)

        # 排名选股
        result = alpha_scores.sort("alpha_score", descending=True).head(top_n)
        result = result.with_columns(
            pl.arange(1, result.height + 1).alias("rank")
        )

        logger.info(f"Predicted top {result.height} stocks for {date_str}")
        return result

    # ================================================================
    # Internal: Data Loading
    # ================================================================

    def _load_cs_with_returns(self, years: int = 2) -> pl.DataFrame:
        """加载CS数据并计算前向收益"""
        cs_base = PathGuard.get_cs_path("daily")
        if not cs_base.exists():
            return pl.DataFrame()

        # 加载最近N年数据
        parquet_files = sorted(cs_base.glob("**/data.parquet"))
        if not parquet_files:
            return pl.DataFrame()

        cutoff_year = datetime.now().year - years
        recent_files = [
            f for f in parquet_files
            if any(p.startswith("year=") and int(p.split("=")[1]) >= cutoff_year
                   for p in f.parts)
        ]
        if not recent_files:
            recent_files = parquet_files[-24:]  # fallback

        dfs = []
        for f in recent_files:
            try:
                df = PathGuard.read_parquet(f)
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Error reading {f}: {e}")

        if not dfs:
            return pl.DataFrame()

        cs_df = pl.concat(dfs, how="diagonal_relaxed")

        # 确保有close列
        if "close" not in cs_df.columns:
            raw_base = PathGuard.get_raw_path("daily")
            if raw_base.exists():
                raw_files = sorted(raw_base.glob("**/data.parquet"))[-24:]
                close_dfs = []
                for rf in raw_files:
                    try:
                        rdf = PathGuard.read_parquet(rf, columns=["symbol", "date", "close"])
                        close_dfs.append(rdf)
                    except Exception:
                        pass
                if close_dfs:
                    close_df = pl.concat(close_dfs, how="diagonal_relaxed")
                    cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")

        if "close" not in cs_df.columns:
            logger.error("No close prices available")
            return pl.DataFrame()

        # 计算前向收益
        cs_df = cs_df.sort(["symbol", "date"])
        cs_df = cs_df.with_columns([
            (pl.col("close").shift(-5).over("symbol") / pl.col("close") - 1)
            .alias("fwd_ret_5d"),
            (pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1)
            .alias("fwd_ret_1d"),
        ])

        logger.info(f"Loaded CS data: {cs_df.height} rows, "
                    f"date range: {cs_df['date'].min()} ~ {cs_df['date'].max()}")
        return cs_df

    def _load_cs_for_date(self, date_str: str) -> pl.DataFrame:
        """加载指定日期的CS数据"""
        cs_base = PathGuard.get_cs_path("daily")
        if not cs_base.exists():
            return pl.DataFrame()

        dt = datetime.strptime(date_str, "%Y-%m-%d")
        partition = cs_base / f"year={dt.year}" / f"month={dt.month:02d}" / "data.parquet"

        if not partition.exists():
            return pl.DataFrame()

        cs_df = PathGuard.read_parquet(partition)
        cs_df = cs_df.filter(pl.col("date") == pl.lit(date_str).str.to_date())

        # 确保有close
        if "close" not in cs_df.columns:
            raw_base = PathGuard.get_raw_path("daily")
            raw_part = raw_base / f"year={dt.year}" / f"month={dt.month:02d}" / "data.parquet"
            if raw_part.exists():
                raw_df = PathGuard.read_parquet(raw_part, columns=["symbol", "date", "close"])
                cs_df = cs_df.join(raw_df, on=["symbol", "date"], how="left")

        return cs_df

    def _load_cs_for_events(self, date_str: str, lookback_days: int = 180) -> pl.DataFrame:
        """加载指定日期前N天的CS数据, 用于事件计算(需要滚动窗口)

        Args:
            date_str: 目标日期
            lookback_days: 回看天数(默认180天, 足够120日滚动窗口)
        """
        cs_base = PathGuard.get_cs_path("daily")
        if not cs_base.exists():
            return pl.DataFrame()

        dt = datetime.strptime(date_str, "%Y-%m-%d")
        cutoff = dt - timedelta(days=lookback_days)

        # 加载覆盖cutoff到dt的所有月份分区
        parquet_files = sorted(cs_base.glob("**/data.parquet"))
        if not parquet_files:
            return pl.DataFrame()

        relevant_files = []
        for pf in parquet_files:
            parts = pf.parts
            y_val = m_val = None
            for i, p in enumerate(parts):
                if p.startswith("year="):
                    y_val = int(p.split("=")[1])
                    m_val = int(parts[i + 1].split("=")[1].split("/")[0])
                    break
            if y_val is None:
                continue
            # 粗略过滤: 月份分区与日期范围有交集
            if (y_val, m_val) >= (cutoff.year, cutoff.month) and \
               (y_val, m_val) <= (dt.year, dt.month):
                relevant_files.append(pf)

        if not relevant_files:
            return pl.DataFrame()

        dfs = []
        for f in relevant_files:
            try:
                df = PathGuard.read_parquet(f)
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Error reading {f}: {e}")

        if not dfs:
            return pl.DataFrame()

        cs_df = pl.concat(dfs, how="diagonal_relaxed")
        cs_df = cs_df.filter(
            (pl.col("date") >= cutoff) & (pl.col("date") <= dt)
        )

        # 确保有close
        if "close" not in cs_df.columns:
            raw_base = PathGuard.get_raw_path("daily")
            if raw_base.exists():
                raw_files = sorted(raw_base.glob("**/data.parquet"))
                raw_relevant = []
                for rf in raw_files:
                    parts = rf.parts
                    for i, p in enumerate(parts):
                        if p.startswith("year="):
                            y_val = int(p.split("=")[1])
                            m_val = int(parts[i + 1].split("=")[1].split("/")[0])
                            break
                    else:
                        continue
                    if (y_val, m_val) >= (cutoff.year, cutoff.month) and \
                       (y_val, m_val) <= (dt.year, dt.month):
                        raw_relevant.append(rf)
                if raw_relevant:
                    close_dfs = []
                    for rf in raw_relevant:
                        try:
                            rdf = PathGuard.read_parquet(rf, columns=["symbol", "date", "close"])
                            close_dfs.append(rdf)
                        except Exception:
                            pass
                    if close_dfs:
                        close_df = pl.concat(close_dfs, how="diagonal_relaxed")
                        cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")

        return cs_df

    # ================================================================
    # Internal: Event Computation (Wide Format)
    # ================================================================

    def _compute_events_wide(self, cs_df: pl.DataFrame) -> pl.DataFrame:
        """从CS数据计算4层事件, 输出宽格式

        宽格式: [date, code, event_1, event_2, ...]
        每个event列为float32 intensity值, 0表示未触发

        性能优化: 直接在CS数据上计算状态, 避免melt+pivot的82.5M行开销
        """
        fragments: List[pl.DataFrame] = []

        # Layer 1+2: State/Transition events (直接在CS数据上计算)
        l12_wide = self._compute_state_events_wide(cs_df)
        if not l12_wide.is_empty():
            fragments.append(l12_wide)
            l12_cols = [c for c in l12_wide.columns if c not in ("date", "code")]
            logger.info(f"  Layer 1+2: {len(l12_cols)} state event types")

        # Layer 3: Critical events
        l3_wide = self._compute_critical_events_wide(cs_df)
        if not l3_wide.is_empty():
            fragments.append(l3_wide)
            l3_cols = [c for c in l3_wide.columns if c not in ("date", "code")]
            logger.info(f"  Layer 3: {len(l3_cols)} critical event types")

        # Layer 4: Propagation events
        l4_wide = self._compute_propagation_events_wide(cs_df)
        if not l4_wide.is_empty():
            fragments.append(l4_wide)
            l4_cols = [c for c in l4_wide.columns if c not in ("date", "code")]
            logger.info(f"  Layer 4: {len(l4_cols)} propagation event types")

        if not fragments:
            return cs_df.select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
            ])

        # 依次join所有层
        result = fragments[0]
        for frag in fragments[1:]:
            result = result.join(frag, on=["date", "code"], how="left")

        # 填充null为0
        event_cols = [c for c in result.columns if c not in ("date", "code")]
        fill_exprs = [pl.col(c).fill_null(0.0).alias(c) for c in event_cols]
        result = result.with_columns(fill_exprs)

        return result

    def _compute_state_events_wide(self, cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算Layer 1+2状态事件(宽格式)

        直接在CS数据上计算每个因子的状态和intensity,
        然后为每个(factor, state)组合创建一个intensity列.
        """
        try:
            from trainer.genome.single_event_engine import (
                FACTOR_STATES, _ORDERED_FACTORS, _EXPR_BUILDERS,
            )
        except ImportError:
            logger.warning("Cannot import SingleEventEngine modules")
            return pl.DataFrame()

        available_factors = [f for f in _ORDERED_FACTORS if f in cs_df.columns]
        if not available_factors:
            return pl.DataFrame()

        # 计算state + intensity表达式
        all_exprs: List[pl.Expr] = []
        for factor in available_factors:
            builder = _EXPR_BUILDERS.get(factor)
            if builder is not None:
                all_exprs.extend(builder())

        if not all_exprs:
            return pl.DataFrame()

        df_with_states = cs_df.with_columns(all_exprs)

        # 为每个(factor, state)组合创建event列
        event_exprs: List[pl.Expr] = []
        event_col_names: List[str] = []

        for factor in available_factors:
            states = FACTOR_STATES.get(factor, [])
            for si, state_name in enumerate(states):
                event_name = f"{factor}_{state_name}"
                event_col_names.append(event_name)
                expr = (
                    pl.when(pl.col(f"{factor}_state") == si)
                    .then(pl.col(f"{factor}_intensity"))
                    .otherwise(0.0)
                ).cast(pl.Float32).alias(event_name)
                event_exprs.append(expr)

        result = df_with_states.with_columns(event_exprs)
        select_cols = ["date", "symbol"] + event_col_names
        result = result.select(select_cols)
        result = result.rename({"symbol": "code"})

        return result

    def _compute_critical_events_wide(self, cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算Layer 3临界事件(宽格式)

        使用CriticalEventEngine计算事件, 然后pivot为宽格式
        """
        try:
            from trainer.genome.critical_event_engine import CriticalEventEngine
            critical = CriticalEventEngine.compute_events(cs_df)
        except Exception as e:
            logger.warning(f"Failed to compute critical events: {e}")
            return pl.DataFrame()

        if critical.is_empty():
            return pl.DataFrame()

        # 添加L3_前缀并pivot
        critical = critical.with_columns(
            ("L3_" + pl.col("event_name")).alias("event_name")
        )

        # Pivot: (date, code) × event_name → max intensity
        pivoted = critical.pivot(
            on="event_name",
            index=["date", "code"],
            values="intensity",
            aggregate_function="max",
        )

        # 填充null为0
        event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
        fill_exprs = [pl.col(c).fill_null(0.0).alias(c) for c in event_cols]
        pivoted = pivoted.with_columns(fill_exprs)

        return pivoted

    def _compute_propagation_events_wide(self, cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算Layer 4传播事件(宽格式)"""
        try:
            from trainer.genome.propagation_event_engine import PropagationEventEngine
            propagation = PropagationEventEngine.compute_events(cs_df)
        except Exception as e:
            logger.warning(f"Failed to compute propagation events: {e}")
            return pl.DataFrame()

        if propagation.is_empty():
            return pl.DataFrame()

        # 添加L4_前缀并pivot
        propagation = propagation.with_columns(
            ("L4_" + pl.col("event_name")).alias("event_name")
        )

        pivoted = propagation.pivot(
            on="event_name",
            index=["date", "code"],
            values="intensity",
            aggregate_function="max",
        )

        event_cols = [c for c in pivoted.columns if c not in ("date", "code")]
        fill_exprs = [pl.col(c).fill_null(0.0).alias(c) for c in event_cols]
        pivoted = pivoted.with_columns(fill_exprs)

        return pivoted

    # ================================================================
    # Internal: Event IC Computation (Wide Format)
    # ================================================================

    def _compute_all_event_ic(
        self, events_wide: pl.DataFrame, cs_df: pl.DataFrame
    ) -> pl.DataFrame:
        """从宽格式事件数据计算所有事件类型的IC

        宽格式: events_wide = [date, code, event_1, event_2, ...]
        每个event列为intensity值, 0表示未触发

        IC = Spearman rank correlation(event_intensity, fwd_ret_5d) per day
        """
        if events_wide.is_empty() or cs_df.is_empty():
            return pl.DataFrame(schema=_EVENT_IC_SCHEMA)

        event_cols = [c for c in events_wide.columns if c not in ("date", "code")]
        if not event_cols:
            return pl.DataFrame(schema=_EVENT_IC_SCHEMA)

        logger.info(f"Computing IC for {len(event_cols)} event types (wide format)...")

        # 准备returns数据
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        cs_ret = cs_df.select([
            pl.col(symbol_col).alias("code"),
            "date",
            "fwd_ret_5d",
        ])

        # Join events with returns
        joined = events_wide.join(cs_ret, on=["date", "code"], how="inner")
        joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

        if joined.height == 0:
            logger.warning("No valid rows after joining events with returns")
            return pl.DataFrame(schema=_EVENT_IC_SCHEMA)

        # 计算每个事件的IC
        results = []
        for ev_name in event_cols:
            ic, stability, support = self._compute_event_ic_wide(
                joined, ev_name, "fwd_ret_5d"
            )

            layer = _infer_layer(ev_name)
            direction = _infer_direction(ev_name)

            results.append({
                "event_name": ev_name,
                "ic": ic,
                "stability": stability,
                "support": support,
                "layer": layer,
                "direction": direction,
            })

        return pl.DataFrame(results, schema=_EVENT_IC_SCHEMA)

    def _compute_event_ic_wide(
        self, df: pl.DataFrame, event_col: str, ret_col: str
    ) -> Tuple[float, float, int]:
        """计算单个事件的IC, stability, support (宽格式)

        事件列是intensity值(0=未触发, >0=已触发)
        IC = Spearman rank correlation(event_intensity, fwd_ret) per day

        Returns:
            (mean_ic, stability, support)
        """
        # 只看有事件触发的日期(至少3只股票触发)
        valid_df = df.filter(
            pl.col(ret_col).is_not_null()
            & pl.col(event_col).is_not_null()
        )

        if valid_df.height == 0:
            return 0.0, 0.0, 0

        daily_ic = (
            valid_df.group_by("date")
            .agg([
                pl.corr(
                    pl.col(event_col).cast(pl.Float64),
                    pl.col(ret_col).cast(pl.Float64),
                    method="spearman",
                ).alias("_ic"),
                (pl.col(event_col) > 0).sum().cast(pl.Int32).alias("_n_active"),
                pl.len().alias("_n_total"),
            ])
            .filter(
                (pl.col("_n_total") >= 30)
                & (pl.col("_n_active") >= 3)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        support = daily_ic.height
        if support < 10:
            return 0.0, 0.0, 0

        mean_ic = float(daily_ic.select(pl.col("_ic").mean()).item() or 0)
        stability = float(daily_ic.select(
            (pl.col("_ic") > 0).mean()
        ).item() or 0)

        return mean_ic, stability, support

    # ================================================================
    # Internal: Positive IC Screening
    # ================================================================

    def _screen_positive_ic_events(
        self, event_ic_df: pl.DataFrame
    ) -> pl.DataFrame:
        """筛选正IC事件

        条件:
        - IC > IC_THRESHOLD
        - stability > STABILITY_THRESHOLD
        - support >= MIN_SUPPORT
        """
        if event_ic_df.is_empty():
            return pl.DataFrame(schema=_EVENT_IC_SCHEMA)

        # L3/L4事件使用更宽松的阈值
        positive = event_ic_df.filter(
            (
                # L1L2事件: 标准阈值
                (
                    (pl.col("layer") == "L1L2")
                    & (pl.col("ic") > IC_THRESHOLD)
                    & (pl.col("stability") > STABILITY_THRESHOLD)
                    & (pl.col("support") >= MIN_SUPPORT)
                )
                | (
                    # L3/L4事件: 宽松阈值 (临界/传播信号更重要)
                    (pl.col("layer") != "L1L2")
                    & (pl.col("ic") > IC_THRESHOLD * 0.5)
                    & (pl.col("stability") > STABILITY_THRESHOLD * 0.8)
                    & (pl.col("support") >= MIN_SUPPORT * 0.5)
                )
            )
        )

        # 按IC降序排列
        positive = positive.sort("ic", descending=True)

        # 统计各层事件数
        for layer in ["L1L2", "L3", "L4"]:
            count = positive.filter(pl.col("layer") == layer).height
            logger.info(f"  {layer} positive IC events: {count}")

        return positive

    # ================================================================
    # Internal: Combo Discovery (Wide Format)
    # ================================================================

    def _discover_combos(
        self,
        positive_ic_events: pl.DataFrame,
        events_wide: pl.DataFrame,
        cs_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """发现事件Combo (2-3个事件AND) - 宽格式版本

        宽格式events_wide: [date, code, event_1, event_2, ...]
        Combo = event_1 AND event_2 (两者同时触发, intensity取min)
        """
        if positive_ic_events.height < 2:
            return pl.DataFrame(schema=_GENOME_SCHEMA)

        event_names = positive_ic_events.select("event_name").to_series().to_list()
        event_ic_map = dict(
            positive_ic_events.select("event_name", "ic").iter_rows()
        )

        # 过滤宽表只保留有IC的事件列
        available_cols = [c for c in event_names if c in events_wide.columns]
        if len(available_cols) < 2:
            return pl.DataFrame(schema=_GENOME_SCHEMA)

        # 准备returns
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        cs_ret = cs_df.select([
            pl.col(symbol_col).alias("code"),
            "date",
            "fwd_ret_5d",
        ])

        # Join events with returns
        base_cols = ["date", "code"] + available_cols
        events_subset = events_wide.select(base_cols)
        joined = events_subset.join(cs_ret, on=["date", "code"], how="inner")
        joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

        if joined.height == 0:
            return pl.DataFrame(schema=_GENOME_SCHEMA)

        # 发现2事件Combo
        results = []
        pair_candidates = list(combinations(available_cols, 2))
        logger.info(f"  Evaluating {len(pair_candidates)} pair combos...")

        # 分批处理
        batch_size = 50
        for batch_start in range(0, len(pair_candidates), batch_size):
            batch = pair_candidates[batch_start:batch_start + batch_size]

            and_exprs = []
            pair_labels = []
            for ev1, ev2 in batch:
                label = f"_combo_{ev1}__{ev2}"
                # Combo intensity = min(ev1, ev2) (两者都触发才有意义)
                and_exprs.append(
                    pl.min_horizontal([pl.col(ev1), pl.col(ev2)]).alias(label)
                )
                pair_labels.append((ev1, ev2, label))

            if not pair_labels:
                continue

            batch_df = joined.with_columns(and_exprs)

            for ev1, ev2, label in pair_labels:
                ic, stability, support = self._compute_event_ic_wide(
                    batch_df, label, "fwd_ret_5d"
                )

                if support < 10 or abs(ic) < COMBO_IC_THRESHOLD:
                    continue

                # 计算lift
                ic1 = abs(event_ic_map.get(ev1, 0.0))
                ic2 = abs(event_ic_map.get(ev2, 0.0))
                avg_single_ic = (ic1 + ic2) / 2.0
                lift = abs(ic) / avg_single_ic if avg_single_ic > 0 else 0.0

                if lift < COMBO_LIFT_THRESHOLD:
                    continue

                # 推断方向
                direction = _infer_direction(ev1 + "_" + ev2)

                fitness = (
                    0.35 * abs(ic)
                    + 0.25 * stability
                    + 0.20 * min(support / 500.0, 1.0)
                    + 0.20 * min(lift / 2.0, 1.0)
                )

                results.append({
                    "event_set": f"{ev1}+{ev2}",
                    "ic": ic,
                    "stability": stability,
                    "support": support,
                    "lift": lift,
                    "fitness": fitness,
                    "n_events": 2,
                    "direction": direction,
                })

        if not results:
            return pl.DataFrame(schema=_GENOME_SCHEMA)

        combo_df = pl.DataFrame(results, schema=_GENOME_SCHEMA)
        combo_df = combo_df.sort("fitness", descending=True).head(MAX_GENOMES)

        # 分配genome_id
        ids = [f"GN_{i:04d}" for i in range(1, combo_df.height + 1)]
        combo_df = combo_df.with_columns(
            pl.Series("genome_id", ids, dtype=pl.Utf8)
        )

        return combo_df

    # ================================================================
    # Internal: Genome Building
    # ================================================================

    def _build_genomes(
        self,
        positive_ic_events: pl.DataFrame,
        combo_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """构建Genome: 正IC事件 + 正IC Combo"""
        fragments: List[pl.DataFrame] = []

        # 单事件Genome
        if not positive_ic_events.is_empty():
            single_genomes = positive_ic_events.with_columns([
                pl.col("event_name").alias("event_set"),
                pl.lit(1.0).alias("lift"),
                (
                    0.35 * pl.col("ic").abs()
                    + 0.25 * pl.col("stability")
                    + 0.20 * (pl.col("support").cast(pl.Float64) / 500.0).clip(0.0, 1.0)
                    + 0.20 * 0.5  # 单事件lift默认0.5
                ).alias("fitness"),
                pl.lit(1).alias("n_events"),
            ]).select([
                pl.col("event_set"),
                pl.col("ic"),
                pl.col("stability"),
                pl.col("support"),
                pl.col("lift"),
                pl.col("fitness"),
                pl.col("n_events"),
                pl.col("direction"),
            ])
            fragments.append(single_genomes)

        # Combo Genome
        if not combo_df.is_empty():
            fragments.append(combo_df.select([
                "event_set", "ic", "stability", "support", "lift",
                "fitness", "n_events", "direction",
            ]))

        if not fragments:
            return pl.DataFrame(schema=_GENOME_SCHEMA)

        genome_df = pl.concat(fragments, how="diagonal_relaxed")
        genome_df = genome_df.sort("fitness", descending=True).head(MAX_GENOMES)

        # 分配genome_id
        ids = [f"GN_{i:04d}" for i in range(1, genome_df.height + 1)]
        genome_df = genome_df.with_columns(
            pl.Series("genome_id", ids, dtype=pl.Utf8)
        )

        return genome_df

    # ================================================================
    # Internal: Embryo Building
    # ================================================================

    def _build_embryos(
        self,
        genome_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """构建Embryo: 2-3个Genome组合

        Embryo = 多个Genome的OR组合
        目标: 找到在不同regime下表现好的Genome组合
        """
        if genome_df.height < 1:
            return pl.DataFrame(schema=_EMBRYO_SCHEMA)

        # 单Genome作为Embryo
        if genome_df.height == 1:
            row = genome_df.row(0, named=True)
            return pl.DataFrame([{
                "embryo_id": "EM_0001",
                "genome_ids": row["genome_id"],
                "event_union": row["event_set"],
                "combined_ic": row["ic"],
                "regime_affinity": self._infer_regime_from_direction(row["direction"]),
                "fitness": row["fitness"],
            }], schema=_EMBRYO_SCHEMA)

        # 取Top Genomes
        top_genomes = genome_df.head(min(30, genome_df.height))
        genome_list = top_genomes.rows(named=True)

        results = []

        # 单Genome Embryo
        for i, g in enumerate(genome_list[:20]):
            regime = self._infer_regime_from_direction(g["direction"])
            results.append({
                "embryo_id": f"EM_{i+1:04d}",
                "genome_ids": g["genome_id"],
                "event_union": g["event_set"],
                "combined_ic": g["ic"],
                "regime_affinity": regime,
                "fitness": g["fitness"],
            })

        # 双Genome Embryo (OR组合)
        for i, (g1, g2) in enumerate(combinations(genome_list[:15], 2)):
            # 合并事件集
            events1 = set(g1["event_set"].split("+"))
            events2 = set(g2["event_set"].split("+"))
            event_union = "+".join(sorted(events1 | events2))

            # 组合IC: 取平均
            combined_ic = (g1["ic"] + g2["ic"]) / 2.0

            # 推断regime
            direction = g1["direction"] if g1["direction"] != "neutral" else g2["direction"]
            regime = self._infer_regime_from_direction(direction)

            fitness = (
                0.4 * abs(combined_ic)
                + 0.3 * (g1["fitness"] + g2["fitness"]) / 2.0
                + 0.3 * min(len(events1 | events2) / 6.0, 1.0)  # 事件多样性
            )

            results.append({
                "embryo_id": f"EM_{len(results)+1:04d}",
                "genome_ids": f"{g1['genome_id']}+{g2['genome_id']}",
                "event_union": event_union,
                "combined_ic": combined_ic,
                "regime_affinity": regime,
                "fitness": fitness,
            })

        if not results:
            return pl.DataFrame(schema=_EMBRYO_SCHEMA)

        embryo_df = pl.DataFrame(results, schema=_EMBRYO_SCHEMA)
        embryo_df = embryo_df.sort("fitness", descending=True).head(MAX_EMBRYOS)

        return embryo_df

    # ================================================================
    # Internal: Species Building
    # ================================================================

    def _build_species(
        self,
        embryo_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """构建Species: Embryo + Regime适配

        Species = 适应特定市场Regime的Embryo
        在该Regime下有正IC的Embryo成为Species
        """
        if embryo_df.is_empty():
            return pl.DataFrame(schema=_SPECIES_SCHEMA)

        # 加载event_ic用于构建event_ic_map
        event_ic_df = self._load_event_ic()

        results = []
        regimes = ["bull", "bear", "sideways", "volatile", "all"]

        for i, row in enumerate(embryo_df.iter_rows(named=True)):
            embryo_id = row["embryo_id"]
            event_union = row["event_union"]
            regime_affinity = row["regime_affinity"]

            # 构建event_ic_map
            events = event_union.split("+")
            ic_map = {}
            if not event_ic_df.is_empty():
                for ev in events:
                    matched = event_ic_df.filter(pl.col("event_name") == ev)
                    if not matched.is_empty():
                        ic_map[ev] = float(matched.select("ic").item())
                    else:
                        ic_map[ev] = 0.0
            else:
                ic_map = {ev: 0.0 for ev in events}

            ic_map_str = json.dumps(ic_map)

            # 为每个regime创建species
            target_regimes = [regime_affinity]
            if regime_affinity == "all":
                target_regimes = regimes

            for regime in target_regimes:
                species_id = f"SP_{len(results)+1:04d}"
                results.append({
                    "species_id": species_id,
                    "embryo_id": embryo_id,
                    "regime": regime,
                    "event_set": event_union,
                    "event_ic_map": ic_map_str,
                    "survival_score": row["fitness"],
                    "performance_score": row["combined_ic"],
                    "fitness": row["fitness"],
                    "active": True,
                })

        if not results:
            return pl.DataFrame(schema=_SPECIES_SCHEMA)

        species_df = pl.DataFrame(results, schema=_SPECIES_SCHEMA)
        species_df = species_df.sort("fitness", descending=True).head(MAX_SPECIES)

        return species_df

    # ================================================================
    # Internal: Alpha Score Computation
    # ================================================================

    def _compute_alpha_scores(
        self,
        cs_df: pl.DataFrame,
        events_wide: pl.DataFrame,
        active_species: pl.DataFrame,
    ) -> pl.DataFrame:
        """计算事件驱动alpha_score

        alpha_score = Σ(event_ic × event_intensity) for all active events in species

        Args:
            cs_df: 当日CS数据
            events_wide: 当日事件宽格式 [code, event_1, event_2, ...]
            active_species: 活跃Species
        """
        # 合并所有active species的事件和IC
        all_event_ic: Dict[str, float] = {}
        for row in active_species.iter_rows(named=True):
            try:
                ic_map = json.loads(row["event_ic_map"])
                for ev, ic in ic_map.items():
                    if ev not in all_event_ic or abs(ic) > abs(all_event_ic[ev]):
                        all_event_ic[ev] = ic
            except Exception:
                pass

        if not all_event_ic:
            logger.warning("No event IC map available")
            symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
            return cs_df.select([
                pl.col(symbol_col).alias("symbol"),
                pl.lit(0.0).alias("alpha_score"),
                pl.lit("").alias("active_events"),
                pl.lit("").alias("species_id"),
            ])

        # 过滤到有IC的事件列
        event_cols_with_ic = {
            c: all_event_ic[c]
            for c in events_wide.columns
            if c in all_event_ic and c not in ("date", "code")
        }

        if not event_cols_with_ic:
            symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
            return cs_df.select([
                pl.col(symbol_col).alias("symbol"),
                pl.lit(0.0).alias("alpha_score"),
                pl.lit("").alias("active_events"),
                pl.lit("").alias("species_id"),
            ])

        # 计算alpha_score = Σ(event_ic × event_intensity)
        score_exprs = []
        for ev_name, ic_val in event_cols_with_ic.items():
            if ic_val != 0.0:
                score_exprs.append(
                    (pl.col(ev_name).fill_null(0.0) * ic_val).alias(f"_score_{ev_name}")
                )

        if not score_exprs:
            symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
            return cs_df.select([
                pl.col(symbol_col).alias("symbol"),
                pl.lit(0.0).alias("alpha_score"),
                pl.lit("").alias("active_events"),
                pl.lit("").alias("species_id"),
            ])

        events_scored = events_wide.with_columns(score_exprs)

        # 求和得到alpha_score
        score_cols = [c for c in events_scored.columns if c.startswith("_score_")]
        sum_expr = pl.sum_horizontal(score_cols).alias("alpha_score")

        # 活跃事件列表
        event_col_list = list(event_cols_with_ic.keys())
        active_events_expr = (
            pl.concat_str([
                pl.when(pl.col(ev).fill_null(0.0) > 0)
                .then(pl.lit(ev))
                .otherwise(pl.lit(""))
                for ev in event_col_list
            ], separator="+")
        ).alias("active_events")

        events_scored = events_scored.with_columns([sum_expr, active_events_expr])

        # Join with CS data to get symbol
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        result = cs_df.select([pl.col(symbol_col).alias("symbol")]).join(
            events_scored.select(["code", "alpha_score", "active_events"]),
            left_on="symbol",
            right_on="code",
            how="left",
        ).with_columns([
            pl.col("alpha_score").fill_null(0.0),
            pl.col("active_events").fill_null(""),
        ])

        # 添加species_id
        species_ids = "+".join(
            active_species.select("species_id").to_series().to_list()[:3]
        )
        result = result.with_columns(pl.lit(species_ids).alias("species_id"))

        return result

    # ================================================================
    # Internal: Regime Detection
    # ================================================================

    def _detect_regime(self, cs_df: pl.DataFrame, date_str: str) -> str:
        """Regime检测: 基于全市场收益和波动率

        4种Regime:
        - bull: 市场上涨趋势 (20日均值>0, 波动率低)
        - bear: 市场下跌趋势 (20日均值<0, 波动率低)
        - volatile: 高波动 (20日波动率>阈值)
        - sideways: 震荡 (均值接近0, 波动率中等)
        """
        try:
            from trainer.ecology.stress.regime_map import RegimeMap
            regime_map = RegimeMap()
            regime = regime_map.get_regime(date_str)
            if regime:
                return regime
        except Exception:
            pass

        # Fallback: 从CS数据计算
        if "close" not in cs_df.columns:
            return "sideways"

        try:
            # 计算全市场等权日收益
            daily_returns = (
                cs_df.sort(["symbol", "date"])
                .with_columns(
                    (pl.col("close").pct_change().over("symbol")).alias("daily_ret")
                )
                .filter(pl.col("daily_ret").is_not_null())
                .group_by("date")
                .agg([
                    pl.col("daily_ret").mean().alias("mkt_ret"),
                    pl.col("daily_ret").std().alias("mkt_vol"),
                ])
                .sort("date")
            )

            if daily_returns.height < 20:
                return "sideways"

            # 最近20日统计
            recent = daily_returns.tail(20)
            mean_ret = float(recent.select(pl.col("mkt_ret").mean()).item() or 0)
            mean_vol = float(recent.select(pl.col("mkt_vol").mean()).item() or 0)

            # Regime判断
            if mean_vol > 0.03:  # 日波动率>3%
                return "volatile"
            elif mean_ret > 0.002:  # 日均收益>0.2%
                return "bull"
            elif mean_ret < -0.002:  # 日均收益<-0.2%
                return "bear"
            else:
                return "sideways"

        except Exception:
            return "sideways"

    def _infer_regime_from_direction(self, direction: str) -> str:
        """从事件方向推断Regime亲和度"""
        if direction == "bull":
            return "bull"
        elif direction == "bear":
            return "bear"
        else:
            return "all"

    # ================================================================
    # Internal: Fallback Prediction
    # ================================================================

    def _predict_fallback(self, date_str: str, top_n: int) -> pl.DataFrame:
        """Fallback预测: 使用IC自适应因子方向"""
        cs_df = self._load_cs_for_date(date_str)
        if cs_df.is_empty():
            return pl.DataFrame()

        from engines.cs.cs_engine import FACTOR_COLUMNS
        available_factors = [f for f in FACTOR_COLUMNS if f in cs_df.columns]

        if not available_factors:
            return pl.DataFrame()

        # 简单排名: 使用mdi(唯一正IC因子)排名
        if "mdi" in cs_df.columns:
            result = cs_df.select([
                pl.col("symbol"),
                pl.col("mdi").alias("alpha_score"),
            ]).sort("alpha_score", descending=True).head(top_n)
        else:
            result = cs_df.select([
                pl.col("symbol"),
                pl.lit(0.0).alias("alpha_score"),
            ]).head(top_n)

        result = result.with_columns([
            pl.arange(1, result.height + 1).alias("rank"),
            pl.lit("").alias("active_events"),
            pl.lit("fallback").alias("species_id"),
        ])

        return result

    # ================================================================
    # Internal: Persistence
    # ================================================================

    def _save_event_ic(self, event_ic_df: pl.DataFrame) -> None:
        path = PathGuard.get_events_path("alpha", "event_ic.parquet")
        PathGuard.ensure_dir(path.parent)
        PathGuard.write_parquet(event_ic_df, path)
        logger.info(f"Saved event IC to {path}")

    def _load_event_ic(self) -> pl.DataFrame:
        path = PathGuard.get_events_path("alpha", "event_ic.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame(schema=_EVENT_IC_SCHEMA)

    def _save_genomes(self, genome_df: pl.DataFrame) -> None:
        path = PathGuard.get_events_path("alpha", "genomes.parquet")
        PathGuard.ensure_dir(path.parent)
        PathGuard.write_parquet(genome_df, path)
        logger.info(f"Saved genomes to {path}")

    def _load_genomes(self) -> pl.DataFrame:
        path = PathGuard.get_events_path("alpha", "genomes.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame(schema=_GENOME_SCHEMA)

    def _save_embryos(self, embryo_df: pl.DataFrame) -> None:
        path = PathGuard.get_events_path("alpha", "embryos.parquet")
        PathGuard.ensure_dir(path.parent)
        PathGuard.write_parquet(embryo_df, path)
        logger.info(f"Saved embryos to {path}")

    def _save_species(self, species_df: pl.DataFrame) -> None:
        path = PathGuard.get_events_path("alpha", "species.parquet")
        PathGuard.ensure_dir(path.parent)
        PathGuard.write_parquet(species_df, path)
        logger.info(f"Saved species to {path}")

    def _load_species(self) -> pl.DataFrame:
        path = PathGuard.get_events_path("alpha", "species.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame(schema=_SPECIES_SCHEMA)

    # ================================================================
    # Walk-Forward Validation
    # ================================================================

    def walkforward_validate(
        self,
        start_date: str = "2024-01-01",
        end_date: str = "2026-06-01",
    ) -> pl.DataFrame:
        """Walk-forward OOS验证事件驱动选股

        每个测试窗口:
        1. 用训练窗口数据计算事件IC
        2. 筛选正IC事件 → 构建Genome/Embryo/Species
        3. 在测试窗口用Species选股
        4. 计算OOS收益

        Returns:
            DataFrame with [test_start, test_end, alpha_return, random_return, diff, n_days]
        """
        logger.info("Walk-forward validation starting...")

        cs_df = self._load_cs_with_returns(years=3)
        if cs_df.is_empty():
            logger.error("No CS data for walk-forward")
            return pl.DataFrame()

        # 获取日期范围
        all_dates = (
            cs_df.select("date").unique().sort("date")
            .filter(
                (pl.col("date") >= pl.lit(start_date).str.to_date())
                & (pl.col("date") <= pl.lit(end_date).str.to_date())
            )
            .to_series()
            .to_list()
        )

        if len(all_dates) < WF_TRAIN_DAYS + WF_TEST_DAYS:
            logger.error("Not enough data for walk-forward")
            return pl.DataFrame()

        results = []
        i = 0

        while i + WF_TRAIN_DAYS + WF_TEST_DAYS <= len(all_dates):
            train_start = all_dates[i]
            train_end = all_dates[i + WF_TRAIN_DAYS - 1]
            test_start = all_dates[i + WF_TRAIN_DAYS]
            test_end_idx = min(i + WF_TRAIN_DAYS + WF_TEST_DAYS - 1, len(all_dates) - 1)
            test_end = all_dates[test_end_idx]

            logger.info(f"WF window: train={train_start}~{train_end}, "
                       f"test={test_start}~{test_end}")

            # 训练: 用训练窗口数据发现事件IC
            train_cs = cs_df.filter(
                (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
            )

            # 从训练数据计算事件(宽格式)
            train_events = self._compute_events_wide(train_cs)
            event_cols = [c for c in train_events.columns if c not in ("date", "code")]

            if not event_cols:
                i += WF_STEP_DAYS
                continue

            # 计算事件IC
            event_ic_df = self._compute_all_event_ic(train_events, train_cs)
            positive_ic = self._screen_positive_ic_events(event_ic_df)

            if positive_ic.is_empty():
                i += WF_STEP_DAYS
                continue

            # 发现Combo
            combo_df = self._discover_combos(positive_ic, train_events, train_cs)

            # 构建Genome/Embryo/Species
            genome_df = self._build_genomes(positive_ic, combo_df)
            embryo_df = self._build_embryos(genome_df)
            species_df = self._build_species(embryo_df)

            if species_df.is_empty():
                i += WF_STEP_DAYS
                continue

            # 测试: 在测试窗口用Species选股
            test_cs = cs_df.filter(
                (pl.col("date") >= test_start) & (pl.col("date") <= test_end)
            )

            # 构建event_ic_map from species
            all_event_ic: Dict[str, float] = {}
            for row in species_df.filter(pl.col("active")).iter_rows(named=True):
                try:
                    ic_map = json.loads(row["event_ic_map"])
                    for ev, ic in ic_map.items():
                        if ev not in all_event_ic or abs(ic) > abs(all_event_ic[ev]):
                            all_event_ic[ev] = ic
                except Exception:
                    pass

            if not all_event_ic:
                i += WF_STEP_DAYS
                continue

            # 从测试数据计算事件(宽格式)
            test_events = self._compute_events_wide(test_cs)

            # 计算每日alpha
            alpha_daily_returns = []
            random_daily_returns = []

            test_dates = (
                test_cs.select("date").unique().sort("date")
                .to_series().to_list()
            )

            for td in test_dates:
                day_cs = test_cs.filter(pl.col("date") == td)
                day_events = test_events.filter(pl.col("date") == td)

                if day_cs.is_empty() or day_events.is_empty():
                    continue

                # 计算alpha_score = Σ(event_ic × event_intensity)
                alpha_scores = self._compute_daily_alpha_wide(
                    day_cs, day_events, all_event_ic
                )

                if alpha_scores.is_empty():
                    continue

                # Top20 alpha收益
                top20_alpha = alpha_scores.sort("alpha_score", descending=True).head(20)
                # Random 20收益
                n_sample = min(20, alpha_scores.height)
                top20_random = alpha_scores.sample(n=n_sample, seed=42)

                # 计算次日收益 (使用fwd_ret_1d)
                alpha_ret = top20_alpha.select(
                    pl.col("next_ret").mean()
                ).item() or 0.0
                random_ret = top20_random.select(
                    pl.col("next_ret").mean()
                ).item() or 0.0

                alpha_daily_returns.append(alpha_ret)
                random_daily_returns.append(random_ret)

            if alpha_daily_returns:
                import numpy as np
                alpha_mean = float(np.mean(alpha_daily_returns)) * 100
                random_mean = float(np.mean(random_daily_returns)) * 100

                results.append({
                    "test_start": str(test_start),
                    "test_end": str(test_end),
                    "alpha_return_pct": alpha_mean,
                    "random_return_pct": random_mean,
                    "diff_pct": alpha_mean - random_mean,
                    "n_days": len(alpha_daily_returns),
                    "n_positive_ic_events": positive_ic.height,
                    "n_species": species_df.filter(pl.col("active")).height,
                })

                logger.info(f"  Alpha: {alpha_mean:.4f}%, Random: {random_mean:.4f}%, "
                           f"Diff: {alpha_mean - random_mean:.4f}%")

            i += WF_STEP_DAYS

        if not results:
            return pl.DataFrame()

        result_df = pl.DataFrame(results)
        logger.info("=" * 60)
        logger.info("Walk-forward validation complete!")
        logger.info(f"  Total windows: {result_df.height}")
        logger.info(f"  Mean alpha: {result_df['alpha_return_pct'].mean():.4f}%")
        logger.info(f"  Mean random: {result_df['random_return_pct'].mean():.4f}%")
        logger.info(f"  Mean diff: {result_df['diff_pct'].mean():.4f}%")
        logger.info("=" * 60)

        return result_df

    def _compute_daily_alpha_wide(
        self,
        day_cs: pl.DataFrame,
        day_events: pl.DataFrame,
        event_ic_map: Dict[str, float],
    ) -> pl.DataFrame:
        """计算单日alpha_score (宽格式版本)

        Args:
            day_cs: 当日CS数据 (有fwd_ret_1d)
            day_events: 当日事件宽格式 [code, event_1, event_2, ...]
            event_ic_map: {event_name: ic_value}
        """
        # 过滤到有IC的事件列
        available_events = {
            c: event_ic_map[c]
            for c in day_events.columns
            if c in event_ic_map and c not in ("date", "code")
        }

        if not available_events:
            symbol_col = "symbol" if "symbol" in day_cs.columns else "code"
            ret_col = "fwd_ret_1d" if "fwd_ret_1d" in day_cs.columns else "fwd_ret_5d"
            return day_cs.select([
                pl.col(symbol_col).alias("symbol"),
                pl.lit(0.0).alias("alpha_score"),
                pl.col(ret_col).alias("next_ret"),
            ])

        # 计算alpha_score = Σ(event_ic × event_intensity)
        score_exprs = []
        for ev_name, ic_val in available_events.items():
            if ic_val != 0.0:
                score_exprs.append(
                    (pl.col(ev_name).fill_null(0.0) * ic_val).alias(f"_score_{ev_name}")
                )

        if not score_exprs:
            symbol_col = "symbol" if "symbol" in day_cs.columns else "code"
            ret_col = "fwd_ret_1d" if "fwd_ret_1d" in day_cs.columns else "fwd_ret_5d"
            return day_cs.select([
                pl.col(symbol_col).alias("symbol"),
                pl.lit(0.0).alias("alpha_score"),
                pl.col(ret_col).alias("next_ret"),
            ])

        events_scored = day_events.with_columns(score_exprs)
        score_cols = [c for c in events_scored.columns if c.startswith("_score_")]
        sum_expr = pl.sum_horizontal(score_cols).alias("alpha_score")
        events_scored = events_scored.with_columns(sum_expr)

        # Join with CS data
        symbol_col = "symbol" if "symbol" in day_cs.columns else "code"
        ret_col = "fwd_ret_1d" if "fwd_ret_1d" in day_cs.columns else "fwd_ret_5d"
        result = day_cs.select([
            pl.col(symbol_col).alias("symbol"),
            pl.col(ret_col).alias("next_ret"),
        ]).join(
            events_scored.select(["code", "alpha_score"]),
            left_on="symbol",
            right_on="code",
            how="left",
        ).with_columns(
            pl.col("alpha_score").fill_null(0.0)
        )

        return result
