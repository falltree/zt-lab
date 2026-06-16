"""
Combo Event Engine - ACOS 2.1 组合事件引擎
从4层事件发现多因子行为模式

4层事件架构:
  Layer 1: State Event    — 因子当前状态 (是什么)
  Layer 2: Transition Event — 状态转变 (正在改变什么)
  Layer 3: Critical Event — 临界信号 (即将发生什么)
  Layer 4: Propagation Event — 传播信号 (是否开始扩散)

3阶段发现管线:
  Stage 1: 筛选单事件 (IC>|0.01|, stability>50%) → 保留60~80
  Stage 2: 配对发现 → 100~300 pairs
  Stage 3: 三元发现 → 50~150 triples
  禁止4+组合 (边际递减, 复杂度爆炸)

Critical/Propagation事件享有fitness加成:
  - Critical事件: 1.3x lift boost (提前发现信号)
  - Propagation事件: 1.5x lift boost (传播信号最强alpha)
  - Critical+Propagation组合: 1.8x lift boost

Polars优化: 使用pivot宽表代替numpy bitmap, 向量化IC计算
"""
from itertools import combinations
from typing import Optional

import polars as pl

from core.execution_guard import ExecutionGuard
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("combo_event_engine", "trainhub")


class ComboEventEngine:
    """组合事件引擎 - 从4层事件中发现多因子行为模式

    Layer 1+2: State/Transition Events (SingleEventEngine)
    Layer 3: Critical Events (CriticalEventEngine)
    Layer 4: Propagation Events (PropagationEventEngine)
    """

    # Stage 1 筛选阈值
    IC_THRESHOLD = 0.01
    STABILITY_THRESHOLD = 0.50
    MAX_SCREENED = 80

    # Stage 2 配对上限
    MAX_PAIRS = 300

    # Stage 3 三元上限
    MAX_TRIPLES = 150

    # IC计算最小样本数
    MIN_SAMPLE_COUNT = 30

    # Fitness权重
    W_IC = 0.35
    W_STABILITY = 0.25
    W_SUPPORT = 0.20
    W_LIFT = 0.20

    # Critical/Propagation fitness加成
    CRITICAL_LIFT_BOOST = 1.3
    PROPAGATION_LIFT_BOOST = 1.5
    CRITICAL_PROPAGATION_BOOST = 1.8

    # 仅使用最近N年数据用于发现 (减少数据量)
    DISCOVERY_YEARS = 2

    # 语义标签映射
    _SEMANTIC_LABELS = {
        # BOLL + VOL
        "SQUEEZE": "Volatility Compression",
        "EXPANDING": "Volatility Expansion",
        "SURGE": "Volume Surge",
        "DRY": "Volume Dry",
        # RSI + KDJ
        "OVERSOLD": "Oversold Bounce",
        "OVERBOUGHT": "Overbought Reversal",
        "BOUNCE": "Momentum Bounce",
        "COLLAPSE": "Momentum Collapse",
        # MACD + DMI
        "GOLDEN_CROSS": "Trend Activation",
        "DEAD_CROSS": "Trend Deactivation",
        "BULLISH": "Bullish Momentum",
        "BEARISH": "Bearish Momentum",
        # ZLCC
        "TIGHT_ALIGN": "Smart Money Aligned",
        "CONVERGING": "Smart Money Converging",
        "ALIGNED_UP": "Smart Money Bullish",
        "ALIGNED_DOWN": "Smart Money Bearish",
        # DXQR
        "RISING_LOW": "Trend Recovery",
        "EXHAUSTING": "Trend Exhaustion",
        "RECOVERING": "Trend Recovery",
        # Layer 3: Critical Events
        "COMPRESSION": "Pre-Breakout Energy Storage",
        "DRIFT_UP": "Momentum Drift Up",
        "DRIFT_DOWN": "Momentum Drift Down",
        "DIVERGENCE_BULL": "Bullish Divergence",
        "DIVERGENCE_BEAR": "Bearish Divergence",
        "SYNCHRONIZATION": "Multi-Factor Critical Sync",
        # Layer 4: Propagation Events
        "PROPAGATION_EXPANDING": "Sector Momentum Expanding",
        "PROPAGATION_LEADER": "Sector Leader Movement",
        "PROPAGATION_FOLLOWER": "Sector Follower Entry",
    }

    def discover(
        self,
        single_events_df: Optional[pl.DataFrame] = None,
        cs_df: Optional[pl.DataFrame] = None,
        critical_events_df: Optional[pl.DataFrame] = None,
        propagation_events_df: Optional[pl.DataFrame] = None,
    ) -> pl.DataFrame:
        """完整3阶段发现管线 (4层事件)

        Args:
            single_events_df: 单事件DataFrame (date, code, factor_id, transition_id, state_id, intensity)
                如果为None则从 storage/events/single/ 加载
            cs_df: 横截面因子DataFrame (symbol, date, close, ...)
                如果为None则从 storage/cs/daily/ 加载
            critical_events_df: 临界事件DataFrame (date, code, event_type, event_name, intensity)
                如果为None则从 storage/events/critical/ 加载
            propagation_events_df: 传播事件DataFrame (date, code, event_type, event_name, intensity)
                如果为None则从 storage/events/propagation/ 加载

        Returns:
            组合事件注册表 DataFrame
        """
        with ExecutionGuard.enter("combo_event_engine"):
            logger.info("=" * 60)
            logger.info("Combo Event Engine - ACOS 2.1 (4-Layer Events)")
            logger.info("=" * 60)

            # 加载数据
            if single_events_df is None:
                single_events_df = self._load_single_events()
            if cs_df is None:
                cs_df = self._load_cs()
            if critical_events_df is None:
                critical_events_df = self._load_critical_events()
            if propagation_events_df is None:
                propagation_events_df = self._load_propagation_events()

            if cs_df.is_empty():
                logger.error("No CS data available for combo event discovery")
                return pl.DataFrame(schema=self._registry_schema())

            # 采样: 仅使用最近N年数据
            single_events_df, cs_df = self._sample_recent_data(
                single_events_df, cs_df
            )
            if not critical_events_df.is_empty():
                critical_events_df = self._sample_recent_events(critical_events_df, cs_df)
            if not propagation_events_df.is_empty():
                propagation_events_df = self._sample_recent_events(propagation_events_df, cs_df)

            # 准备前向收益
            cs_df = self._prepare_forward_returns(cs_df)

            # 合并4层事件到统一格式
            all_events_df = self._merge_all_events(
                single_events_df, critical_events_df, propagation_events_df
            )

            if all_events_df.is_empty():
                logger.error("No events available after merging 4 layers")
                return pl.DataFrame(schema=self._registry_schema())

            # Stage 1: 筛选有意义的单事件
            screened, pivoted_df = self._screen_single_events(
                all_events_df, cs_df
            )
            if screened.is_empty():
                logger.warning("No single events passed screening")
                return pl.DataFrame(schema=self._registry_schema())

            # Stage 2: 配对发现
            pairs = self.discover_pairs(screened, cs_df, pivoted_df)
            logger.info(f"Stage 2: Discovered {pairs.height} pairs")

            # Stage 3: 三元发现
            triples = self.discover_triples(pairs, screened, cs_df, pivoted_df)
            logger.info(f"Stage 3: Discovered {triples.height} triples")

            # 合并结果
            registry = pl.concat([pairs, triples], how="diagonal_relaxed")

            # 生成语义标签
            registry = self._assign_semantic_labels(registry)

            # 保存
            self.save_registry(registry)

            logger.info(f"Combo Event Engine complete: {registry.height} combo events")
            return registry

    def discover_pairs(
        self,
        screened_events: pl.DataFrame,
        cs_df: pl.DataFrame,
        pivoted_df: Optional[pl.DataFrame] = None,
    ) -> pl.DataFrame:
        """Stage 2: 配对发现

        从筛选后的单事件中枚举所有配对, 计算组合IC, 保留Top pairs

        Args:
            screened_events: 筛选后的单事件 (event_name, ic, stability, support)
            cs_df: 横截面因子数据 (含 fwd_ret_5d)
            pivoted_df: 预构建的pivot宽表, 如果为None则自动构建

        Returns:
            配对组合事件 DataFrame
        """
        logger.info(f"Stage 2: Pair discovery from {screened_events.height} screened events")

        event_names = screened_events.select("event_name").to_series().to_list()
        if len(event_names) < 2:
            logger.warning("Not enough events for pair discovery")
            return pl.DataFrame(schema=self._registry_schema())

        # 构建pivot宽表
        if pivoted_df is None:
            single_events_df = self._load_single_events()
            single_events_df, cs_df = self._sample_recent_data(
                single_events_df, cs_df
            )
            pivoted_df = self._build_event_pivot(event_names, single_events_df, cs_df)

        # 枚举所有配对
        pair_candidates = list(combinations(event_names, 2))
        logger.info(f"Enumerating {len(pair_candidates)} pair candidates")

        # Polars向量化计算配对IC
        pair_results = self._compute_pairs_polars(
            pair_candidates, pivoted_df, cs_df, screened_events
        )

        if not pair_results:
            return pl.DataFrame(schema=self._registry_schema())

        # 构建DataFrame并排序
        pairs_df = pl.DataFrame(pair_results, schema=self._pair_result_schema())

        # 按fitness降序, 取Top
        pairs_df = pairs_df.sort("fitness", descending=True).head(self.MAX_PAIRS)

        # 分配combo_event_id
        pairs_df = self._assign_combo_ids(pairs_df, start_from=1)

        # 添加n_events列
        pairs_df = pairs_df.with_columns(pl.lit(2).alias("n_events"))

        return pairs_df

    def discover_triples(
        self,
        pair_registry: pl.DataFrame,
        screened_events: pl.DataFrame,
        cs_df: pl.DataFrame,
        pivoted_df: Optional[pl.DataFrame] = None,
    ) -> pl.DataFrame:
        """Stage 3: 三元发现

        从Top配对中扩展第三个事件, 计算三元组合IC

        Args:
            pair_registry: 配对注册表
            screened_events: 筛选后的单事件
            cs_df: 横截面因子数据
            pivoted_df: 预构建的pivot宽表

        Returns:
            三元组合事件 DataFrame
        """
        if pair_registry.is_empty() or screened_events.height < 3:
            logger.warning("Insufficient data for triple discovery")
            return pl.DataFrame(schema=self._registry_schema())

        logger.info(f"Stage 3: Triple discovery from {pair_registry.height} top pairs")

        event_names = screened_events.select("event_name").to_series().to_list()
        event_ic_map = dict(
            screened_events.select("event_name", "ic").iter_rows()
        )

        # 构建pivot宽表
        if pivoted_df is None:
            single_events_df = self._load_single_events()
            single_events_df, cs_df = self._sample_recent_data(
                single_events_df, cs_df
            )
            pivoted_df = self._build_event_pivot(event_names, single_events_df, cs_df)

        # 从Top配对扩展三元
        top_pairs = pair_registry.sort("fitness", descending=True).head(
            min(100, pair_registry.height)
        )

        triple_candidates = []
        seen_signatures = set()

        for row in top_pairs.iter_rows(named=True):
            sig = row["event_signature"]
            pair_events = sig.split("+")
            if len(pair_events) != 2:
                continue

            for third_event in event_names:
                if third_event in pair_events:
                    continue

                # 排序确保唯一性
                triple_sorted = sorted(pair_events + [third_event])
                triple_sig = "+".join(triple_sorted)

                if triple_sig in seen_signatures:
                    continue
                seen_signatures.add(triple_sig)

                triple_candidates.append(
                    (pair_events[0], pair_events[1], third_event)
                )

        logger.info(f"Enumerating {len(triple_candidates)} triple candidates")

        # Polars向量化计算三元IC
        triple_results = self._compute_triples_polars(
            triple_candidates, pivoted_df, cs_df, event_ic_map
        )

        if not triple_results:
            return pl.DataFrame(schema=self._registry_schema())

        triples_df = pl.DataFrame(triple_results, schema=self._pair_result_schema())

        # 按fitness降序, 取Top
        triples_df = triples_df.sort("fitness", descending=True).head(self.MAX_TRIPLES)

        # 分配combo_event_id (从pairs之后开始)
        start_id = pair_registry.height + 1
        triples_df = self._assign_combo_ids(triples_df, start_from=start_id)

        # 添加n_events列
        triples_df = triples_df.with_columns(pl.lit(3).alias("n_events"))

        return triples_df

    def compute_combo_ic(
        self, event_signature: str, cs_df: pl.DataFrame
    ) -> float:
        """计算组合事件的IC

        使用事件发生与前向收益的rank相关系数

        Args:
            event_signature: 事件签名, e.g., "RSI_BOUNCE+VOL_SURGE"
            cs_df: 横截面因子数据 (含 fwd_ret_5d 和各事件列)

        Returns:
            IC值
        """
        event_names = event_signature.split("+")
        if not all(e in cs_df.columns for e in event_names):
            return 0.0

        if "fwd_ret_5d" not in cs_df.columns:
            return 0.0

        # 组合事件: 所有事件同时发生
        combo_expr = pl.lit(True)
        for ev in event_names:
            combo_expr = combo_expr & (pl.col(ev) == 1)

        df = cs_df.with_columns(combo_expr.cast(pl.Int8).alias("_combo_active"))

        # 使用polars向量化计算rank IC
        ic = self._compute_rank_ic_polars(
            df, "_combo_active", "fwd_ret_5d"
        )
        return ic

    def discover_incremental(self) -> pl.DataFrame:
        """增量发现 - 基于已有注册表, 仅评估新事件组合 (4层事件)

        Returns:
            新发现的组合事件 DataFrame
        """
        with ExecutionGuard.enter("combo_event_engine"):
            logger.info("Combo Event Engine - Incremental Discovery (4-Layer)")

            existing = self.load_registry()
            existing_sigs = set()
            if not existing.is_empty() and "event_signature" in existing.columns:
                existing_sigs = set(
                    existing.select("event_signature").to_series().to_list()
                )

            single_events_df = self._load_single_events()
            cs_df = self._load_cs()
            critical_events_df = self._load_critical_events()
            propagation_events_df = self._load_propagation_events()

            if cs_df.is_empty():
                return pl.DataFrame(schema=self._registry_schema())

            single_events_df, cs_df = self._sample_recent_data(
                single_events_df, cs_df
            )
            if not critical_events_df.is_empty():
                critical_events_df = self._sample_recent_events(critical_events_df, cs_df)
            if not propagation_events_df.is_empty():
                propagation_events_df = self._sample_recent_events(propagation_events_df, cs_df)

            cs_df = self._prepare_forward_returns(cs_df)

            # 合并4层事件
            all_events_df = self._merge_all_events(
                single_events_df, critical_events_df, propagation_events_df
            )

            if all_events_df.is_empty():
                return pl.DataFrame(schema=self._registry_schema())

            screened, pivoted_df = self._screen_single_events(
                all_events_df, cs_df
            )

            if screened.is_empty():
                return pl.DataFrame(schema=self._registry_schema())

            # 仅对新事件进行配对
            event_names = screened.select("event_name").to_series().to_list()
            pair_candidates = []
            for e1, e2 in combinations(event_names, 2):
                sig = "+".join(sorted([e1, e2]))
                if sig not in existing_sigs:
                    pair_candidates.append((e1, e2))

            if not pair_candidates:
                logger.info("No new pair candidates")
                return pl.DataFrame(schema=self._registry_schema())

            pair_results = self._compute_pairs_polars(
                pair_candidates, pivoted_df, cs_df, screened
            )

            if not pair_results:
                return pl.DataFrame(schema=self._registry_schema())

            new_pairs = pl.DataFrame(pair_results, schema=self._pair_result_schema())
            new_pairs = new_pairs.sort("fitness", descending=True).head(50)
            new_pairs = self._assign_combo_ids(
                new_pairs, start_from=existing.height + 1
            )
            new_pairs = new_pairs.with_columns(pl.lit(2).alias("n_events"))
            new_pairs = self._assign_semantic_labels(new_pairs)

            if not new_pairs.is_empty():
                combined = pl.concat([existing, new_pairs], how="diagonal_relaxed")
                self.save_registry(combined)

            logger.info(f"Incremental discovery: {new_pairs.height} new combo events")
            return new_pairs

    def save_registry(self, registry_df: pl.DataFrame) -> None:
        """保存组合事件注册表"""
        output_path = PathGuard.get_events_path("combo", "combo_events.parquet")
        PathGuard.write_parquet(registry_df, output_path)
        logger.info(f"Saved {registry_df.height} combo events to {output_path}")

    def load_registry(self) -> pl.DataFrame:
        """加载组合事件注册表"""
        path = PathGuard.get_events_path("combo", "combo_events.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame(schema=self._registry_schema())

    def stats(self) -> dict:
        """返回统计信息"""
        registry = self.load_registry()
        if registry.is_empty():
            return {
                "total": 0,
                "pairs": 0,
                "triples": 0,
                "active": 0,
                "avg_fitness": 0.0,
                "avg_ic": 0.0,
                "avg_lift": 0.0,
            }

        n_events_col = "n_events" if "n_events" in registry.columns else None
        active_col = "active" if "active" in registry.columns else None

        result = {
            "total": registry.height,
            "pairs": 0,
            "triples": 0,
            "active": 0,
            "avg_fitness": 0.0,
            "avg_ic": 0.0,
            "avg_lift": 0.0,
        }

        if n_events_col:
            result["pairs"] = registry.filter(pl.col("n_events") == 2).height
            result["triples"] = registry.filter(pl.col("n_events") == 3).height

        if active_col:
            result["active"] = registry.filter(pl.col("active")).height

        if "fitness" in registry.columns:
            result["avg_fitness"] = float(registry.select(pl.col("fitness").mean()).item() or 0)
        if "ic" in registry.columns:
            result["avg_ic"] = float(registry.select(pl.col("ic").mean()).item() or 0)
        if "lift" in registry.columns:
            result["avg_lift"] = float(registry.select(pl.col("lift").mean()).item() or 0)

        return result

    # ================================================================
    # Internal: Data Loading
    # ================================================================

    def _load_single_events(self) -> pl.DataFrame:
        """加载单事件数据 (Layer 1+2: State/Transition)"""
        path = PathGuard.get_events_path("single", "single_events.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Single events not found at {path}")
            return pl.DataFrame()
        df = PathGuard.read_parquet(path)
        logger.info(f"Loaded {df.height} single event records (Layer 1+2)")
        return df

    def _load_critical_events(self) -> pl.DataFrame:
        """加载临界事件数据 (Layer 3: Critical)"""
        from trainer.genome.critical_event_engine import CriticalEventEngine
        try:
            df = CriticalEventEngine.load_events()
            if not df.is_empty():
                logger.info(f"Loaded {df.height} critical event records (Layer 3)")
            else:
                logger.info("No critical events available (Layer 3)")
            return df
        except Exception as e:
            logger.warning(f"Failed to load critical events: {e}")
            return pl.DataFrame()

    def _load_propagation_events(self) -> pl.DataFrame:
        """加载传播事件数据 (Layer 4: Propagation)"""
        from trainer.genome.propagation_event_engine import PropagationEventEngine
        try:
            df = PropagationEventEngine.load_events()
            if not df.is_empty():
                logger.info(f"Loaded {df.height} propagation event records (Layer 4)")
            else:
                logger.info("No propagation events available (Layer 4)")
            return df
        except Exception as e:
            logger.warning(f"Failed to load propagation events: {e}")
            return pl.DataFrame()

    def _load_cs(self) -> pl.DataFrame:
        """加载横截面因子数据"""
        cs_path = PathGuard.get_cs_path("daily")
        if not PathGuard.exists(cs_path):
            logger.error(f"CS data not found at {cs_path}")
            return pl.DataFrame()
        df = PathGuard.read_parquet(cs_path)
        logger.info(f"Loaded CS data: {df.height} rows")
        return df

    # ================================================================
    # Internal: Data Sampling
    # ================================================================

    def _sample_recent_data(
        self,
        single_events_df: pl.DataFrame,
        cs_df: pl.DataFrame,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """采样最近N年数据, 减少计算量

        Returns:
            (sampled_single_events, sampled_cs)
        """
        # 获取CS数据最新日期
        max_date = cs_df.select(pl.col("date").max()).item()
        if max_date is None:
            return single_events_df, cs_df

        from datetime import timedelta
        approx_days = self.DISCOVERY_YEARS * 366
        cutoff_date = max_date - timedelta(days=approx_days)

        cs_before = cs_df.height
        cs_df = cs_df.filter(pl.col("date") >= cutoff_date)
        logger.info(f"CS data sampled: {cs_before} → {cs_df.height} rows (last {self.DISCOVERY_YEARS} years)")

        if "date" in single_events_df.columns:
            ev_before = single_events_df.height
            single_events_df = single_events_df.filter(pl.col("date") >= cutoff_date)
            logger.info(f"Events sampled: {ev_before} → {single_events_df.height} rows (last {self.DISCOVERY_YEARS} years)")

        return single_events_df, cs_df

    def _sample_recent_events(
        self,
        events_df: pl.DataFrame,
        cs_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """采样最近N年事件数据

        Args:
            events_df: Critical/Propagation事件DataFrame
            cs_df: CS数据 (用于获取最新日期)

        Returns:
            采样后的事件DataFrame
        """
        if events_df.is_empty() or "date" not in events_df.columns:
            return events_df

        max_date = cs_df.select(pl.col("date").max()).item()
        if max_date is None:
            return events_df

        from datetime import timedelta
        approx_days = self.DISCOVERY_YEARS * 366
        cutoff_date = max_date - timedelta(days=approx_days)

        before = events_df.height
        events_df = events_df.filter(pl.col("date") >= cutoff_date)
        logger.info(f"Events sampled: {before} → {events_df.height} rows (last {self.DISCOVERY_YEARS} years)")
        return events_df

    # ================================================================
    # Internal: 4-Layer Event Merge
    # ================================================================

    def _merge_all_events(
        self,
        single_events_df: pl.DataFrame,
        critical_events_df: pl.DataFrame,
        propagation_events_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """合并4层事件到统一格式

        统一格式: [date, code, event_name, intensity]

        Layer 1+2: factor_id + "_" + transition_id → event_name
        Layer 3: "L3_" + event_name
        Layer 4: "L4_" + event_name

        Args:
            single_events_df: Layer 1+2 事件
            critical_events_df: Layer 3 事件
            propagation_events_df: Layer 4 事件

        Returns:
            统一格式的事件DataFrame
        """
        fragments: list[pl.DataFrame] = []

        # Layer 1+2: State/Transition events
        if not single_events_df.is_empty() and "factor_id" in single_events_df.columns:
            l12 = single_events_df.with_columns(
                (pl.col("factor_id").cast(pl.Utf8) + "_" + pl.col("transition_id").cast(pl.Utf8)).alias("event_name")
            ).select([
                pl.col("date"),
                pl.col("code"),
                pl.col("event_name"),
                pl.col("intensity") if "intensity" in single_events_df.columns else pl.lit(1.0, dtype=pl.Float32).alias("intensity"),
            ])
            fragments.append(l12)
            logger.info(f"Layer 1+2: {l12.height} events")

        # Layer 3: Critical events
        if not critical_events_df.is_empty() and "event_name" in critical_events_df.columns:
            l3 = critical_events_df.with_columns(
                ("L3_" + pl.col("event_name")).alias("event_name")
            ).select([
                pl.col("date"),
                pl.col("code"),
                pl.col("event_name"),
                pl.col("intensity"),
            ])
            fragments.append(l3)
            logger.info(f"Layer 3: {l3.height} critical events")

        # Layer 4: Propagation events
        if not propagation_events_df.is_empty() and "event_name" in propagation_events_df.columns:
            l4 = propagation_events_df.with_columns(
                ("L4_" + pl.col("event_name")).alias("event_name")
            ).select([
                pl.col("date"),
                pl.col("code"),
                pl.col("event_name"),
                pl.col("intensity"),
            ])
            fragments.append(l4)
            logger.info(f"Layer 4: {l4.height} propagation events")

        if not fragments:
            return pl.DataFrame(schema={
                "date": pl.Date,
                "code": pl.Utf8,
                "event_name": pl.Utf8,
                "intensity": pl.Float32,
            })

        result = pl.concat(fragments, how="diagonal_relaxed")
        logger.info(f"Merged 4-layer events: {result.height} total rows")
        return result

    # ================================================================
    # Internal: Forward Returns
    # ================================================================

    def _prepare_forward_returns(self, cs_df: pl.DataFrame) -> pl.DataFrame:
        """准备前向收益列

        从raw daily数据加载close价格，计算5日前向收益。
        """
        if "fwd_ret_5d" in cs_df.columns:
            return cs_df

        # 尝试从raw daily数据加载close
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        close_df = self._load_close_prices()
        if close_df is not None and not close_df.is_empty():
            # Join close prices to CS data
            join_col = symbol_col
            if join_col not in close_df.columns and "symbol" in close_df.columns:
                close_df = close_df.rename({"symbol": join_col})

            cs_df = cs_df.join(
                close_df.select([join_col, "date", "close"]),
                on=[join_col, "date"],
                how="left",
            )
            logger.info(f"Joined close prices: {cs_df['close'].null_count()} nulls out of {cs_df.height}")

        if "close" not in cs_df.columns or cs_df["close"].null_count() == cs_df.height:
            logger.warning("No close prices available, using factor-based IC proxy")
            # Fallback: use first factor column as proxy for ranking
            factor_cols = [c for c in cs_df.columns if c not in ("date", "symbol", "code", "year", "month")]
            if factor_cols:
                # Use the first factor as a proxy "return" for IC computation
                cs_df = cs_df.with_columns(
                    pl.col(factor_cols[0]).alias("fwd_ret_5d")
                )
                logger.info(f"Using {factor_cols[0]} as fwd_ret_5d proxy")
            return cs_df

        cs_df = cs_df.sort([symbol_col, "date"])
        cs_df = cs_df.with_columns(
            (pl.col("close").shift(-5).over(symbol_col) / pl.col("close") - 1)
            .alias("fwd_ret_5d")
        )

        return cs_df

    def _load_close_prices(self) -> Optional[pl.DataFrame]:
        """从raw daily数据加载close价格"""
        try:
            raw_path = PathGuard.get_raw_path("daily")
            if not PathGuard.exists(raw_path):
                return None

            # Read the most recent partition to get close prices
            # Raw data is stored partitioned by year/month
            recent_files = sorted(raw_path.glob("**/data.parquet"))[-24:]  # Last 2 years
            if not recent_files:
                return None

            dfs = []
            for f in recent_files:
                df = PathGuard.read_parquet(f)
                if "close" in df.columns:
                    cols = ["symbol", "date", "close"]
                    available = [c for c in cols if c in df.columns]
                    dfs.append(df.select(available))

            if dfs:
                return pl.concat(dfs, how="diagonal_relaxed")
        except Exception as e:
            logger.warning(f"Failed to load close prices from raw data: {e}")

        return None

    # ================================================================
    # Internal: Event Pivot (replaces bitmap index)
    # ================================================================

    def _build_event_pivot(
        self,
        event_names: list[str],
        single_events_df: pl.DataFrame,
        cs_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """Pivot events into wide format: (date, code) × event_name → bool

        支持4层事件统一格式 (date, code, event_name, intensity)

        Args:
            event_names: 事件名称列表 (只保留这些事件)
            single_events_df: 事件DataFrame (可能是4层合并后的统一格式)
            cs_df: 横截面数据

        Returns:
            pivoted DataFrame with columns: date, code, event_1, event_2, ... (bool)
        """
        event_name_set = set(event_names)

        # 判断输入格式: 统一格式有event_name列, 旧格式有factor_id列
        if "event_name" in single_events_df.columns:
            # 统一格式 (4层合并后)
            events = single_events_df.filter(
                pl.col("event_name").is_in(event_name_set)
            )
            if events.is_empty():
                logger.warning("No events match screened set after filtering")
                return pl.DataFrame()

            code_col = "code" if "code" in events.columns else "symbol"
            events_unique = events.select(["date", code_col, "event_name"]).unique()
        else:
            # 旧格式 (Layer 1+2 only)
            events = single_events_df.with_columns(
                (pl.col("factor_id") + "_" + pl.col("transition_id")).alias("event_name")
            )
            events = events.filter(pl.col("event_name").is_in(event_name_set))

            if events.is_empty():
                logger.warning("No events match screened set after filtering")
                return pl.DataFrame()

            code_col = "code" if "code" in events.columns else "symbol"
            events_unique = events.select(["date", code_col, "event_name"]).unique()

        # 添加bool标记
        events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))

        # Pivot: (date, code) × event_name → bool
        pivoted = events_unique.pivot(
            on="event_name",
            index=["date", code_col],
            values="_active",
        )

        # 填充null为False, 转为bool
        event_cols = [c for c in pivoted.columns if c not in ("date", code_col)]
        fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
        pivoted = pivoted.with_columns(fill_exprs)

        # 重命名code列统一为code
        if code_col != "code":
            pivoted = pivoted.rename({code_col: "code"})

        logger.info(
            f"Built event pivot: {pivoted.height} rows × {len(event_cols)} events"
        )

        return pivoted

    # ================================================================
    # Internal: Polars-native IC computation
    # ================================================================

    def _compute_rank_ic_polars(
        self,
        df: pl.DataFrame,
        event_col: str,
        ret_col: str,
    ) -> float:
        """使用polars向量化计算rank IC

        按日期分组, 计算事件列和收益列的Spearman rank相关系数,
        然后取所有日期的均值

        Args:
            df: 含日期、事件列、收益列的DataFrame
            event_col: 事件列名 (bool/int)
            ret_col: 收益列名 (float)

        Returns:
            平均IC值
        """
        # 过滤有效收益
        valid_df = df.filter(pl.col(ret_col).is_not_null())

        # 按日期分组计算rank IC (使用pl.corr在聚合内直接计算)
        daily_ic = (
            valid_df.group_by("date")
            .agg([
                pl.corr(
                    pl.col(event_col).rank(method="ordinal").cast(pl.Float64),
                    pl.col(ret_col).rank(method="ordinal").cast(pl.Float64),
                ).alias("_ic"),
                pl.col(event_col).sum().cast(pl.Int32).alias("_n_active"),
                pl.len().alias("_n_total"),
            ])
            .filter(
                (pl.col("_n_total") >= self.MIN_SAMPLE_COUNT)
                & (pl.col("_n_active") >= 5)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        if daily_ic.height < 10:
            return 0.0

        return float(daily_ic.select(pl.col("_ic").mean()).item())

    def _compute_rank_ic_with_stability(
        self,
        df: pl.DataFrame,
        event_col: str,
        ret_col: str,
    ) -> tuple[float, float, int]:
        """计算rank IC, stability, support

        Returns:
            (mean_ic, stability, support)
        """
        valid_df = df.filter(pl.col(ret_col).is_not_null())

        daily_ic = (
            valid_df.group_by("date")
            .agg([
                pl.corr(
                    pl.col(event_col).rank(method="ordinal").cast(pl.Float64),
                    pl.col(ret_col).rank(method="ordinal").cast(pl.Float64),
                ).alias("_ic"),
                pl.col(event_col).sum().cast(pl.Int32).alias("_n_active"),
                pl.len().alias("_n_total"),
            ])
            .filter(
                (pl.col("_n_total") >= self.MIN_SAMPLE_COUNT)
                & (pl.col("_n_active") >= 5)
                & pl.col("_ic").is_not_null()
                & pl.col("_ic").is_finite()
            )
        )

        support = daily_ic.height
        if support < 10:
            return 0.0, 0.0, 0

        mean_ic = float(daily_ic.select(pl.col("_ic").mean()).item())
        stability = float(daily_ic.select(
            (pl.col("_ic") > 0).mean()
        ).item())

        return mean_ic, stability, support

    # ================================================================
    # Internal: Stage 1 - Screen Single Events (polars-native)
    # ================================================================

    def _screen_single_events(
        self, all_events_df: pl.DataFrame, cs_df: pl.DataFrame
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Stage 1: 筛选有预测力的单事件 (4层事件统一处理)

        使用polars pivot + 向量化IC计算代替bitmap

        Args:
            all_events_df: 合并后的4层事件 (date, code, event_name, intensity)
            cs_df: CS因子数据

        Returns:
            (screened_events, pivoted_df)
            screened_events: 筛选后的单事件 (event_name, ic, stability, support)
            pivoted_df: pivot宽表, 供后续Stage 2/3复用
        """
        logger.info("Stage 1: Screening events from 4 layers...")

        # 获取所有唯一事件
        unique_events = (
            all_events_df.select("event_name")
            .unique()
            .sort("event_name")
            .to_series()
            .to_list()
        )
        logger.info(f"Total unique events across 4 layers: {len(unique_events)}")

        # 构建pivot宽表
        code_col = "code" if "code" in all_events_df.columns else "symbol"

        events_unique = all_events_df.select(["date", code_col, "event_name"]).unique()
        events_unique = events_unique.with_columns(pl.lit(True).alias("_active"))

        pivoted = events_unique.pivot(
            on="event_name",
            index=["date", code_col],
            values="_active",
        )

        # 填充null为False
        event_cols = [c for c in pivoted.columns if c not in ("date", code_col)]
        fill_exprs = [pl.col(c).fill_null(False).alias(c) for c in event_cols]
        pivoted = pivoted.with_columns(fill_exprs)

        # 重命名code列统一为code
        if code_col != "code":
            pivoted = pivoted.rename({code_col: "code"})

        logger.info(f"Built pivot: {pivoted.height} rows × {len(event_cols)} events")

        # 准备CS数据用于IC计算
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        if "fwd_ret_5d" not in cs_df.columns:
            logger.error("No fwd_ret_5d in cs_df, cannot compute IC")
            return pl.DataFrame(schema=self._screened_schema()), pivoted

        # Join pivot with forward returns
        cs_ret = cs_df.select([
            pl.col(symbol_col).alias("code"),
            "date",
            "fwd_ret_5d",
        ])

        joined = pivoted.join(cs_ret, on=["date", "code"], how="inner")

        # 过滤有效收益
        joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

        if joined.height == 0:
            logger.warning("No valid rows after joining pivot with forward returns")
            return pl.DataFrame(schema=self._screened_schema()), pivoted

        # 向量化计算每个事件的IC
        event_metrics = []
        for ev_name in event_cols:
            # 计算rank IC
            mean_ic, stability, support = self._compute_rank_ic_with_stability(
                joined, ev_name, "fwd_ret_5d"
            )

            if support < 10:
                continue

            # Critical/Propagation事件使用更宽松的IC阈值 (提前发现信号)
            is_critical = ev_name.startswith("L3_")
            is_propagation = ev_name.startswith("L4_")
            ic_threshold = self.IC_THRESHOLD * 0.5 if (is_critical or is_propagation) else self.IC_THRESHOLD
            stability_threshold = self.STABILITY_THRESHOLD * 0.8 if (is_critical or is_propagation) else self.STABILITY_THRESHOLD

            if abs(mean_ic) > ic_threshold and stability > stability_threshold:
                event_metrics.append({
                    "event_name": ev_name,
                    "ic": mean_ic,
                    "stability": stability,
                    "support": support,
                })

        if not event_metrics:
            logger.warning("No events passed screening")
            return pl.DataFrame(schema=self._screened_schema()), pivoted

        screened = pl.DataFrame(event_metrics, schema=self._screened_schema())

        # 按IC绝对值降序, 取Top
        screened = screened.with_columns(
            pl.col("ic").abs().alias("_abs_ic")
        ).sort("_abs_ic", descending=True).drop("_abs_ic").head(self.MAX_SCREENED)

        # 统计各层事件通过筛选的数量
        l12_count = sum(1 for e in event_metrics if not e["event_name"].startswith("L3_") and not e["event_name"].startswith("L4_"))
        l3_count = sum(1 for e in event_metrics if e["event_name"].startswith("L3_"))
        l4_count = sum(1 for e in event_metrics if e["event_name"].startswith("L4_"))
        logger.info(
            f"Stage 1: {len(event_metrics)} events passed screening "
            f"(L1+2: {l12_count}, L3 Critical: {l3_count}, L4 Propagation: {l4_count}), "
            f"kept top {screened.height}"
        )

        # 精简pivot: 只保留screened事件的列
        screened_names = screened.select("event_name").to_series().to_list()
        keep_cols = ["date", "code"] + [c for c in screened_names if c in pivoted.columns]
        pivoted_screened = pivoted.select(keep_cols)

        return screened, pivoted_screened

    # ================================================================
    # Internal: Polars-native Pair/Triple Computation
    # ================================================================

    def _compute_pairs_polars(
        self,
        pair_candidates: list[tuple[str, str]],
        pivoted_df: pl.DataFrame,
        cs_df: pl.DataFrame,
        screened_events: pl.DataFrame,
    ) -> list[dict]:
        """使用polars向量化计算配对IC

        核心思路: 对每个pair, 在pivoted_df上计算AND,
        然后join CS数据计算rank IC

        Args:
            pair_candidates: 配对列表 [(ev1, ev2), ...]
            pivoted_df: pivot宽表 (date, code, event_1, event_2, ...)
            cs_df: CS数据
            screened_events: 筛选后的事件

        Returns:
            结果dict列表
        """
        event_ic_map = dict(
            screened_events.select("event_name", "ic").iter_rows()
        )

        # 准备CS前向收益
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        cs_ret = cs_df.select([
            pl.col(symbol_col).alias("code"),
            "date",
            "fwd_ret_5d",
        ])

        # Join pivot with forward returns (一次join, 所有pair复用)
        joined = pivoted_df.join(cs_ret, on=["date", "code"], how="inner")
        joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

        if joined.height == 0:
            logger.warning("No valid rows after joining pivot with forward returns")
            return []

        # 批量计算: 对每个pair, 计算AND列, 然后统一计算IC
        # 为避免内存爆炸, 分批处理
        results = []
        batch_size = 50  # 每批50个pair

        for batch_start in range(0, len(pair_candidates), batch_size):
            batch = pair_candidates[batch_start:batch_start + batch_size]

            # 为本批pair构建AND表达式
            and_exprs = []
            pair_labels = []

            for ev1, ev2 in batch:
                if ev1 not in pivoted_df.columns or ev2 not in pivoted_df.columns:
                    continue
                label = f"_combo_{ev1}__{ev2}"
                and_exprs.append(
                    (pl.col(ev1) & pl.col(ev2)).alias(label)
                )
                pair_labels.append((ev1, ev2, label))

            if not pair_labels:
                continue

            # 一次性添加所有AND列
            batch_df = joined.with_columns(and_exprs)

            # 对每个AND列计算IC
            for ev1, ev2, label in pair_labels:
                mean_ic, stability, support = self._compute_rank_ic_with_stability(
                    batch_df, label, "fwd_ret_5d"
                )

                if support < 10 or abs(mean_ic) < 0.005:
                    continue

                # 计算lift
                ic1 = abs(event_ic_map.get(ev1, 0.0))
                ic2 = abs(event_ic_map.get(ev2, 0.0))
                avg_single_ic = (ic1 + ic2) / 2.0
                lift = abs(mean_ic) / avg_single_ic if avg_single_ic > 0 else 0.0

                # Critical/Propagation fitness加成
                lift_boost = self._compute_lift_boost(ev1, ev2)
                adjusted_lift = lift * lift_boost

                # Fitness
                fitness = (
                    self.W_IC * abs(mean_ic)
                    + self.W_STABILITY * stability
                    + self.W_SUPPORT * min(support / 500.0, 1.0)
                    + self.W_LIFT * min(adjusted_lift / 2.0, 1.0)
                )

                sig = "+".join(sorted([ev1, ev2]))
                results.append({
                    "event_signature": sig,
                    "ic": mean_ic,
                    "stability": stability,
                    "support": support,
                    "lift": adjusted_lift,
                    "fitness": fitness,
                })

        return results

    def _compute_triples_polars(
        self,
        triple_candidates: list[tuple[str, str, str]],
        pivoted_df: pl.DataFrame,
        cs_df: pl.DataFrame,
        event_ic_map: dict[str, float],
    ) -> list[dict]:
        """使用polars向量化计算三元IC

        Args:
            triple_candidates: 三元列表 [(ev1, ev2, ev3), ...]
            pivoted_df: pivot宽表
            cs_df: CS数据
            event_ic_map: 事件IC映射

        Returns:
            结果dict列表
        """
        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        cs_ret = cs_df.select([
            pl.col(symbol_col).alias("code"),
            "date",
            "fwd_ret_5d",
        ])

        # Join pivot with forward returns
        joined = pivoted_df.join(cs_ret, on=["date", "code"], how="inner")
        joined = joined.filter(pl.col("fwd_ret_5d").is_not_null())

        if joined.height == 0:
            return []

        results = []
        batch_size = 30  # 三元更少, 每批30个

        for batch_start in range(0, len(triple_candidates), batch_size):
            batch = triple_candidates[batch_start:batch_start + batch_size]

            and_exprs = []
            triple_labels = []

            for ev1, ev2, ev3 in batch:
                if any(ev not in pivoted_df.columns for ev in [ev1, ev2, ev3]):
                    continue
                label = f"_combo_{ev1}__{ev2}__{ev3}"
                and_exprs.append(
                    (pl.col(ev1) & pl.col(ev2) & pl.col(ev3)).alias(label)
                )
                triple_labels.append((ev1, ev2, ev3, label))

            if not triple_labels:
                continue

            batch_df = joined.with_columns(and_exprs)

            for ev1, ev2, ev3, label in triple_labels:
                mean_ic, stability, support = self._compute_rank_ic_with_stability(
                    batch_df, label, "fwd_ret_5d"
                )

                if support < 10 or abs(mean_ic) < 0.005:
                    continue

                # 计算lift
                ic1 = abs(event_ic_map.get(ev1, 0.0))
                ic2 = abs(event_ic_map.get(ev2, 0.0))
                ic3 = abs(event_ic_map.get(ev3, 0.0))
                avg_single_ic = (ic1 + ic2 + ic3) / 3.0
                lift = abs(mean_ic) / avg_single_ic if avg_single_ic > 0 else 0.0

                # Critical/Propagation fitness加成
                lift_boost = self._compute_lift_boost(ev1, ev2, ev3)
                adjusted_lift = lift * lift_boost

                # Fitness (三元要求更高lift)
                fitness = (
                    self.W_IC * abs(mean_ic)
                    + self.W_STABILITY * stability
                    + self.W_SUPPORT * min(support / 300.0, 1.0)
                    + self.W_LIFT * min(adjusted_lift / 2.0, 1.0)
                )

                sig = "+".join(sorted([ev1, ev2, ev3]))
                results.append({
                    "event_signature": sig,
                    "ic": mean_ic,
                    "stability": stability,
                    "support": support,
                    "lift": adjusted_lift,
                    "fitness": fitness,
                })

        return results

    # ================================================================
    # Internal: Schema Definitions
    # ================================================================

    @staticmethod
    def _compute_lift_boost(*event_names: str) -> float:
        """计算Critical/Propagation事件的lift加成

        规则:
        - 含Critical事件: 1.3x
        - 含Propagation事件: 1.5x
        - 同时含Critical+Propagation: 1.8x
        - 纯Layer 1+2: 1.0x

        Args:
            event_names: 事件名称列表

        Returns:
            lift加成系数
        """
        has_critical = any(e.startswith("L3_") for e in event_names)
        has_propagation = any(e.startswith("L4_") for e in event_names)

        if has_critical and has_propagation:
            return ComboEventEngine.CRITICAL_PROPAGATION_BOOST
        elif has_propagation:
            return ComboEventEngine.PROPAGATION_LIFT_BOOST
        elif has_critical:
            return ComboEventEngine.CRITICAL_LIFT_BOOST
        return 1.0

    @staticmethod
    def _registry_schema() -> dict:
        return {
            "combo_event_id": pl.Utf8,
            "event_signature": pl.Utf8,
            "semantic_label": pl.Utf8,
            "semantic_description": pl.Utf8,
            "ic": pl.Float64,
            "stability": pl.Float64,
            "support": pl.Int64,
            "lift": pl.Float64,
            "fitness": pl.Float64,
            "n_events": pl.Int32,
            "active": pl.Boolean,
        }

    @staticmethod
    def _pair_result_schema() -> dict:
        return {
            "event_signature": pl.Utf8,
            "ic": pl.Float64,
            "stability": pl.Float64,
            "support": pl.Int64,
            "lift": pl.Float64,
            "fitness": pl.Float64,
        }

    @staticmethod
    def _screened_schema() -> dict:
        return {
            "event_name": pl.Utf8,
            "ic": pl.Float64,
            "stability": pl.Float64,
            "support": pl.Int64,
        }

    # ================================================================
    # Internal: ID Assignment & Semantic Labels
    # ================================================================

    @staticmethod
    def _assign_combo_ids(df: pl.DataFrame, start_from: int = 1) -> pl.DataFrame:
        """分配 combo_event_id (CE_0001 格式)"""
        ids = [f"CE_{i:04d}" for i in range(start_from, start_from + df.height)]
        return df.with_columns(pl.Series("combo_event_id", ids, dtype=pl.Utf8))

    def _assign_semantic_labels(self, df: pl.DataFrame) -> pl.DataFrame:
        """为组合事件分配语义标签和描述"""
        labels = []
        descriptions = []

        for sig in df.select("event_signature").to_series().to_list():
            events = sig.split("+")
            label = self._infer_semantic_label(events)
            desc = self._infer_semantic_description(events, label)
            labels.append(label)
            descriptions.append(desc)

        return df.with_columns([
            pl.Series("semantic_label", labels, dtype=pl.Utf8),
            pl.Series("semantic_description", descriptions, dtype=pl.Utf8),
            pl.lit(True).alias("active"),
        ])

    def _infer_semantic_label(self, events: list[str]) -> str:
        """从事件组合推断语义标签 (支持4层事件)"""
        # 提取状态关键词
        states = set()
        layer_tags = set()
        for ev in events:
            # 识别事件层级
            if ev.startswith("L3_"):
                layer_tags.add("Critical")
                # L3_compression → COMPRESSION
                parts = ev[3:].upper()  # 去掉L3_前缀
                # 提取关键词: L3_DRIFT_UP_RSI1 → DRIFT_UP
                for key in ["COMPRESSION", "DRIFT_UP", "DRIFT_DOWN",
                            "DIVERGENCE_BULL", "DIVERGENCE_BEAR", "SYNCHRONIZATION"]:
                    if key in parts:
                        states.add(key)
                        break
                else:
                    states.add(parts.split("_")[0] if "_" in parts else parts)
            elif ev.startswith("L4_"):
                layer_tags.add("Propagation")
                # L4_propagation_follower → PROPAGATION_FOLLOWER
                parts = ev[3:].upper()
                for key in ["PROPAGATION_EXPANDING", "PROPAGATION_LEADER", "PROPAGATION_FOLLOWER"]:
                    if key in parts:
                        states.add(key)
                        break
                else:
                    states.add("PROPAGATION")
            else:
                # Layer 1+2: factor_transition 格式
                parts = ev.split("_", 1)
                if len(parts) >= 2:
                    transition = parts[1]
                    for state in transition.split("→"):
                        states.add(state)

        # 匹配语义标签
        matched = []
        for state in states:
            if state in self._SEMANTIC_LABELS:
                matched.append(self._SEMANTIC_LABELS[state])

        # 添加层级标签
        if "Critical" in layer_tags and "Propagation" in layer_tags:
            matched.append("Critical+Propagation Alpha")
        elif "Critical" in layer_tags:
            matched.append("Pre-Breakout Signal")
        elif "Propagation" in layer_tags:
            matched.append("Sector Contagion Signal")

        if not matched:
            return "Behavior Pattern"

        # 去重并组合
        unique_labels = list(dict.fromkeys(matched))
        if len(unique_labels) == 1:
            return unique_labels[0]

        return " + ".join(unique_labels[:3])

    def _infer_semantic_description(
        self, events: list[str], label: str
    ) -> str:
        """从事件组合推断语义描述 (支持4层事件)"""
        descs = []
        for ev in events:
            if ev.startswith("L3_"):
                # Critical event
                event_key = ev[3:]  # 去掉L3_前缀
                if "compression_setup" in event_key:
                    descs.append("低波动率能量蓄积(临界)")
                elif "decel_bull" in event_key:
                    factor = event_key.replace("decel_bull_", "")
                    descs.append(f"{factor}牛市减速漂移(临界)")
                elif "decel_bear" in event_key:
                    factor = event_key.replace("decel_bear_", "")
                    descs.append(f"{factor}熊市减速漂移(临界)")
                elif "div_build_bull" in event_key:
                    factor = event_key.replace("div_build_bull_", "")
                    descs.append(f"价格与{factor}看涨分歧构建(临界)")
                elif "div_build_bear" in event_key:
                    factor = event_key.replace("div_build_bear_", "")
                    descs.append(f"价格与{factor}看跌分歧构建(临界)")
                elif "sync_bull" in event_key:
                    descs.append("多因子同步看涨进入临界区(临界)")
                elif "sync_bear" in event_key:
                    descs.append("多因子同步看跌进入临界区(临界)")
                else:
                    descs.append(f"临界事件({event_key})")
            elif ev.startswith("L4_"):
                # Propagation event
                event_key = ev[3:]  # 去掉L4_前缀
                if "expanding" in event_key:
                    descs.append("板块活跃度扩张(传播)")
                elif "leader" in event_key:
                    descs.append("板块龙头异动(传播)")
                elif "follower" in event_key:
                    descs.append("板块跟风股入场(传播)")
                else:
                    descs.append(f"传播事件({event_key})")
            else:
                # Layer 1+2
                parts = ev.split("_", 1)
                factor = parts[0]
                transition = parts[1] if len(parts) > 1 else ""
                if "→" in transition:
                    from_state, to_state = transition.split("→", 1)
                    descs.append(f"{factor}从{from_state}转为{to_state}")
                else:
                    descs.append(f"{factor}处于{transition}")

        if len(descs) <= 2:
            return "，".join(descs) + "的共振行为"
        else:
            return "，".join(descs[:2]) + f"等{len(descs)}个信号的共振行为"
