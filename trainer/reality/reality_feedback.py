"""Reality Feedback - ACOS 2.1-7 实盘反馈。

计算 Reality Score 并反馈到物种存活评估。

ACOS 2.1-7 核心变更:
  Reality Score = historical_weight × Historical + live_weight × Live
    historical_weight 从 0.7 起步，随时间递减（更多实盘数据 → 更信任实盘）
  RS_t = 0.90 × RS_(t-1) + 0.10 × RecentReality (EMA 更新)
  Species Survival = 0.5 × Historical Fitness + 0.5 × Reality Score (EMA)

存储: storage/reality/reality_scores.parquet
"""
import polars as pl
from typing import Optional
from datetime import datetime

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("reality_feedback", "trainhub")

# ---------------------------------------------------------------------------
# Feedback Schema
# ---------------------------------------------------------------------------
FEEDBACK_SCHEMA = {
    "date": pl.Utf8,
    "species_id": pl.Utf8,
    "prediction_accuracy": pl.Float64,
    "ic_score": pl.Float64,
    "return_score": pl.Float64,
    "turnover_penalty": pl.Float64,
    "drawdown_penalty": pl.Float64,
    "reality_score": pl.Float64,
    "historical_fitness": pl.Float64,
    "survival_score": pl.Float64,
    "historical_rs": pl.Float64,
    "live_rs": pl.Float64,
    "historical_weight": pl.Float64,
    "live_weight": pl.Float64,
}

# EMA decay factor for RS update
_RS_EMA_ALPHA = 0.10

# Weight transition thresholds (days of live data)
_WEIGHT_SCHEDULE = [
    # (days_threshold, historical_weight, live_weight)
    (0, 0.7, 0.3),    # Start: trust historical more
    (60, 0.5, 0.5),   # After 60 days: equal trust
    (180, 0.2, 0.8),  # After 180 days: trust live more
]


class RealityFeedback:
    """ACOS 2.1-7 实盘反馈。

    计算 Reality Score 并反馈到物种存活评估。
    支持 Historical/Live 分离评分与 EMA 更新。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def compute_reality_score(
        cls,
        species_id: Optional[str] = None,
        date_str: Optional[str] = None,
    ) -> dict:
        """计算指定物种的 Reality Score (Historical/Live 分离)。

        Historical RS: 来自离线回测 (species_registry fitness)
        Live RS: 来自近期 reality records
        Combined: RS = historical_weight × Historical + live_weight × Live

        historical_weight 从 0.7 起步，随实盘数据增多递减。

        Args:
            species_id: 物种 ID。
            date_str: 日期字符串。

        Returns:
            包含各分量和最终 Reality Score 的字典。
        """
        from trainer.reality.reality_monitor import RealityMonitor

        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        if species_id is None:
            return cls._empty_score()

        # --- Historical RS ---
        historical_fitness = cls._get_historical_fitness(species_id)
        historical_rs = historical_fitness  # Use fitness as historical RS proxy

        # --- Live RS ---
        records = RealityMonitor._load_records()
        if records.is_empty():
            return cls._empty_score_with_ids(species_id, date_str, historical_rs)

        species_records = records.filter(pl.col("species_id") == species_id)
        if species_records.is_empty():
            return cls._empty_score_with_ids(species_id, date_str, historical_rs)

        # Compute live RS components
        direction_correct = species_records.filter(
            (pl.col("predicted_return") * pl.col("actual_return")) > 0
        ).height
        prediction_accuracy = direction_correct / species_records.height if species_records.height > 0 else 0.0

        avg_ic = float(species_records["ic"].mean()) if "ic" in species_records.columns else 0.0
        ic_score = max(0.0, min(1.0, (avg_ic + 1.0) / 2.0))

        avg_return = float(species_records["actual_return"].mean()) if "actual_return" in species_records.columns else 0.0
        return_score = max(0.0, min(1.0, 0.5 + avg_return * 5.0))

        avg_turnover = float(species_records["turnover"].mean()) if "turnover" in species_records.columns else 0.0
        turnover_penalty = max(0.0, 1.0 - avg_turnover)

        avg_drawdown = float(species_records["max_drawdown"].mean()) if "max_drawdown" in species_records.columns else 0.0
        drawdown_penalty = max(0.0, 1.0 + avg_drawdown)

        live_rs = (
            0.30 * prediction_accuracy
            + 0.20 * ic_score
            + 0.20 * return_score
            + 0.15 * turnover_penalty
            + 0.15 * drawdown_penalty
        )
        live_rs = max(0.0, min(1.0, live_rs))

        # --- Determine weights based on live data age ---
        n_live_days = cls._count_live_days(species_id, date_str)
        historical_weight, live_weight = cls._get_weights(n_live_days)

        # --- Combined RS ---
        reality_score = historical_weight * historical_rs + live_weight * live_rs
        reality_score = max(0.0, min(1.0, reality_score))

        return {
            "species_id": species_id,
            "date": date_str,
            "prediction_accuracy": prediction_accuracy,
            "ic_score": ic_score,
            "return_score": return_score,
            "turnover_penalty": turnover_penalty,
            "drawdown_penalty": drawdown_penalty,
            "reality_score": reality_score,
            "historical_rs": historical_rs,
            "live_rs": live_rs,
            "historical_weight": historical_weight,
            "live_weight": live_weight,
        }

    @classmethod
    def update_reality_score_ema(cls, species_id: str) -> float:
        """EMA 更新 Reality Score: RS_t = 0.90 × RS_(t-1) + 0.10 × RecentReality。

        加载上一次的 RS，计算最近 3/5/10 天的 RecentReality，
        应用 EMA 更新并保存。

        Args:
            species_id: 物种 ID。

        Returns:
            更新后的 RS 值。
        """
        from trainer.reality.reality_registry import RealityRegistry

        # Get previous RS
        previous_rs = RealityRegistry.get_latest_score(species_id)
        if previous_rs is None:
            previous_rs = cls._get_historical_fitness(species_id)

        # Compute RecentReality from last records across all horizons
        from trainer.reality.reality_monitor import RealityMonitor
        records = RealityMonitor._load_records()

        if records.is_empty():
            return previous_rs

        species_records = records.filter(pl.col("species_id") == species_id)
        if species_records.is_empty():
            return previous_rs

        # Take recent records (last 10 entries as proxy for 3/5/10 day windows)
        if "date" in species_records.columns:
            species_records = species_records.sort("date", descending=True).head(10)

        if species_records.is_empty():
            return previous_rs

        # Compute RecentReality: direction accuracy as proxy
        direction_correct = species_records.filter(
            (pl.col("predicted_return") * pl.col("actual_return")) > 0
        ).height
        recent_reality = direction_correct / species_records.height if species_records.height > 0 else 0.0

        # EMA update
        new_rs = (1.0 - _RS_EMA_ALPHA) * previous_rs + _RS_EMA_ALPHA * recent_reality
        new_rs = max(0.0, min(1.0, new_rs))

        # Save updated RS to registry
        date_str = datetime.now().strftime("%Y-%m-%d")
        score_row = pl.DataFrame([{
            "date": date_str,
            "species_id": species_id,
            "prediction_accuracy": 0.0,
            "ic_score": 0.0,
            "return_score": 0.0,
            "turnover_penalty": 0.0,
            "drawdown_penalty": 0.0,
            "reality_score": new_rs,
            "historical_fitness": cls._get_historical_fitness(species_id),
            "survival_score": 0.0,
            "historical_rs": previous_rs,
            "live_rs": recent_reality,
            "historical_weight": 0.0,
            "live_weight": 0.0,
        }])
        RealityRegistry.register(score_row)

        logger.info(
            f"EMA RS update: {species_id} "
            f"RS_{previous_rs:.4f} -> {new_rs:.4f} "
            f"(RecentReality={recent_reality:.4f})"
        )

        return new_rs

    @classmethod
    def feedback_species_survival(
        cls,
        species_id: Optional[str] = None,
        date_str: Optional[str] = None,
    ) -> dict:
        """计算物种存活评分并反馈 (ACOS 2.1-7 EMA 版)。

        Species Survival = 0.5 × Historical Fitness + 0.5 × Reality Score
        其中 Reality Score 使用 EMA 更新后的值。

        Args:
            species_id: 物种 ID。
            date_str: 日期字符串。

        Returns:
            包含 survival_score 和各分量的字典。
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        if species_id is None:
            return {
                "date": date_str,
                "species_id": "",
                "prediction_accuracy": 0.0,
                "ic_score": 0.0,
                "return_score": 0.0,
                "turnover_penalty": 0.0,
                "drawdown_penalty": 0.0,
                "reality_score": 0.0,
                "historical_fitness": 0.0,
                "survival_score": 0.0,
                "historical_rs": 0.0,
                "live_rs": 0.0,
                "historical_weight": 0.7,
                "live_weight": 0.3,
            }

        # Get Reality Score with Historical/Live split
        reality = cls.compute_reality_score(species_id, date_str)
        reality_score = reality.get("reality_score", 0.0)

        # Apply EMA update
        ema_rs = cls.update_reality_score_ema(species_id)

        # Get Historical Fitness
        historical_fitness = cls._get_historical_fitness(species_id)

        # Compute survival score using EMA-updated RS
        survival_score = 0.5 * historical_fitness + 0.5 * ema_rs

        result = {
            "date": date_str,
            "species_id": species_id,
            "prediction_accuracy": reality.get("prediction_accuracy", 0.0),
            "ic_score": reality.get("ic_score", 0.0),
            "return_score": reality.get("return_score", 0.0),
            "turnover_penalty": reality.get("turnover_penalty", 0.0),
            "drawdown_penalty": reality.get("drawdown_penalty", 0.0),
            "reality_score": ema_rs,
            "historical_fitness": historical_fitness,
            "survival_score": survival_score,
            "historical_rs": reality.get("historical_rs", 0.0),
            "live_rs": reality.get("live_rs", 0.0),
            "historical_weight": reality.get("historical_weight", 0.7),
            "live_weight": reality.get("live_weight", 0.3),
        }

        # Record feedback
        cls._record_feedback(result)

        logger.info(
            f"Species {species_id}: survival={survival_score:.4f} "
            f"(fitness={historical_fitness:.4f}, ema_rs={ema_rs:.4f})"
        )

        return result

    @classmethod
    def check_evolution_trigger(cls, n_days: int = 20) -> dict:
        """检查是否需要触发进化。

        触发条件:
        1. 灭绝率 > 40% (最近 n_days 内 survival_score < 0.3 的物种比例)
        2. 平均 RS 连续 10+ 天下降

        Args:
            n_days: 检查最近 N 天。

        Returns:
            包含 should_evolve, reason, details 的字典。
        """
        from trainer.reality.reality_registry import RealityRegistry

        registry = RealityRegistry.load()
        if registry.is_empty():
            return {
                "should_evolve": False,
                "reason": "No registry data",
                "details": {},
            }

        # --- Condition 1: Extinction ratio ---
        # Get latest survival scores
        latest = RealityRegistry.get_latest()
        if latest.is_empty():
            return {
                "should_evolve": False,
                "reason": "No latest scores",
                "details": {},
            }

        total_species = latest.height
        extinct_count = latest.filter(pl.col("survival_score") < 0.3).height if "survival_score" in latest.columns else 0
        extinction_ratio = extinct_count / total_species if total_species > 0 else 0.0

        # --- Condition 2: Average RS declining ---
        rs_declining = False
        rs_decline_days = 0

        if "date" in registry.columns and "reality_score" in registry.columns:
            # Compute daily average RS
            daily_avg = (
                registry.group_by("date")
                .agg(pl.col("reality_score").mean().alias("avg_rs"))
                .sort("date", descending=True)
                .head(n_days)
                .sort("date")
            )

            if daily_avg.height >= 10:
                avg_rs_list = daily_avg["avg_rs"].to_list()
                # Check consecutive decline
                decline_count = 0
                for i in range(len(avg_rs_list) - 1, 0, -1):
                    if avg_rs_list[i] < avg_rs_list[i - 1]:
                        decline_count += 1
                    else:
                        break
                rs_decline_days = decline_count
                rs_declining = decline_count >= 10

        # Determine trigger
        should_evolve = extinction_ratio > 0.4 or rs_declining
        reasons = []
        if extinction_ratio > 0.4:
            reasons.append(f"Extinction ratio {extinction_ratio:.1%} > 40%")
        if rs_declining:
            reasons.append(f"Average RS declining for {rs_decline_days} days")

        reason = "; ".join(reasons) if reasons else "No evolution trigger"

        return {
            "should_evolve": should_evolve,
            "reason": reason,
            "details": {
                "extinction_ratio": extinction_ratio,
                "extinct_count": extinct_count,
                "total_species": total_species,
                "rs_declining": rs_declining,
                "rs_decline_days": rs_decline_days,
            },
        }

    @classmethod
    def get_feedback_history(cls, species_id: Optional[str] = None, n: int = 30) -> pl.DataFrame:
        """获取反馈历史。

        Args:
            species_id: 物种 ID。不传则返回所有物种。
            n: 返回的记录数。

        Returns:
            反馈历史 DataFrame。
        """
        path = PathGuard.get_reality_path("scores", "reality_scores.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=FEEDBACK_SCHEMA)

        history = PathGuard.read_parquet(path)
        if history.is_empty():
            return history

        if species_id and "species_id" in history.columns:
            history = history.filter(pl.col("species_id") == species_id)

        if "date" in history.columns:
            history = history.sort("date", descending=True)

        return history.head(n)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _empty_score(cls) -> dict:
        """返回空的评分字典。"""
        return {
            "species_id": "",
            "date": "",
            "prediction_accuracy": 0.0,
            "ic_score": 0.0,
            "return_score": 0.0,
            "turnover_penalty": 0.0,
            "drawdown_penalty": 0.0,
            "reality_score": 0.0,
            "historical_rs": 0.0,
            "live_rs": 0.0,
            "historical_weight": 0.7,
            "live_weight": 0.3,
        }

    @classmethod
    def _empty_score_with_ids(cls, species_id: str, date_str: str, historical_rs: float) -> dict:
        """返回带 ID 的空评分字典。"""
        return {
            "species_id": species_id,
            "date": date_str,
            "prediction_accuracy": 0.0,
            "ic_score": 0.0,
            "return_score": 0.0,
            "turnover_penalty": 0.0,
            "drawdown_penalty": 0.0,
            "reality_score": historical_rs,
            "historical_rs": historical_rs,
            "live_rs": 0.0,
            "historical_weight": 0.7,
            "live_weight": 0.3,
        }

    @classmethod
    def _get_historical_fitness(cls, species_id: str) -> float:
        """获取物种的历史 Fitness。

        Args:
            species_id: 物种 ID。

        Returns:
            历史 Fitness 值。
        """
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            return 0.0

        species_df = PathGuard.read_parquet(path)
        if species_df.is_empty():
            return 0.0

        matched = species_df.filter(pl.col("species_id") == species_id)
        if matched.is_empty():
            return 0.0

        if "fitness" in matched.columns:
            return float(matched["fitness"][0])
        return 0.0

    @classmethod
    def _count_live_days(cls, species_id: str, date_str: str) -> int:
        """计算物种的实盘数据天数。

        Args:
            species_id: 物种 ID。
            date_str: 当前日期。

        Returns:
            实盘数据天数。
        """
        from trainer.reality.reality_monitor import RealityMonitor

        records = RealityMonitor._load_records()
        if records.is_empty():
            return 0

        species_records = records.filter(pl.col("species_id") == species_id)
        if species_records.is_empty() or "date" not in species_records.columns:
            return 0

        # Count unique dates
        n_unique_dates = species_records["date"].n_unique()
        return n_unique_dates

    @classmethod
    def _get_weights(cls, n_live_days: int) -> tuple:
        """根据实盘数据天数获取 Historical/Live 权重。

        Args:
            n_live_days: 实盘数据天数。

        Returns:
            (historical_weight, live_weight) 元组。
        """
        historical_weight = 0.7
        live_weight = 0.3

        for threshold, hw, lw in _WEIGHT_SCHEDULE:
            if n_live_days >= threshold:
                historical_weight = hw
                live_weight = lw

        return historical_weight, live_weight

    @classmethod
    def _record_feedback(cls, result: dict) -> None:
        """记录反馈到 reality_scores.parquet。

        Args:
            result: 反馈结果字典。
        """
        path = PathGuard.get_reality_path("scores", "reality_scores.parquet")

        # Ensure all schema fields present
        row = {}
        for col in FEEDBACK_SCHEMA:
            row[col] = result.get(col, 0.0 if FEEDBACK_SCHEMA[col] != pl.Utf8 else "")

        new_row = pl.DataFrame([row], schema=FEEDBACK_SCHEMA)

        if PathGuard.exists(path):
            existing = PathGuard.read_parquet(path)
            # Migrate existing data if needed
            for col in FEEDBACK_SCHEMA:
                if col not in existing.columns:
                    default = 0.0 if FEEDBACK_SCHEMA[col] != pl.Utf8 else ""
                    existing = existing.with_columns(pl.lit(default).alias(col))
            combined = pl.concat([existing, new_row])
            PathGuard.write_parquet(combined, path)
        else:
            PathGuard.write_parquet(new_row, path)
