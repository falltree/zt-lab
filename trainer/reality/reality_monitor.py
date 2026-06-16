"""Reality Monitor - ACOS 2.1-7 实盘监控。

记录预测与真实收益，检查预测准确性，计算 Reality Score。
支持多时间窗口 (T-3, T-5, T-10) 预测验证与 Reality Drift 监控。

存储: storage/reality/reality_records.parquet
"""
import polars as pl
from typing import Optional
from datetime import datetime, timedelta

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("reality_monitor", "trainhub")

# ---------------------------------------------------------------------------
# Record Schema
# ---------------------------------------------------------------------------
RECORD_SCHEMA = {
    "date": pl.Utf8,
    "species_id": pl.Utf8,
    "predicted_return": pl.Float64,
    "actual_return": pl.Float64,
    "ic": pl.Float64,
    "turnover": pl.Float64,
    "max_drawdown": pl.Float64,
    "n_predictions": pl.Int32,
    "horizon": pl.Utf8,
    "niche_signature": pl.Utf8,
}


class RealityMonitor:
    """ACOS 2.1-7 实盘监控。

    记录预测与真实收益，检查预测准确性，计算 Reality Score。
    支持多时间窗口预测验证与 Reality Drift 监控。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def record_prediction(
        cls,
        date_str: str,
        species_id: str,
        predicted_return: float,
        actual_return: float,
        ic: float = 0.0,
        turnover: float = 0.0,
        max_drawdown: float = 0.0,
        n_predictions: int = 0,
        horizon: str = "1D",
        niche_signature: str = "",
    ) -> None:
        """记录一条预测与真实收益对照记录。

        Args:
            date_str: 日期字符串。
            species_id: 物种 ID。
            predicted_return: 预测收益率。
            actual_return: 实际收益率。
            ic: 信息系数。
            turnover: 换手率。
            max_drawdown: 最大回撤。
            n_predictions: 预测数量。
            horizon: 预测时间窗口 ("3D", "5D", "10D")。
            niche_signature: 预测时的 niche 上下文。
        """
        records = cls._load_records()

        new_row = pl.DataFrame([{
            "date": date_str,
            "species_id": species_id,
            "predicted_return": predicted_return,
            "actual_return": actual_return,
            "ic": ic,
            "turnover": turnover,
            "max_drawdown": max_drawdown,
            "n_predictions": n_predictions,
            "horizon": horizon,
            "niche_signature": niche_signature,
        }])

        if records.is_empty():
            combined = new_row
        else:
            combined = pl.concat([records, new_row])

        cls._save_records(combined)
        logger.info(
            f"Recorded prediction: {species_id} on {date_str}, "
            f"predicted={predicted_return:.4f}, actual={actual_return:.4f}, "
            f"horizon={horizon}"
        )

    @classmethod
    def update_reality(cls, date_str: Optional[str] = None) -> dict:
        """处理 T-3, T-5, T-10 预测与实际收益的匹配更新。

        对于每个时间窗口，查找 T-N 天前的预测记录，
        从 CS 数据中匹配实际收益，更新 reality records。

        Args:
            date_str: 当前日期字符串。默认为今天。

        Returns:
            包含各窗口更新结果的字典。
        """
        if date_str is None:
            date_str = datetime.now().strftime("%Y-%m-%d")

        current_date = datetime.strptime(date_str, "%Y-%m-%d")
        horizons = {"3D": 3, "5D": 5, "10D": 10}
        results = {}

        for horizon_label, n_days in horizons.items():
            target_date = current_date - timedelta(days=n_days)
            target_date_str = target_date.strftime("%Y-%m-%d")

            # Find predictions made n_days ago for this horizon
            records = cls._load_records()
            if records.is_empty():
                results[horizon_label] = {"matched": 0, "updated": 0}
                continue

            pending = records.filter(
                (pl.col("date") == target_date_str)
                & (pl.col("horizon") == horizon_label)
            )

            if pending.is_empty():
                results[horizon_label] = {"matched": 0, "updated": 0}
                continue

            # Load actual returns from CS data
            actual_returns = cls._load_actual_returns(date_str, target_date_str)

            matched_count = 0
            updated_count = 0

            for row in pending.iter_rows(named=True):
                species_id = row["species_id"]
                if actual_returns is not None and not actual_returns.is_empty():
                    match = actual_returns.filter(pl.col("species_id") == species_id)
                    if not match.is_empty():
                        actual_return = float(match["actual_return"][0])
                        # Update the record with actual return
                        records = records.with_columns(
                            pl.when(
                                (pl.col("date") == target_date_str)
                                & (pl.col("species_id") == species_id)
                                & (pl.col("horizon") == horizon_label)
                            )
                            .then(pl.lit(actual_return))
                            .otherwise(pl.col("actual_return"))
                            .alias("actual_return")
                        )
                        updated_count += 1
                matched_count += 1

            if updated_count > 0:
                cls._save_records(records)

            results[horizon_label] = {
                "matched": matched_count,
                "updated": updated_count,
            }
            logger.info(
                f"Reality update {horizon_label}: matched={matched_count}, "
                f"updated={updated_count}"
            )

        return results

    @classmethod
    def check_accuracy(cls, species_id: Optional[str] = None, n_days: int = 20) -> dict:
        """检查预测准确性。

        Args:
            species_id: 物种 ID。不传则检查所有物种。
            n_days: 检查最近 N 天的记录。

        Returns:
            包含准确性统计的字典。
        """
        records = cls._load_records()
        if records.is_empty():
            return {"accuracy": 0.0, "n_records": 0, "direction_accuracy": 0.0}

        if species_id:
            records = records.filter(pl.col("species_id") == species_id)

        if "date" in records.columns:
            records = records.sort("date", descending=True).head(n_days)

        if records.is_empty():
            return {"accuracy": 0.0, "n_records": 0, "direction_accuracy": 0.0}

        # Direction accuracy: predicted and actual have same sign
        direction_correct = records.filter(
            (pl.col("predicted_return") * pl.col("actual_return")) > 0
        ).height

        direction_accuracy = direction_correct / records.height if records.height > 0 else 0.0

        # Mean absolute error
        mae = float((records["predicted_return"] - records["actual_return"]).abs().mean())

        # Correlation
        if records.height > 1:
            corr = float(records.select(
                pl.corr("predicted_return", "actual_return")
            ).item())
        else:
            corr = 0.0

        return {
            "accuracy": 1.0 - mae,
            "n_records": records.height,
            "direction_accuracy": direction_accuracy,
            "mean_absolute_error": mae,
            "correlation": corr,
        }

    @classmethod
    def get_reality_score(cls, species_id: str) -> float:
        """计算指定物种的 Reality Score。

        Reality Score = 30% Prediction Accuracy + 20% IC + 20% Return
                       + 15% Turnover Penalty + 15% Drawdown Penalty

        Args:
            species_id: 物种 ID。

        Returns:
            Reality Score [0, 1]。
        """
        records = cls._load_records()
        if records.is_empty():
            return 0.0

        species_records = records.filter(pl.col("species_id") == species_id)
        if species_records.is_empty():
            return 0.0

        # Component 1: Prediction Accuracy (30%)
        direction_correct = species_records.filter(
            (pl.col("predicted_return") * pl.col("actual_return")) > 0
        ).height
        prediction_accuracy = direction_correct / species_records.height if species_records.height > 0 else 0.0

        # Component 2: IC (20%)
        avg_ic = float(species_records["ic"].mean()) if "ic" in species_records.columns else 0.0
        ic_score = max(0.0, min(1.0, (avg_ic + 1.0) / 2.0))

        # Component 3: Return (20%)
        avg_return = float(species_records["actual_return"].mean()) if "actual_return" in species_records.columns else 0.0
        return_score = max(0.0, min(1.0, 0.5 + avg_return * 5.0))

        # Component 4: Turnover Penalty (15%)
        avg_turnover = float(species_records["turnover"].mean()) if "turnover" in species_records.columns else 0.0
        turnover_penalty = max(0.0, 1.0 - avg_turnover)

        # Component 5: Drawdown Penalty (15%)
        avg_drawdown = float(species_records["max_drawdown"].mean()) if "max_drawdown" in species_records.columns else 0.0
        drawdown_penalty = max(0.0, 1.0 + avg_drawdown)

        reality_score = (
            0.30 * prediction_accuracy
            + 0.20 * ic_score
            + 0.20 * return_score
            + 0.15 * turnover_penalty
            + 0.15 * drawdown_penalty
        )

        return max(0.0, min(1.0, reality_score))

    @classmethod
    def check_drift(cls, n_days: int = 20) -> dict:
        """Reality Drift Monitor - 检测物种是否持续失败。

        检查最近 n_days 内各策略类型的命中率，
        判断是否存在 Reality Drift。

        Args:
            n_days: 检查最近 N 天。

        Returns:
            包含 drift_status 和各策略 drift 信息的字典。
        """
        records = cls._load_records()
        if records.is_empty():
            return {
                "drift_status": "normal",
                "n_days": n_days,
                "strategy_drift": {},
                "summary": "No records available",
            }

        # Filter recent records
        if "date" in records.columns:
            records = records.sort("date", descending=True).head(n_days)

        if records.is_empty():
            return {
                "drift_status": "normal",
                "n_days": n_days,
                "strategy_drift": {},
                "summary": "No recent records",
            }

        # Load species registry for strategy_type mapping
        species_df = cls._load_species_registry()

        # Join records with strategy_type
        if species_df is not None and not species_df.is_empty():
            strategy_map = species_df.select("species_id", "strategy_type")
            records = records.join(strategy_map, on="species_id", how="left")
            records = records.with_columns(
                pl.col("strategy_type").fill_null("Unknown")
            )
        else:
            records = records.with_columns(pl.lit("Unknown").alias("strategy_type"))

        # Compute hit_rate per strategy_type
        strategy_groups = records.group_by("strategy_type").agg([
            pl.len().alias("total"),
            ((pl.col("predicted_return") * pl.col("actual_return") > 0).sum()).alias("hits"),
        ])

        strategy_drift = {}
        any_critical = False
        any_warning = False

        for row in strategy_groups.iter_rows(named=True):
            stype = row["strategy_type"]
            total = row["total"]
            hits = row["hits"]
            hit_rate = hits / total if total > 0 else 0.0

            if hit_rate < 0.3:
                status = "critical"
                any_critical = True
            elif hit_rate < 0.5:
                status = "warning"
                any_warning = True
            else:
                status = "normal"

            strategy_drift[stype] = {
                "hit_rate": hit_rate,
                "total": total,
                "hits": hits,
                "status": status,
            }

        if any_critical:
            drift_status = "critical"
        elif any_warning:
            drift_status = "warning"
        else:
            drift_status = "normal"

        return {
            "drift_status": drift_status,
            "n_days": n_days,
            "strategy_drift": strategy_drift,
            "summary": f"Drift status: {drift_status} across {len(strategy_drift)} strategy types",
        }

    @classmethod
    def get_reality_weight(cls, species_id: str, n_days: int = 20) -> float:
        """获取物种的 Reality 调整因子。

        基于最近 n_days 的命中率调整权重:
        - hit_rate > 60%: weight = 1.2
        - hit_rate 40-60%: weight = 1.0
        - hit_rate < 40%: weight = 0.7

        Args:
            species_id: 物种 ID。
            n_days: 检查最近 N 天。

        Returns:
            Reality 调整权重。
        """
        records = cls._load_records()
        if records.is_empty():
            return 1.0

        species_records = records.filter(pl.col("species_id") == species_id)

        if "date" in species_records.columns:
            species_records = species_records.sort("date", descending=True).head(n_days)

        if species_records.is_empty():
            return 1.0

        # Compute hit rate
        hits = species_records.filter(
            (pl.col("predicted_return") * pl.col("actual_return")) > 0
        ).height
        hit_rate = hits / species_records.height if species_records.height > 0 else 0.0

        if hit_rate > 0.6:
            return 1.2
        elif hit_rate >= 0.4:
            return 1.0
        else:
            return 0.7

    @classmethod
    def monitor_all(cls) -> dict:
        """监控所有物种的 Reality 状态。

        Returns:
            包含所有物种 Reality Score 和整体统计的字典。
        """
        records = cls._load_records()
        if records.is_empty():
            return {
                "n_species": 0,
                "n_records": 0,
                "species_scores": {},
                "overall_accuracy": 0.0,
            }

        species_ids = records["species_id"].unique().to_list()

        species_scores = {}
        for sid in species_ids:
            score = cls.get_reality_score(sid)
            species_scores[sid] = score

        # Overall accuracy
        direction_correct = records.filter(
            (pl.col("predicted_return") * pl.col("actual_return")) > 0
        ).height
        overall_accuracy = direction_correct / records.height if records.height > 0 else 0.0

        return {
            "n_species": len(species_ids),
            "n_records": records.height,
            "species_scores": species_scores,
            "overall_accuracy": overall_accuracy,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _load_records(cls) -> pl.DataFrame:
        """加载 Reality 记录。"""
        path = PathGuard.get_reality_path("records", "reality_records.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=RECORD_SCHEMA)
        df = PathGuard.read_parquet(path)
        # Migrate: add missing columns from old schema
        if "horizon" not in df.columns:
            df = df.with_columns(pl.lit("1D").alias("horizon"))
        if "niche_signature" not in df.columns:
            df = df.with_columns(pl.lit("").alias("niche_signature"))
        return df

    @classmethod
    def _save_records(cls, records_df: pl.DataFrame) -> None:
        """保存 Reality 记录。"""
        path = PathGuard.get_reality_path("records", "reality_records.parquet")
        PathGuard.write_parquet(records_df, path)

    @classmethod
    def _load_actual_returns(cls, current_date_str: str, target_date_str: str) -> Optional[pl.DataFrame]:
        """从 CS 数据加载实际收益。

        Args:
            current_date_str: 当前日期。
            target_date_str: 预测起始日期。

        Returns:
            包含 species_id 和 actual_return 的 DataFrame，或 None。
        """
        try:
            target_date = datetime.strptime(target_date_str, "%Y-%m-%d")
            year = target_date.year
            month = target_date.month

            cs_path = PathGuard.get_cs_path("daily", year=year, month=month)
            cs_files = PathGuard.list_files(cs_path, "*.parquet")

            if not cs_files:
                return None

            # Read CS data and compute actual return
            frames = []
            for f in cs_files:
                df = PathGuard.read_parquet(f)
                if not df.is_empty() and "date" in df.columns:
                    filtered = df.filter(pl.col("date") == target_date_str)
                    if not filtered.is_empty():
                        frames.append(filtered)

            if not frames:
                return None

            combined = pl.concat(frames)
            if "symbol" in combined.columns and "close" in combined.columns:
                result = combined.select(
                    pl.col("symbol").alias("species_id"),
                    pl.col("close").pct_change().alias("actual_return"),
                )
                return result

            return None
        except Exception as e:
            logger.warning(f"Failed to load actual returns: {e}")
            return None

    @classmethod
    def _load_species_registry(cls) -> Optional[pl.DataFrame]:
        """加载物种注册表。"""
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            return None
        return PathGuard.read_parquet(path)
