import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, Dict, List
from dataclasses import dataclass

import polars as pl
import numpy as np

from core.logger import Logger
from core.path_guard import PathGuard
from trainer.production.label_maturation import LabelMaturation

logger = Logger.get_logger("prediction_audit", "trainhub")


@dataclass
class AuditMetrics:
    """Prediction Audit Metrics"""
    date: str
    total_samples: int
    ic: float
    icir: float
    pos_rate: float
    top10_return: float
    top20_return: float
    hit_rate: float
    turnover: float
    regime_performance: Dict[str, float]
    feature_drift: Dict[str, float]


class PredictionAudit:
    """Prediction Audit Layer - Track prediction performance lifecycle"""

    def __init__(self, horizon: int = 5):
        self.horizon = horizon
        self.audit_dir = PathGuard.get_project_root() / "storage" / "online_learning" / "prediction_audit"
        self.alpha_lifecycle_dir = PathGuard.get_project_root() / "storage" / "online_learning" / "alpha_lifecycle"

        PathGuard.ensure_dir(self.audit_dir)
        PathGuard.ensure_dir(self.alpha_lifecycle_dir)

    def audit_prediction_date(self, pred_date: date) -> Optional[AuditMetrics]:
        """Audit a single prediction date (must be matured)"""
        from trainer.production.label_maturation import LabelMaturation

        maturation = LabelMaturation(self.horizon)
        labeled = maturation.compute_labels_for_date(pred_date)

        if labeled is None or labeled.is_empty():
            logger.warning(f"No labeled data for {pred_date}")
            return None

        return self._compute_audit_metrics(labeled)

    def audit_all_matured(self, reference_date: date = None) -> List[AuditMetrics]:
        """Audit all matured prediction dates"""
        if reference_date is None:
            reference_date = date.today()

        maturation = LabelMaturation(self.horizon)
        matured_dates = maturation.scan_matured_dates(reference_date)

        audited_dates = self._get_audited_dates()
        new_dates = [d for d in matured_dates if d not in audited_dates]

        logger.info(f"Auditing {len(new_dates)} new matured dates")

        all_metrics = []
        for pred_date in new_dates:
            metrics = self.audit_prediction_date(pred_date)
            if metrics:
                self._save_audit_metrics(metrics)
                all_metrics.append(metrics)

        return all_metrics

    def load_all_audit_metrics(self) -> Optional[pl.DataFrame]:
        """Load all historical audit metrics"""
        audit_files = list(self.audit_dir.glob("*.json"))
        if not audit_files:
            return None

        all_metrics = []
        for f in sorted(audit_files):
            try:
                with open(f, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
                    all_metrics.append(data)
            except Exception:
                continue

        if not all_metrics:
            return None

        return pl.DataFrame(all_metrics)

    def get_recent_performance(self, lookback_days: int = 60) -> Optional[Dict]:
        """Get recent aggregated performance"""
        metrics_df = self.load_all_audit_metrics()
        if metrics_df is None or metrics_df.is_empty():
            return None

        cutoff_date = date.today() - timedelta(days=lookback_days)
        recent = metrics_df.filter(pl.col("date") >= cutoff_date.isoformat())

        if recent.is_empty():
            return None

        return {
            "avg_ic": recent.select(pl.col("ic").mean()).item(),
            "avg_icir": recent.select(pl.col("icir").mean()).item(),
            "pos_rate": recent.select(pl.col("pos_rate").mean()).item(),
            "avg_top20_return": recent.select(pl.col("top20_return").mean()).item(),
            "sample_count": len(recent),
            "date_range": (recent["date"].min(), recent["date"].max()),
        }

    def get_alpha_decay(self, feature: str = None) -> Optional[Dict]:
        """Analyze alpha decay over time"""
        metrics_df = self.load_all_audit_metrics()
        if metrics_df is None or len(metrics_df) < 10:
            return None

        if "date" not in metrics_df.columns:
            return None

        # Compute rolling IC decay
        metrics_df = metrics_df.sort("date")

        decay_data = {}
        for window in [5, 10, 20, 40]:
            if len(metrics_df) >= window:
                recent_window = metrics_df.tail(window)
                decay_data[f"ic_{window}d"] = recent_window.select(pl.col("ic").mean()).item()
                decay_data[f"pos_rate_{window}d"] = recent_window.select(pl.col("pos_rate").mean()).item()

        return decay_data

    def _compute_audit_metrics(self, labeled_df: pl.DataFrame) -> Optional[AuditMetrics]:
        """Compute comprehensive audit metrics from labeled prediction"""
        if labeled_df.is_empty():
            return None

        pred_date = labeled_df["date"][0] if "date" in labeled_df.columns else str(date.today())

        total_samples = len(labeled_df)

        # IC & IR
        if "score" in labeled_df.columns and "excess_return_5d" in labeled_df.columns:
            valid = labeled_df.filter(pl.col("score").is_not_null() & pl.col("excess_return_5d").is_not_null())

            if len(valid) < 50:
                logger.warning(f"Too few valid samples ({len(valid)}) for {pred_date}")
                return None

            ic = valid.select(pl.corr("score", "excess_return_5d")).item()
            ic = ic if ic is not None else 0.0

            # Compute ICIR (simple version: IC / std(IC))
            icir = 0.0

            # Positive rate
            pos_rate = (valid["excess_return_5d"] > 0).mean()

            # Top N returns
            sorted_valid = valid.sort("score", descending=True)
            top10 = sorted_valid.head(10)
            top20 = sorted_valid.head(20)

            top10_return = top10.select(pl.col("excess_return_5d").mean()).item()
            top20_return = top20.select(pl.col("excess_return_5d").mean()).item()
            top10_return = top10_return if top10_return is not None else 0.0
            top20_return = top20_return if top20_return is not None else 0.0

            # Hit rate (top N > 0)
            hit_rate = (top20["excess_return_5d"] > 0).mean()

            # Turnover (simplified)
            turnover = 0.0

            # Regime performance (if available)
            regime_perf = {}
            if "regime_trend" in valid.columns:
                try:
                    by_regime = valid.group_by("regime_trend").agg([
                        pl.col("excess_return_5d").mean().alias("avg_return"),
                        pl.col("score").count().alias("count")
                    ])
                    for row in by_regime.iter_rows(named=True):
                        regime_id = row["regime_trend"]
                        avg_ret = row["avg_return"] if row["avg_return"] is not None else 0.0
                        regime_perf[f"regime_{regime_id}"] = avg_ret
                except Exception:
                    pass

            # Feature drift (simplified)
            feature_drift = {}

            return AuditMetrics(
                date=pred_date,
                total_samples=total_samples,
                ic=ic,
                icir=icir,
                pos_rate=pos_rate,
                top10_return=top10_return,
                top20_return=top20_return,
                hit_rate=hit_rate,
                turnover=turnover,
                regime_performance=regime_perf,
                feature_drift=feature_drift
            )

        return None

    def _save_audit_metrics(self, metrics: AuditMetrics):
        """Save audit metrics to disk"""
        output_path = self.audit_dir / f"{metrics.date}.json"

        data = {
            "date": metrics.date,
            "total_samples": metrics.total_samples,
            "ic": metrics.ic,
            "icir": metrics.icir,
            "pos_rate": metrics.pos_rate,
            "top10_return": metrics.top10_return,
            "top20_return": metrics.top20_return,
            "hit_rate": metrics.hit_rate,
            "turnover": metrics.turnover,
            "regime_performance": metrics.regime_performance,
            "feature_drift": metrics.feature_drift,
            "audit_timestamp": time.time()
        }

        with open(output_path, 'w', encoding='utf-8') as fp:
            json.dump(data, fp, indent=2)

        logger.info(f"Saved audit for {metrics.date}: IC={metrics.ic:.4f}")

    def _get_audited_dates(self) -> set:
        """Get dates that have already been audited"""
        dates = set()
        for f in self.audit_dir.glob("*.json"):
            try:
                dates.add(date.fromisoformat(f.stem))
            except ValueError:
                continue
        return dates

    def print_audit_summary(self):
        """Print summary of all audits"""
        metrics_df = self.load_all_audit_metrics()
        if metrics_df is None or metrics_df.is_empty():
            logger.info("No audit data available")
            return

        logger.info("=" * 80)
        logger.info("Prediction Audit Summary")
        logger.info("=" * 80)
        logger.info(f"  Total audited dates: {len(metrics_df)}")
        logger.info(f"  Date range: {metrics_df['date'].min()} ~ {metrics_df['date'].max()}")

        avg_ic = metrics_df.select(pl.col("ic").mean()).item()
        avg_ic = avg_ic if avg_ic is not None else 0.0
        avg_pos_rate = metrics_df.select(pl.col("pos_rate").mean()).item()
        avg_pos_rate = avg_pos_rate if avg_pos_rate is not None else 0.0
        avg_top20 = metrics_df.select(pl.col("top20_return").mean()).item()
        avg_top20 = avg_top20 if avg_top20 is not None else 0.0

        logger.info(f"  Avg IC: {avg_ic:.4f}")
        logger.info(f"  Avg pos rate: {avg_pos_rate:.2%}")
        logger.info(f"  Avg top20 return: {avg_top20:.2f}%")

        # Recent performance
        recent = self.get_recent_performance(20)
        if recent:
            logger.info(f"  Last 20d avg IC: {recent['avg_ic']:.4f}")

        logger.info("=" * 80)

        # Save lifecycle summary
        lifecycle_path = self.alpha_lifecycle_dir / "summary.json"
        with open(lifecycle_path, 'w', encoding='utf-8') as fp:
            json.dump({
                "last_audit": metrics_df['date'].max(),
                "total_audits": len(metrics_df),
                "avg_ic": avg_ic,
                "recent_20d_ic": recent['avg_ic'] if recent else None,
                "summary_date": date.today().isoformat()
            }, fp, indent=2)

