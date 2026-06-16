import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from datetime import date, timedelta
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("drift_monitor", "trainhub")


class DriftMonitor:
    def __init__(
        self,
        rolling_ic_window: int = 60,
        ic_drift_threshold: float = -0.005,
        ic_drift_consecutive_days: int = 20,
        distribution_shift_threshold: float = 0.3,
        regime_transition_window: int = 20,
    ):
        self.rolling_ic_window = rolling_ic_window
        self.ic_drift_threshold = ic_drift_threshold
        self.ic_drift_consecutive_days = ic_drift_consecutive_days
        self.distribution_shift_threshold = distribution_shift_threshold
        self.regime_transition_window = regime_transition_window
        self.drift_history = {}
        self._load_history()

    def monitor_rolling_ic(
        self,
        daily_ic: pl.DataFrame,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        if daily_ic is None or daily_ic.is_empty():
            return {}

        if feature_names is None:
            feature_names = daily_ic["feature"].unique().to_list()

        results = {}
        for feature in feature_names:
            feature_ic = daily_ic.filter(pl.col("feature") == feature)
            if feature_ic.is_empty():
                continue

            ic_values = feature_ic.sort("date")["ic"].to_numpy()
            dates = feature_ic.sort("date")["date"].to_list()

            if len(ic_values) < self.rolling_ic_window:
                continue

            rolling_ics = self._compute_rolling_ic(ic_values)
            drift_status = self._detect_ic_drift(rolling_ics)

            results[feature] = {
                "rolling_ic_mean": float(np.mean(rolling_ics)),
                "rolling_ic_std": float(np.std(rolling_ics)),
                "recent_ic": float(ic_values[-1]) if len(ic_values) > 0 else 0.0,
                "trend_slope": self._compute_trend_slope(rolling_ics),
                "is_drifting": drift_status["is_drifting"],
                "drift_direction": drift_status["direction"],
                "consecutive_days": drift_status["consecutive_days"],
                "drift_severity": drift_status["severity"],
            }

        self._log_ic_drift_summary(results)
        return results

    def monitor_feature_distribution(
        self,
        current_df: pl.DataFrame,
        reference_df: pl.DataFrame,
        feature_names: List[str],
    ) -> Dict[str, Dict]:
        results = {}

        for feature in feature_names:
            if feature not in current_df.columns or feature not in reference_df.columns:
                continue

            current_vals = current_df[feature].drop_nulls().to_numpy()
            ref_vals = reference_df[feature].drop_nulls().to_numpy()

            if len(current_vals) < 100 or len(ref_vals) < 100:
                continue

            ks_stat = self._compute_ks_statistic(current_vals, ref_vals)
            mean_shift = self._compute_mean_shift(current_vals, ref_vals)
            std_ratio = self._compute_std_ratio(current_vals, ref_vals)
            is_shifted = ks_stat > self.distribution_shift_threshold or abs(mean_shift) > 0.5

            results[feature] = {
                "ks_statistic": float(ks_stat),
                "mean_shift": float(mean_shift),
                "std_ratio": float(std_ratio),
                "is_shifted": is_shifted,
                "shift_severity": self._classify_shift_severity(ks_stat, mean_shift),
            }

        self._log_distribution_shift_summary(results)
        return results

    def monitor_regime_transition(self, df: pl.DataFrame) -> Dict:
        if "regime_trend" not in df.columns or "date" not in df.columns:
            return {}

        regime_counts = df.group_by("date", maintain_order=True).agg(
            pl.col("regime_trend").mode().alias("dominant_regime")
        )

        dominant_regimes = regime_counts["dominant_regime"].to_list()
        dates = regime_counts["date"].to_list()

        transitions = []
        for i in range(1, len(dominant_regimes)):
            if dominant_regimes[i] != dominant_regimes[i - 1]:
                transitions.append({
                    "date": dates[i],
                    "from_regime": dominant_regimes[i - 1],
                    "to_regime": dominant_regimes[i],
                })

        recent_transitions = [t for t in transitions if len(transitions) - transitions.index(t) <= self.regime_transition_window]

        regime_duration = self._compute_regime_duration(regime_counts)

        return {
            "total_transitions": len(transitions),
            "recent_transitions": recent_transitions,
            "transition_frequency": len(recent_transitions) / self.regime_transition_window,
            "current_regime": dominant_regimes[-1] if dominant_regimes else None,
            "regime_duration": regime_duration,
            "is_regime_stable": len(recent_transitions) <= 1,
        }

    def monitor_prediction_dispersion(self, predictions: pl.DataFrame) -> Dict:
        if "score" not in predictions.columns:
            return {}

        scores = predictions["score"].drop_nulls().to_numpy()

        return {
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "max_score": float(np.max(scores)),
            "min_score": float(np.min(scores)),
            "dispersion_ratio": float(np.std(scores) / (np.mean(scores) + 1e-10)) if np.mean(scores) != 0 else 0,
            "top_bottom_ratio": float(np.max(scores) / (np.min(scores) + 1e-10)) if np.min(scores) != 0 else 0,
            "n_stocks": len(scores),
        }

    def monitor_turnover(self, prev_top_n: pl.DataFrame, curr_top_n: pl.DataFrame) -> Dict:
        if prev_top_n is None or curr_top_n is None:
            return {}

        prev_symbols = set(prev_top_n["symbol"].to_list())
        curr_symbols = set(curr_top_n["symbol"].to_list())

        intersection = prev_symbols & curr_symbols
        new_entries = curr_symbols - prev_symbols
        dropped_entries = prev_symbols - curr_symbols

        return {
            "prev_count": len(prev_symbols),
            "curr_count": len(curr_symbols),
            "common_count": len(intersection),
            "new_count": len(new_entries),
            "dropped_count": len(dropped_entries),
            "turnover_rate": len(new_entries) / len(curr_symbols) if len(curr_symbols) > 0 else 0.0,
            "retention_rate": len(intersection) / len(prev_symbols) if len(prev_symbols) > 0 else 0.0,
            "new_entries": list(new_entries),
            "dropped_entries": list(dropped_entries),
        }

    def monitor_rank_stability(self, predictions: pl.DataFrame, actual_returns: Optional[pl.DataFrame] = None) -> Dict:
        if "score" not in predictions.columns:
            return {}

        predictions = predictions.with_columns(
            pl.col("score").rank(method="average", descending=True).alias("predicted_rank")
        )

        results = {
            "predicted_rank_range": predictions["predicted_rank"].max() - predictions["predicted_rank"].min(),
            "top_10_concentration": self._compute_concentration(predictions, top_n=10),
            "bottom_10_concentration": self._compute_concentration(predictions, bottom_n=10),
        }

        if actual_returns is not None and "excess_return_5d" in actual_returns.columns:
            merged = predictions.join(actual_returns, on=["symbol", "date"], how="inner")
            if not merged.is_empty():
                rank_corr = self._compute_rank_correlation(merged, "predicted_rank", "excess_return_5d")
                results["rank_correlation"] = rank_corr

        return results

    def generate_drift_report(self, **kwargs) -> Dict:
        report = {
            "timestamp": date.today().isoformat(),
            "drift_status": {},
            "warnings": [],
            "actions": [],
        }

        if "rolling_ic" in kwargs:
            ic_results = kwargs["rolling_ic"]
            drifting_features = [f for f, r in ic_results.items() if r["is_drifting"]]
            report["drift_status"]["rolling_ic"] = {
                "n_features": len(ic_results),
                "n_drifting": len(drifting_features),
                "drifting_features": drifting_features,
            }
            if drifting_features:
                report["warnings"].append(f"{len(drifting_features)} features showing IC drift")
                report["actions"].append("Consider removing or retraining drifting features")

        if "distribution_shift" in kwargs:
            shift_results = kwargs["distribution_shift"]
            shifted_features = [f for f, r in shift_results.items() if r["is_shifted"]]
            report["drift_status"]["distribution_shift"] = {
                "n_features": len(shift_results),
                "n_shifted": len(shifted_features),
                "shifted_features": shifted_features,
            }
            if shifted_features:
                report["warnings"].append(f"{len(shifted_features)} features showing distribution shift")
                report["actions"].append("Consider re-normalizing features")

        if "regime_transition" in kwargs:
            regime_results = kwargs["regime_transition"]
            report["drift_status"]["regime_transition"] = regime_results
            if not regime_results.get("is_regime_stable", True):
                report["warnings"].append("Regime instability detected")
                report["actions"].append("Review regime-dependent model weights")

        if "prediction_dispersion" in kwargs:
            report["drift_status"]["prediction_dispersion"] = kwargs["prediction_dispersion"]

        if "turnover" in kwargs:
            turnover_results = kwargs["turnover"]
            report["drift_status"]["turnover"] = turnover_results
            if turnover_results.get("turnover_rate", 0) > 0.5:
                report["warnings"].append("High portfolio turnover detected")
                report["actions"].append("Review feature stability")

        if "rank_stability" in kwargs:
            report["drift_status"]["rank_stability"] = kwargs["rank_stability"]

        self._save_report(report)
        return report

    # ================================================================
    # Internal methods
    # ================================================================

    def _compute_rolling_ic(self, ic_values: np.ndarray) -> np.ndarray:
        n = len(ic_values)
        rolling = []
        for i in range(self.rolling_ic_window, n + 1):
            window = ic_values[i - self.rolling_ic_window : i]
            rolling.append(np.mean(window))
        return np.array(rolling)

    def _detect_ic_drift(self, rolling_ics: np.ndarray) -> Dict:
        if len(rolling_ics) < self.ic_drift_consecutive_days:
            return {"is_drifting": False, "direction": "stable", "consecutive_days": 0, "severity": "none"}

        recent_ics = rolling_ics[-self.ic_drift_consecutive_days :]
        consecutive_below_thresh = 0
        for ic in recent_ics:
            if ic < self.ic_drift_threshold:
                consecutive_below_thresh += 1
            else:
                consecutive_below_thresh = 0

        is_drifting = consecutive_below_thresh >= self.ic_drift_consecutive_days
        direction = "decay" if np.mean(recent_ics) < np.mean(rolling_ics[:-self.ic_drift_consecutive_days]) else "stable"

        if consecutive_below_thresh >= self.ic_drift_consecutive_days:
            severity = "severe"
        elif consecutive_below_thresh >= self.ic_drift_consecutive_days // 2:
            severity = "moderate"
        else:
            severity = "mild"

        return {
            "is_drifting": is_drifting,
            "direction": direction,
            "consecutive_days": consecutive_below_thresh,
            "severity": severity,
        }

    def _compute_trend_slope(self, values: np.ndarray) -> float:
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values))
        slope, _ = np.polyfit(x, values, 1)
        return float(slope)

    def _compute_ks_statistic(self, current: np.ndarray, reference: np.ndarray) -> float:
        from scipy.stats import ks_2samp
        try:
            stat, _ = ks_2samp(current, reference)
            return float(stat)
        except ImportError:
            return self._simple_ks(current, reference)

    def _simple_ks(self, current: np.ndarray, reference: np.ndarray) -> float:
        ecdf_current = np.sort(current)
        ecdf_reference = np.sort(reference)
        n1, n2 = len(ecdf_current), len(ecdf_reference)
        all_values = np.sort(np.concatenate([ecdf_current, ecdf_reference]))
        cdf1 = np.searchsorted(ecdf_current, all_values, side='right') / n1
        cdf2 = np.searchsorted(ecdf_reference, all_values, side='right') / n2
        return float(np.max(np.abs(cdf1 - cdf2)))

    def _compute_mean_shift(self, current: np.ndarray, reference: np.ndarray) -> float:
        ref_mean = np.mean(reference)
        current_mean = np.mean(current)
        ref_std = np.std(reference)
        return (current_mean - ref_mean) / (ref_std + 1e-10)

    def _compute_std_ratio(self, current: np.ndarray, reference: np.ndarray) -> float:
        ref_std = np.std(reference)
        current_std = np.std(current)
        return current_std / (ref_std + 1e-10)

    def _classify_shift_severity(self, ks_stat: float, mean_shift: float) -> str:
        if ks_stat > 0.5 or abs(mean_shift) > 1.0:
            return "severe"
        elif ks_stat > 0.3 or abs(mean_shift) > 0.5:
            return "moderate"
        elif ks_stat > 0.15 or abs(mean_shift) > 0.25:
            return "mild"
        else:
            return "none"

    def _compute_regime_duration(self, regime_counts: pl.DataFrame) -> Dict:
        durations = {}
        current_regime = None
        start_date = None

        for row in regime_counts.iter_rows(named=True):
            regime = row["dominant_regime"]
            date_val = row["date"]

            if regime != current_regime:
                if current_regime is not None and start_date is not None:
                    duration_days = (date_val - start_date).days
                    durations.setdefault(current_regime, []).append(duration_days)
                current_regime = regime
                start_date = date_val

        if current_regime is not None and start_date is not None:
            durations.setdefault(current_regime, []).append((date.today() - start_date).days)

        result = {}
        for regime, days_list in durations.items():
            result[regime] = {
                "count": len(days_list),
                "avg_days": float(np.mean(days_list)),
                "min_days": min(days_list),
                "max_days": max(days_list),
            }

        return result

    def _compute_concentration(self, df: pl.DataFrame, top_n: int = None, bottom_n: int = None) -> float:
        if top_n:
            top = df.sort("predicted_rank").head(top_n)
            return float(top["score"].sum() / df["score"].sum()) if df["score"].sum() != 0 else 0.0
        elif bottom_n:
            bottom = df.sort("predicted_rank", descending=True).head(bottom_n)
            return float(bottom["score"].sum() / df["score"].sum()) if df["score"].sum() != 0 else 0.0
        return 0.0

    def _compute_rank_correlation(self, df: pl.DataFrame, rank_col: str, return_col: str) -> float:
        ranks = df[rank_col].to_numpy()
        returns = df[return_col].to_numpy()
        mask = ~np.isnan(ranks) & ~np.isnan(returns)
        if mask.sum() < 2:
            return 0.0
        ranks = ranks[mask]
        returns = returns[mask]
        from scipy.stats import spearmanr
        try:
            corr, _ = spearmanr(ranks, returns)
            return float(corr)
        except ImportError:
            return self._simple_rank_corr(ranks, returns)

    def _simple_rank_corr(self, x: np.ndarray, y: np.ndarray) -> float:
        n = len(x)
        if n < 2:
            return 0.0
        rx = np.argsort(np.argsort(x))
        ry = np.argsort(np.argsort(y))
        dx = rx - np.mean(rx)
        dy = ry - np.mean(ry)
        return float(np.sum(dx * dy) / (np.sqrt(np.sum(dx ** 2)) * np.sqrt(np.sum(dy ** 2)) + 1e-10))

    def _load_history(self):
        history_path = PathGuard.get_project_root() / "storage" / "live_monitor" / "drift_history.json"
        if history_path.exists():
            try:
                data = json.loads(PathGuard.read_bytes(history_path).decode("utf-8"))
                self.drift_history = data
            except Exception:
                self.drift_history = {}

    def _save_report(self, report: Dict):
        reports_dir = PathGuard.get_project_root() / "storage" / "live_monitor"
        PathGuard.ensure_dir(reports_dir)
        report_path = reports_dir / f"{date.today().isoformat()}_drift.json"
        PathGuard.write_bytes(report_path, json.dumps(report, indent=2).encode("utf-8"))

        self.drift_history[date.today().isoformat()] = {
            "n_warnings": len(report.get("warnings", [])),
            "n_actions": len(report.get("actions", [])),
        }
        history_path = reports_dir / "drift_history.json"
        PathGuard.write_bytes(history_path, json.dumps(self.drift_history, indent=2).encode("utf-8"))

    def _log_ic_drift_summary(self, results: Dict):
        if not results:
            return

        drifting = [f for f, r in results.items() if r["is_drifting"]]
        moderate = [f for f, r in results.items() if r["drift_severity"] == "moderate"]
        severe = [f for f, r in results.items() if r["drift_severity"] == "severe"]

        logger.info("\n" + "=" * 70)
        logger.info("Rolling IC Drift Monitor Summary")
        logger.info("=" * 70)
        logger.info(f"Total features monitored: {len(results)}")
        logger.info(f"Features with drift detected: {len(drifting)}")
        logger.info(f"  - Mild: {len(drifting) - len(moderate) - len(severe)}")
        logger.info(f"  - Moderate: {len(moderate)}")
        logger.info(f"  - Severe: {len(severe)}")

        if severe:
            logger.info(f"\nSevere drift features: {severe}")

    def _log_distribution_shift_summary(self, results: Dict):
        if not results:
            return

        shifted = [f for f, r in results.items() if r["is_shifted"]]
        moderate = [f for f, r in results.items() if r["shift_severity"] == "moderate"]
        severe = [f for f, r in results.items() if r["shift_severity"] == "severe"]

        logger.info("\n" + "=" * 70)
        logger.info("Feature Distribution Shift Monitor")
        logger.info("=" * 70)
        logger.info(f"Total features monitored: {len(results)}")
        logger.info(f"Features with shift detected: {len(shifted)}")
        logger.info(f"  - Mild: {len(shifted) - len(moderate) - len(severe)}")
        logger.info(f"  - Moderate: {len(moderate)}")
        logger.info(f"  - Severe: {len(severe)}")

        if severe:
            logger.info(f"\nSevere shift features: {severe}")