import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.logger import Logger
from trainer.research.research_cache import ResearchCache

logger = Logger.get_logger("alpha_drift_engine", "trainhub")

REGIME_NAMES = {0: "bear", 1: "sideways", 2: "bull"}


class AlphaDriftEngine:

    def __init__(
        self,
        regime_col: str = "regime_trend",
        return_col: str = "excess_return_5d",
        ic_window: int = 60,
        drift_threshold: float = 0.5,
        regime_transition_window: int = 20,
    ):
        self.regime_col = regime_col
        self.return_col = return_col
        self.ic_window = ic_window
        self.drift_threshold = drift_threshold
        self.regime_transition_window = regime_transition_window

    def analyze_from_cache(
        self,
        research: ResearchCache,
        df: pl.DataFrame,
        score_col: str = "score",
    ) -> Dict:
        if score_col not in df.columns or self.return_col not in df.columns:
            logger.error("Missing score or return column")
            return {}

        report = {}
        report["ic_drift"] = self._detect_ic_drift(df, score_col)
        report["feature_drift"] = self._detect_feature_drift_from_cache(research)
        report["regime_transition"] = self._detect_regime_transition(df)
        report["prediction_dispersion"] = self._detect_prediction_dispersion(df, score_col)
        report["alpha_decay"] = self._detect_alpha_decay(df, score_col)

        overall_health = self._compute_overall_health(report)
        report["overall_health"] = overall_health

        self._print_report(report)
        return report

    def _detect_feature_drift_from_cache(self, research: ResearchCache) -> Dict:
        drift_df = research.compute_drift()
        if drift_df.is_empty():
            return {"status": "insufficient_data", "drifting_features": 0}

        drifting = drift_df.filter(
            (pl.col("ic_drift") > self.drift_threshold) | (pl.col("drift_direction") == "reversed")
        )
        stable = drift_df.filter(
            (pl.col("ic_drift") <= self.drift_threshold) & (pl.col("drift_direction") == "same")
        )

        top_drifting = []
        for row in drifting.sort("ic_drift", descending=True).head(10).iter_rows(named=True):
            top_drifting.append({
                "feature": row["feature"],
                "ic_first": float(row.get("ic_first", 0)),
                "ic_second": float(row.get("ic_second", 0)),
                "drift": float(row.get("ic_drift", 0)),
                "direction": row.get("drift_direction", "unknown"),
            })

        n_total = len(drift_df)
        n_drifting = len(drifting)

        return {
            "status": "drifting" if n_drifting > n_total * 0.3 else "stable",
            "drifting_count": n_drifting,
            "stable_count": len(stable),
            "drift_ratio": n_drifting / max(n_total, 1),
            "top_drifting": top_drifting,
        }

    def analyze(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        score_col: str = "score",
    ) -> Dict:
        if score_col not in df.columns or self.return_col not in df.columns:
            logger.error("Missing score or return column")
            return {}

        report = {}
        report["ic_drift"] = self._detect_ic_drift(df, score_col)
        report["feature_drift"] = self._detect_feature_drift(df, feature_cols)
        report["regime_transition"] = self._detect_regime_transition(df)
        report["prediction_dispersion"] = self._detect_prediction_dispersion(df, score_col)
        report["alpha_decay"] = self._detect_alpha_decay(df, score_col)

        overall_health = self._compute_overall_health(report)
        report["overall_health"] = overall_health

        self._print_report(report)
        return report

    def _detect_ic_drift(
        self,
        df: pl.DataFrame,
        score_col: str,
    ) -> Dict:
        dates = sorted(df["date"].unique().to_list())
        if len(dates) < self.ic_window * 2:
            return {"status": "insufficient_data", "drift_score": 0}

        mid = len(dates) // 2
        first_half_dates = set(dates[:mid])
        second_half_dates = set(dates[mid:])

        first_half = df.filter(pl.col("date").is_in(first_half_dates))
        second_half = df.filter(pl.col("date").is_in(second_half_dates))

        ic_first = self._compute_period_ic(first_half, score_col)
        ic_second = self._compute_period_ic(second_half, score_col)

        drift_score = abs(ic_first - ic_second) / (abs(ic_first) + 1e-10)
        direction = "same" if ic_first * ic_second > 0 else "reversed"

        status = "stable"
        if drift_score > self.drift_threshold:
            status = "drifting"
        if direction == "reversed":
            status = "reversed"

        recent_dates = set(dates[-self.ic_window:])
        recent_df = df.filter(pl.col("date").is_in(recent_dates))
        ic_recent = self._compute_period_ic(recent_df, score_col)

        return {
            "status": status,
            "drift_score": float(drift_score),
            "ic_first_half": float(ic_first),
            "ic_second_half": float(ic_second),
            "ic_recent": float(ic_recent),
            "direction": direction,
        }

    def _detect_feature_drift(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
    ) -> Dict:
        dates = sorted(df["date"].unique().to_list())
        if len(dates) < self.ic_window * 2:
            return {"status": "insufficient_data", "drifting_features": 0}

        mid = len(dates) // 2
        first_half_dates = set(dates[:mid])
        second_half_dates = set(dates[mid:])

        first_half = df.filter(pl.col("date").is_in(first_half_dates))
        second_half = df.filter(pl.col("date").is_in(second_half_dates))

        actual_return_col = self.return_col
        if actual_return_col not in df.columns:
            actual_return_col = "future_return"

        drifting_features = []
        stable_features = []

        sample_cols = feature_cols[:50]

        for col in sample_cols:
            if col not in df.columns:
                continue

            ic_first = self._compute_feature_ic(first_half, col, actual_return_col)
            ic_second = self._compute_feature_ic(second_half, col, actual_return_col)

            if abs(ic_first) < 0.001 and abs(ic_second) < 0.001:
                continue

            drift = abs(ic_first - ic_second) / (abs(ic_first) + 1e-10)
            direction = "same" if ic_first * ic_second > 0 else "reversed"

            if drift > self.drift_threshold or direction == "reversed":
                drifting_features.append({
                    "feature": col,
                    "ic_first": float(ic_first),
                    "ic_second": float(ic_second),
                    "drift": float(drift),
                    "direction": direction,
                })
            else:
                stable_features.append(col)

        return {
            "status": "drifting" if len(drifting_features) > len(sample_cols) * 0.3 else "stable",
            "drifting_count": len(drifting_features),
            "stable_count": len(stable_features),
            "drift_ratio": len(drifting_features) / max(len(sample_cols), 1),
            "top_drifting": sorted(drifting_features, key=lambda x: x["drift"], reverse=True)[:10],
        }

    def _detect_regime_transition(
        self,
        df: pl.DataFrame,
    ) -> Dict:
        if self.regime_col not in df.columns:
            return {"status": "unknown"}

        dates = sorted(df["date"].unique().to_list())
        if len(dates) < self.regime_transition_window:
            return {"status": "insufficient_data"}

        recent_dates = set(dates[-self.regime_transition_window:])
        recent_df = df.filter(pl.col("date").is_in(recent_dates))

        recent_regime = recent_df.group_by("date").agg(
            pl.col(self.regime_col).mode().first().alias("regime")
        ).sort("date")

        regime_sequence = recent_regime["regime"].to_list()

        transitions = 0
        for i in range(1, len(regime_sequence)):
            if regime_sequence[i] != regime_sequence[i-1]:
                transitions += 1

        current_regime = regime_sequence[-1] if regime_sequence else -1
        current_regime_name = REGIME_NAMES.get(current_regime, "unknown")

        status = "stable"
        if transitions > len(regime_sequence) * 0.3:
            status = "volatile"
        elif transitions > 0:
            status = "transitioning"

        return {
            "status": status,
            "current_regime": current_regime_name,
            "transitions": transitions,
            "regime_days": len(regime_sequence),
        }

    def _detect_prediction_dispersion(
        self,
        df: pl.DataFrame,
        score_col: str,
    ) -> Dict:
        dates = sorted(df["date"].unique().to_list())
        if len(dates) < 10:
            return {"status": "insufficient_data"}

        recent_dates = set(dates[-20:])
        recent_df = df.filter(pl.col("date").is_in(recent_dates))

        daily_dispersion = recent_df.group_by("date").agg(
            pl.col(score_col).std().alias("std"),
            pl.col(score_col).quantile(0.75).alias("q75"),
            pl.col(score_col).quantile(0.25).alias("q25"),
        ).sort("date")

        if daily_dispersion.is_empty():
            return {"status": "unknown"}

        avg_spread = float((daily_dispersion["q75"] - daily_dispersion["q25"]).mean())
        avg_std = float(daily_dispersion["std"].mean())

        status = "normal"
        if avg_std < 0.001:
            status = "collapsed"
        elif avg_std > 0.1:
            status = "dispersed"

        return {
            "status": status,
            "avg_iqr": avg_spread,
            "avg_std": avg_std,
        }

    def _detect_alpha_decay(
        self,
        df: pl.DataFrame,
        score_col: str,
    ) -> Dict:
        dates = sorted(df["date"].unique().to_list())
        if len(dates) < 60:
            return {"status": "insufficient_data"}

        n_buckets = 4
        bucket_size = len(dates) // n_buckets
        bucket_ics = []

        for i in range(n_buckets):
            start = i * bucket_size
            end = (i + 1) * bucket_size if i < n_buckets - 1 else len(dates)
            bucket_dates = set(dates[start:end])
            bucket_df = df.filter(pl.col("date").is_in(bucket_dates))
            ic = self._compute_period_ic(bucket_df, score_col)
            bucket_ics.append(ic)

        if all(ic == 0 for ic in bucket_ics):
            return {"status": "no_signal"}

        is_decaying = False
        positive_count = sum(1 for ic in bucket_ics if ic > 0)
        if positive_count > 0:
            recent_2 = [abs(ic) for ic in bucket_ics[-2:]]
            early_2 = [abs(ic) for ic in bucket_ics[:2]]
            if np.mean(recent_2) < np.mean(early_2) * 0.5:
                is_decaying = True

        return {
            "status": "decaying" if is_decaying else "stable",
            "bucket_ics": [float(ic) for ic in bucket_ics],
            "trend": "decaying" if is_decaying else "stable",
        }

    def _compute_period_ic(
        self,
        df: pl.DataFrame,
        score_col: str,
    ) -> float:
        ic_mean, _ = ResearchCache.vectorized_score_ic(
            df, score_col, self.return_col, min_stocks=30
        )
        return ic_mean

    def _compute_feature_ic(
        self,
        df: pl.DataFrame,
        feature_col: str,
        return_col: str,
    ) -> float:
        if feature_col not in df.columns or return_col not in df.columns:
            return 0.0

        df = df.with_columns([
            pl.col(feature_col).rank(method="average").over("date").alias("_f_rank"),
            pl.col(return_col).rank(method="average").over("date").alias("_r_rank"),
        ])

        dates = sorted(df["date"].unique().to_list())
        daily_ics = []

        for d in dates:
            day_df = df.filter(pl.col("date") == d)
            x = day_df["_f_rank"].to_numpy().astype(np.float64)
            y = day_df["_r_rank"].to_numpy().astype(np.float64)
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.sum() < 30:
                continue
            x, y = x[valid], y[valid]
            x_dm = x - x.mean()
            y_dm = y - y.mean()
            denom = np.sqrt(np.dot(x_dm, x_dm) * np.dot(y_dm, y_dm))
            if denom < 1e-10:
                continue
            corr = np.dot(x_dm, y_dm) / denom
            if np.isfinite(corr):
                daily_ics.append(corr)

        if not daily_ics:
            return 0.0

        return float(np.mean(daily_ics))

    def _compute_overall_health(self, report: Dict) -> Dict:
        issues = []

        ic_drift = report.get("ic_drift", {})
        if ic_drift.get("status") == "reversed":
            issues.append("IC_REVERSED")
        elif ic_drift.get("status") == "drifting":
            issues.append("IC_DRIFTING")

        feature_drift = report.get("feature_drift", {})
        if feature_drift.get("drift_ratio", 0) > 0.3:
            issues.append("FEATURE_DRIFT")

        regime = report.get("regime_transition", {})
        if regime.get("status") == "volatile":
            issues.append("REGIME_VOLATILE")
        elif regime.get("status") == "transitioning":
            issues.append("REGIME_TRANSITION")

        dispersion = report.get("prediction_dispersion", {})
        if dispersion.get("status") == "collapsed":
            issues.append("PREDICTION_COLLAPSED")

        decay = report.get("alpha_decay", {})
        if decay.get("status") == "decaying":
            issues.append("ALPHA_DECAY")

        health = "HEALTHY"
        if len(issues) >= 3:
            health = "CRITICAL"
        elif len(issues) >= 1:
            health = "WARNING"

        return {
            "health": health,
            "issues": issues,
            "issue_count": len(issues),
        }

    def _print_report(self, report: Dict):
        print("\n" + "=" * 70)
        print("Alpha Drift Engine Report")
        print("=" * 70)

        ic_drift = report.get("ic_drift", {})
        print(f"\n  IC Drift:")
        print(f"    Status:        {ic_drift.get('status', 'unknown')}")
        print(f"    Drift score:   {ic_drift.get('drift_score', 0):.3f}")
        print(f"    IC 1st half:   {ic_drift.get('ic_first_half', 0):.4f}")
        print(f"    IC 2nd half:   {ic_drift.get('ic_second_half', 0):.4f}")
        print(f"    IC recent:     {ic_drift.get('ic_recent', 0):.4f}")
        print(f"    Direction:     {ic_drift.get('direction', 'unknown')}")

        feature_drift = report.get("feature_drift", {})
        print(f"\n  Feature Drift:")
        print(f"    Status:          {feature_drift.get('status', 'unknown')}")
        print(f"    Drifting:        {feature_drift.get('drifting_count', 0)}")
        print(f"    Stable:          {feature_drift.get('stable_count', 0)}")
        print(f"    Drift ratio:     {feature_drift.get('drift_ratio', 0):.1%}")
        top_drifting = feature_drift.get("top_drifting", [])
        if top_drifting:
            print(f"    Top drifting features:")
            for item in top_drifting[:5]:
                print(f"      {item['feature']:<35} IC: {item['ic_first']:.4f} → {item['ic_second']:.4f} ({item['direction']})")

        regime = report.get("regime_transition", {})
        print(f"\n  Regime Transition:")
        print(f"    Status:          {regime.get('status', 'unknown')}")
        print(f"    Current regime:  {regime.get('current_regime', 'unknown')}")
        print(f"    Transitions:     {regime.get('transitions', 0)}/{regime.get('regime_days', 0)} days")

        dispersion = report.get("prediction_dispersion", {})
        print(f"\n  Prediction Dispersion:")
        print(f"    Status:          {dispersion.get('status', 'unknown')}")
        print(f"    Avg IQR:         {dispersion.get('avg_iqr', 0):.4f}")
        print(f"    Avg Std:         {dispersion.get('avg_std', 0):.4f}")

        decay = report.get("alpha_decay", {})
        print(f"\n  Alpha Decay:")
        print(f"    Status:          {decay.get('status', 'unknown')}")
        bucket_ics = decay.get("bucket_ics", [])
        if bucket_ics:
            labels = ["1st", "2nd", "3rd", "4th"]
            for i, ic in enumerate(bucket_ics):
                label = labels[i] if i < len(labels) else f"#{i+1}"
                print(f"    {label} quarter:  IC={ic:.4f}")

        health = report.get("overall_health", {})
        print(f"\n  Overall Health: {health.get('health', 'UNKNOWN')}")
        issues = health.get("issues", [])
        if issues:
            print(f"    Issues: {', '.join(issues)}")
        else:
            print(f"    No issues detected")

        print("=" * 70)
