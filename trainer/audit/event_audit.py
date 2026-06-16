import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from core.logger import Logger

logger = Logger.get_logger("event_audit", "trainhub")


class EventAudit:

    def __init__(
        self,
        min_trigger_rate: float = 0.005,
        max_trigger_rate: float = 0.40,
        min_regime_diversity: float = 0.3,
        max_event_overlap: float = 0.70,
        min_post_event_ic: float = 0.005,
    ):
        self.min_trigger_rate = min_trigger_rate
        self.max_trigger_rate = max_trigger_rate
        self.min_regime_diversity = min_regime_diversity
        self.max_event_overlap = max_event_overlap
        self.min_post_event_ic = min_post_event_ic

    def audit(
        self,
        df: pl.DataFrame,
        event_cols: Optional[List[str]] = None,
        return_col: str = "excess_return_5d",
        regime_col: str = "regime_trend",
    ) -> pl.DataFrame:
        if event_cols is None:
            event_cols = [c for c in df.columns if c.startswith("ev_")]

        if not event_cols:
            logger.warning("No event columns found")
            return pl.DataFrame()

        logger.info(f"Event Audit: {len(event_cols)} events")

        results = []
        for ev in event_cols:
            if ev not in df.columns:
                continue
            audit_result = self._audit_single_event(df, ev, return_col, regime_col)
            audit_result["event"] = ev
            results.append(audit_result)

        if not results:
            return pl.DataFrame()

        result_df = pl.DataFrame(results)
        result_df = self._classify_events(result_df)

        overlap_matrix = self._compute_overlap_matrix(df, event_cols)
        result_df = self._flag_redundant(result_df, overlap_matrix)

        self._log_summary(result_df, overlap_matrix)
        return result_df

    def select_quality_events(
        self,
        audit_df: pl.DataFrame,
        max_events: int = 30,
    ) -> List[str]:
        if audit_df.is_empty():
            return []

        quality = audit_df.filter(
            (pl.col("trigger_rate") >= self.min_trigger_rate) &
            (pl.col("trigger_rate") <= self.max_trigger_rate) &
            (pl.col("regime_diversity") >= self.min_regime_diversity) &
            (pl.col("is_redundant") == False) &
            (pl.col("quality_class") != "dead")
        ).sort("quality_score", descending=True)

        selected = quality["event"].to_list()[:max_events]
        logger.info(f"Quality events selected: {len(selected)}/{len(audit_df)}")
        return selected

    # ================================================================
    # Internal
    # ================================================================

    def _audit_single_event(
        self,
        df: pl.DataFrame,
        ev: str,
        return_col: str,
        regime_col: str,
    ) -> Dict:
        result = {}

        ev_vals = df[ev].cast(pl.Float64).fill_null(0).to_numpy()
        n_total = len(ev_vals)
        n_triggered = int(np.sum(ev_vals > 0))
        trigger_rate = n_triggered / max(n_total, 1)
        result["trigger_count"] = n_triggered
        result["trigger_rate"] = trigger_rate

        if return_col in df.columns and n_triggered > 20:
            ret_vals = df[return_col].fill_null(0).to_numpy()
            mask = ev_vals > 0
            post_event_return = np.mean(ret_vals[mask])
            post_event_std = np.std(ret_vals[mask])
            result["post_event_mean_return"] = float(post_event_return)
            result["post_event_return_std"] = float(post_event_std)

            non_mask = ev_vals == 0
            if non_mask.sum() > 20:
                baseline_return = np.mean(ret_vals[non_mask])
                result["return_lift"] = float(post_event_return - baseline_return)
            else:
                result["return_lift"] = 0.0
        else:
            result["post_event_mean_return"] = 0.0
            result["post_event_return_std"] = 0.0
            result["return_lift"] = 0.0

        if regime_col in df.columns and n_triggered > 20:
            regime_vals = df[regime_col].to_numpy()
            triggered_regimes = regime_vals[ev_vals > 0]
            unique_regimes, counts = np.unique(triggered_regimes[~np.isnan(triggered_regimes)], return_counts=True)
            if len(counts) > 1:
                probs = counts / counts.sum()
                diversity = 1.0 - np.sum(probs ** 2)
            else:
                diversity = 0.0
            result["regime_diversity"] = float(diversity)
            result["dominant_regime_pct"] = float(counts.max() / counts.sum()) if len(counts) > 0 else 1.0
        else:
            result["regime_diversity"] = 0.0
            result["dominant_regime_pct"] = 1.0

        if "date" in df.columns and n_triggered > 20:
            dates = df["date"].to_numpy()
            triggered_dates = set(dates[ev_vals > 0])
            n_unique_dates = len(triggered_dates)
            total_dates = len(set(dates))
            result["date_coverage"] = n_unique_dates / max(total_dates, 1)

            sorted_dates = sorted(triggered_dates)
            if len(sorted_dates) >= 2:
                gaps = np.diff(sorted_dates.astype("datetime64[D]").astype(int))
                result["avg_gap_days"] = float(np.mean(gaps))
                result["max_gap_days"] = float(np.max(gaps))
            else:
                result["avg_gap_days"] = 999.0
                result["max_gap_days"] = 999.0
        else:
            result["date_coverage"] = 0.0
            result["avg_gap_days"] = 999.0
            result["max_gap_days"] = 999.0

        result["quality_score"] = self._compute_quality_score(result)
        return result

    def _compute_quality_score(self, metrics: Dict) -> float:
        score = 0.0

        tr = metrics.get("trigger_rate", 0)
        if self.min_trigger_rate <= tr <= self.max_trigger_rate:
            tr_score = 1.0
        elif tr < self.min_trigger_rate:
            tr_score = tr / self.min_trigger_rate * 0.5
        else:
            tr_score = max(0, 1.0 - (tr - self.max_trigger_rate) / self.max_trigger_rate) * 0.5
        score += tr_score * 0.20

        lift = abs(metrics.get("return_lift", 0))
        score += min(lift / 0.01, 1.0) * 0.25

        diversity = metrics.get("regime_diversity", 0)
        score += diversity * 0.25

        coverage = metrics.get("date_coverage", 0)
        score += min(coverage / 0.5, 1.0) * 0.15

        avg_gap = metrics.get("avg_gap_days", 999)
        if avg_gap < 5:
            gap_score = 1.0
        elif avg_gap < 15:
            gap_score = 0.7
        elif avg_gap < 30:
            gap_score = 0.4
        else:
            gap_score = 0.1
        score += gap_score * 0.15

        return round(score, 4)

    def _classify_events(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.with_columns(
            pl.when(pl.col("quality_score") >= 0.65)
            .then(pl.lit("high_quality"))
            .when(pl.col("quality_score") >= 0.45)
            .then(pl.lit("acceptable"))
            .when(pl.col("quality_score") >= 0.30)
            .then(pl.lit("marginal"))
            .otherwise(pl.lit("dead"))
            .alias("quality_class")
        )
        return df

    def _compute_overlap_matrix(
        self,
        df: pl.DataFrame,
        event_cols: List[str],
    ) -> Dict[str, Dict[str, float]]:
        ev_data = {}
        for ev in event_cols:
            if ev in df.columns:
                ev_data[ev] = df[ev].cast(pl.Float64).fill_null(0).to_numpy()

        overlap = {}
        for ev1 in event_cols:
            if ev1 not in ev_data:
                continue
            overlap[ev1] = {}
            v1 = ev_data[ev1]
            n1 = np.sum(v1 > 0)
            if n1 == 0:
                continue

            for ev2 in event_cols:
                if ev2 not in ev_data or ev1 >= ev2:
                    continue
                v2 = ev_data[ev2]
                n2 = np.sum(v2 > 0)
                if n2 == 0:
                    continue

                co_occur = np.sum((v1 > 0) & (v2 > 0))
                jaccard = co_occur / (n1 + n2 - co_occur) if (n1 + n2 - co_occur) > 0 else 0

                overlap[ev1][ev2] = jaccard
                if ev2 not in overlap:
                    overlap[ev2] = {}
                overlap[ev2][ev1] = jaccard

        return overlap

    def _flag_redundant(
        self,
        audit_df: pl.DataFrame,
        overlap_matrix: Dict[str, Dict[str, float]],
    ) -> pl.DataFrame:
        redundant_flags = []
        for row in audit_df.iter_rows(named=True):
            ev = row["event"]
            is_redundant = False

            if ev in overlap_matrix:
                for other_ev, jaccard in overlap_matrix[ev].items():
                    if jaccard > self.max_event_overlap:
                        other_score = 0.0
                        for r2 in audit_df.iter_rows(named=True):
                            if r2["event"] == other_ev:
                                other_score = r2["quality_score"]
                                break

                        if row["quality_score"] <= other_score:
                            is_redundant = True
                            break

            redundant_flags.append(is_redundant)

        audit_df = audit_df.with_columns(pl.Series("is_redundant", redundant_flags))
        return audit_df

    def _log_summary(self, df: pl.DataFrame, overlap_matrix: Dict):
        if df.is_empty():
            return

        total = len(df)
        class_counts = df.group_by("quality_class").agg(pl.len().alias("n")).sort("n", descending=True)

        logger.info(f"\n  Event Audit Summary ({total} events):")
        for row in class_counts.iter_rows(named=True):
            pct = row["n"] / total * 100
            logger.info(f"    {row['quality_class']:>15s}: {row['n']:3d} ({pct:5.1f}%)")

        n_redundant = df.filter(pl.col("is_redundant")).height
        logger.info(f"    Redundant (overlap>{self.max_event_overlap:.0%}): {n_redundant}")

        high_overlap_pairs = []
        for ev1, overlaps in overlap_matrix.items():
            for ev2, jaccard in overlaps.items():
                if jaccard > 0.5 and ev1 < ev2:
                    high_overlap_pairs.append((ev1, ev2, jaccard))

        if high_overlap_pairs:
            high_overlap_pairs.sort(key=lambda x: -x[2])
            logger.info(f"\n  High-overlap event pairs (Jaccard > 50%):")
            for ev1, ev2, j in high_overlap_pairs[:10]:
                logger.info(f"    {ev1} ↔ {ev2}: {j:.2f}")

        logger.info(f"\n  Event Details:")
        for row in df.sort("quality_score", descending=True).iter_rows(named=True):
            logger.info(
                f"    {row['event']:<40} score={row['quality_score']:.3f}  "
                f"trigger={row['trigger_rate']:.3f}  "
                f"lift={row['return_lift']:.4f}  "
                f"regime_div={row['regime_diversity']:.2f}  "
                f"{'REDUNDANT' if row['is_redundant'] else ''}"
            )
