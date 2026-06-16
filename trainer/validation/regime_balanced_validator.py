import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from scipy.stats import spearmanr
from core.logger import Logger

logger = Logger.get_logger("regime_balanced_validator", "trainhub")

from trainer.regime.regime_features import REGIME_NAMES

MIN_REGIME_RATIO = {name: 0.05 for name in REGIME_NAMES.values()}


class RegimeBalancedValidator:

    def __init__(
        self,
        regime_col: str = "regime_trend",
        return_col: str = "excess_return_5d",
        min_regime_days: int = 20,
    ):
        self.regime_col = regime_col
        self.return_col = return_col
        self.min_regime_days = min_regime_days

    def validate(
        self,
        df: pl.DataFrame,
        predictions: np.ndarray,
    ) -> Dict:
        if "score" in df.columns:
            df = df.drop("score")
        df = df.with_columns(pl.Series("score", predictions))

        actual_return_col = self.return_col
        if actual_return_col not in df.columns:
            actual_return_col = "future_return"
        if actual_return_col not in df.columns:
            logger.error("No return column found for validation")
            return {}

        overall_ic, overall_ir = self._compute_ic(df, actual_return_col)

        regime_results = {}
        if self.regime_col in df.columns:
            regime_results = self._compute_regime_ic(df, actual_return_col)

        coverage = self._compute_regime_coverage(df)

        stability = self._compute_stability(df, actual_return_col)

        report = {
            "overall_ic": overall_ic,
            "overall_ir": overall_ir,
            "regime_ic": regime_results,
            "regime_coverage": coverage,
            "stability": stability,
            "is_reliable": self._check_reliability(overall_ic, overall_ir, regime_results, coverage),
        }

        self._print_report(report)
        return report

    def _compute_ic(
        self,
        df: pl.DataFrame,
        return_col: str,
    ) -> Tuple[float, float]:
        dates = sorted(df["date"].unique().to_list())
        daily_ics = []

        for d in dates:
            day_df = df.filter(pl.col("date") == d)
            scores = day_df["score"].to_numpy()
            returns = day_df[return_col].to_numpy()
            valid = np.isfinite(scores) & np.isfinite(returns)
            if valid.sum() < 30:
                continue
            ic, _ = spearmanr(scores[valid], returns[valid])
            if np.isfinite(ic):
                daily_ics.append(ic)

        if not daily_ics:
            return 0.0, 0.0

        ic_arr = np.array(daily_ics)
        return float(np.mean(ic_arr)), float(np.mean(ic_arr)) / (float(np.std(ic_arr)) + 1e-10)

    def _compute_regime_ic(
        self,
        df: pl.DataFrame,
        return_col: str,
    ) -> Dict[str, Dict]:
        results = {}
        regime_values = sorted(df[self.regime_col].unique().to_list())
        for rv in regime_values:
            name = REGIME_NAMES.get(rv, f"regime_{rv}")
            regime_df = df.filter(pl.col(self.regime_col) == rv)
            if len(regime_df) < 100:
                results[name] = {"ic_mean": 0, "ic_ir": 0, "n_days": 0, "pos_rate": 0, "status": "insufficient"}
                continue

            dates = sorted(regime_df["date"].unique().to_list())
            regime_ics = []
            for d in dates:
                day_df = regime_df.filter(pl.col("date") == d)
                scores = day_df["score"].to_numpy()
                returns = day_df[return_col].to_numpy()
                valid = np.isfinite(scores) & np.isfinite(returns)
                if valid.sum() < 20:
                    continue
                ic, _ = spearmanr(scores[valid], returns[valid])
                if np.isfinite(ic):
                    regime_ics.append(ic)

            if not regime_ics:
                results[name] = {"ic_mean": 0, "ic_ir": 0, "n_days": 0, "pos_rate": 0, "status": "no_valid_days"}
                continue

            r_arr = np.array(regime_ics)
            ic_mean = float(np.mean(r_arr))
            ic_std = float(np.std(r_arr))
            results[name] = {
                "ic_mean": ic_mean,
                "ic_ir": ic_mean / (ic_std + 1e-10),
                "n_days": len(r_arr),
                "pos_rate": float(np.mean(r_arr > 0)),
                "status": "ok" if len(r_arr) >= self.min_regime_days else "weak",
            }

        return results

    def _compute_regime_coverage(self, df: pl.DataFrame) -> Dict[str, float]:
        if self.regime_col not in df.columns:
            return {}

        total = len(df)
        coverage = {}
        regime_values = sorted(df[self.regime_col].unique().to_list())
        for rv in regime_values:
            name = REGIME_NAMES.get(rv, f"regime_{rv}")
            n = len(df.filter(pl.col(self.regime_col) == rv))
            coverage[name] = n / total if total > 0 else 0

        return coverage

    def _compute_stability(
        self,
        df: pl.DataFrame,
        return_col: str,
    ) -> Dict:
        dates = sorted(df["date"].unique().to_list())
        if len(dates) < 10:
            return {"monthly_ic_std": 0, "ic_consistency": 0}

        monthly_ics = {}
        for d in dates:
            day_df = df.filter(pl.col("date") == d)
            scores = day_df["score"].to_numpy()
            returns = day_df[return_col].to_numpy()
            valid = np.isfinite(scores) & np.isfinite(returns)
            if valid.sum() < 30:
                continue
            ic, _ = spearmanr(scores[valid], returns[valid])
            if np.isfinite(ic):
                ym = str(d)[:7]
                monthly_ics.setdefault(ym, []).append(ic)

        if not monthly_ics:
            return {"monthly_ic_std": 0, "ic_consistency": 0}

        month_means = [np.mean(v) for v in monthly_ics.values() if len(v) >= 3]
        if not month_means:
            return {"monthly_ic_std": 0, "ic_consistency": 0}

        m_arr = np.array(month_means)
        return {
            "monthly_ic_std": float(np.std(m_arr)),
            "ic_consistency": float(np.mean(m_arr > 0)),
            "n_months": len(month_means),
        }

    def _check_reliability(
        self,
        overall_ic: float,
        overall_ir: float,
        regime_ic: Dict,
        coverage: Dict,
    ) -> bool:
        if abs(overall_ic) < 0.01:
            return False

        if abs(overall_ir) < 0.3:
            return False

        for regime_name, min_ratio in MIN_REGIME_RATIO.items():
            if regime_name in coverage and coverage[regime_name] < min_ratio:
                logger.warning(
                    f"Regime {regime_name} underrepresented: "
                    f"{coverage[regime_name]:.1%} < {min_ratio:.0%}"
                )

        failing_regimes = 0
        for name, data in regime_ic.items():
            if data.get("status") == "ok":
                if abs(data.get("ic_mean", 0)) < 0.005:
                    failing_regimes += 1

        if failing_regimes > 1:
            return False

        return True

    def _print_report(self, report: Dict):
        print("\n" + "=" * 70)
        print("Regime-Balanced Validation Report")
        print("=" * 70)

        print(f"  Overall IC:    {report['overall_ic']:>8.4f}")
        print(f"  Overall IR:    {report['overall_ir']:>8.4f}")
        print(f"  Reliable:      {'YES' if report['is_reliable'] else 'NO'}")

        coverage = report.get("regime_coverage", {})
        if coverage:
            print(f"\n  Regime Coverage:")
            for name, ratio in coverage.items():
                min_r = MIN_REGIME_RATIO.get(name, 0.10)
                status = "OK" if ratio >= min_r else "LOW"
                print(f"    {name:<12} {ratio:>7.1%}  (min {min_r:.0%}) [{status}]")

        regime_ic = report.get("regime_ic", {})
        if regime_ic:
            print(f"\n  Regime-Specific IC:")
            print(f"    {'Regime':<12} {'IC':>8} {'IR':>8} {'PosRate':>8} {'Status':<12}")
            print(f"    {'-'*50}")
            for name, data in regime_ic.items():
                ic = data.get("ic_mean", 0)
                ir = data.get("ic_ir", 0)
                pr = data.get("pos_rate", 0)
                status = data.get("status", "unknown")
                print(f"    {name:<12} {ic:>8.4f} {ir:>8.4f} {pr:>7.0%} {status:<12}")

        stability = report.get("stability", {})
        if stability:
            print(f"\n  Stability:")
            print(f"    Monthly IC std:  {stability.get('monthly_ic_std', 0):.4f}")
            print(f"    IC consistency:  {stability.get('ic_consistency', 0):.0%}")
            print(f"    N months:        {stability.get('n_months', 0)}")

        print("=" * 70)
