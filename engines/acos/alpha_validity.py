"""Alpha Validity Engine — 物种Alpha有效性验证引擎。

核心原则:
先证明每个物种本身具备稳定、正向、可重复的预测能力，再让文明去调度它们。

验证指标:
1. Mean IC: 截面IC均值（Spearman rank correlation）
2. ICIR: IC均值/IC标准差，衡量IC稳定性
3. RankIC: 秩相关系数
4. WinRate: IC>0的比例
5. Stability: 月份间IC波动

验证阈值:
- PASS: IC > 0.03 AND ICIR > 0.3 AND WinRate > 55%
- MARGINAL: IC > 0.01 AND WinRate > 50%
- FAIL: 其他

FAIL的物种禁止进入文明。
"""
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("alpha_validity", "trainhub")


@dataclass
class ValidationResult:
    species_id: str
    mean_ic: float = 0.0
    ic_std: float = 0.0
    icir: float = 0.0
    win_rate: float = 0.0
    n_days: int = 0
    monthly_stability: float = 0.0
    status: str = "FAIL"
    details: Dict = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return self.status in ("PASS", "MARGINAL")


PASS_IC_THRESHOLD = 0.03
PASS_ICIR_THRESHOLD = 0.3
PASS_WIN_RATE_THRESHOLD = 0.55
MARGINAL_IC_THRESHOLD = 0.01
MARGINAL_WIN_RATE_THRESHOLD = 0.50
STABILITY_THRESHOLD = 0.5


class AlphaValidityEngine:
    """物种Alpha有效性验证引擎。

    对每个物种的champion计算alpha_score，验证其与excess_return_1d的
    截面相关性是否稳定、正向、可重复。

    使用方式:
        results = AlphaValidityEngine.validate_all()
        for species_id, result in results.items():
            if not result.is_valid:
                print(f"{species_id} FAIL: IC={result.mean_ic:.4f}")
    """

    @classmethod
    def validate_all(cls, cs_df: pl.DataFrame = None,
                     label_df: pl.DataFrame = None) -> Dict[str, ValidationResult]:
        """验证所有物种的Alpha有效性。"""
        from trainer.ecology.species.species_archive import SpeciesArchive
        from trainer.ecology.species.species_config import SPECIES_REGISTRY

        if cs_df is None:
            cs_df = cls._load_cs_data()
        if cs_df is None:
            return {}

        if label_df is None:
            label_df = cls._load_label_data(cs_df)
        if label_df is None:
            return {}

        champions = SpeciesArchive.load_all_champions()
        if not champions:
            return {}

        results = {}
        for species_id, genome in champions.items():
            species_cfg = SPECIES_REGISTRY.get(species_id)
            result = cls.validate_species(
                species_id, genome, cs_df, label_df,
                allowed_groups=species_cfg.allowed_factor_groups if species_cfg else None
            )
            results[species_id] = result
            status_icon = {"PASS": "✓", "MARGINAL": "△", "FAIL": "✗"}[result.status]
            logger.info(
                f"  {status_icon} {species_id}: IC={result.mean_ic:+.4f} "
                f"ICIR={result.icir:.2f} WinRate={result.win_rate:.1%} "
                f"Stability={result.monthly_stability:.2f} → {result.status}"
            )

        return results

    @classmethod
    def validate_species(cls, species_id: str, genome, cs_df: pl.DataFrame,
                         label_df: pl.DataFrame,
                         allowed_groups: List[str] = None) -> ValidationResult:
        """验证单个物种的Alpha有效性。"""
        from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay

        result = ValidationResult(species_id=species_id)

        factor_weights = PortfolioReplay._build_factor_weights(
            genome, cs_df.columns, allowed_groups=allowed_groups
        )
        if not factor_weights:
            result.status = "FAIL"
            result.details["reason"] = "no_valid_factor_weights"
            return result

        alpha_df = PortfolioReplay._apply_alpha_score_vectorized(
            cs_df, factor_weights, genome.cs_genome.rank_method
        )

        if "alpha_score" not in alpha_df.columns:
            result.status = "FAIL"
            result.details["reason"] = "alpha_score_not_computed"
            return result

        ic_metrics = cls._compute_ic_metrics(alpha_df, label_df)
        if ic_metrics is None:
            result.status = "FAIL"
            result.details["reason"] = "ic_computation_failed"
            return result

        result.mean_ic = ic_metrics["mean_ic"]
        result.ic_std = ic_metrics["ic_std"]
        result.icir = ic_metrics["icir"]
        result.win_rate = ic_metrics["win_rate"]
        result.n_days = ic_metrics["n_days"]
        result.monthly_stability = ic_metrics["monthly_stability"]
        result.details = ic_metrics

        result.status = cls._determine_status(result)

        return result

    @classmethod
    def _compute_ic_metrics(cls, alpha_df: pl.DataFrame,
                            label_df: pl.DataFrame) -> Optional[Dict]:
        """计算IC相关指标。"""
        if "excess_return_1d" not in label_df.columns:
            return None
        if "alpha_score" not in alpha_df.columns:
            return None

        merged = alpha_df.select(["date", "symbol", "alpha_score"]).join(
            label_df.select(["date", "symbol", "excess_return_1d"]),
            on=["date", "symbol"], how="inner"
        ).drop_nulls(subset=["alpha_score", "excess_return_1d"])

        if merged.is_empty():
            return None

        ic_df = merged.group_by("date").agg(
            pl.corr("alpha_score", "excess_return_1d", method="spearman").alias("ic"),
            pl.len().alias("n")
        ).filter(
            (pl.col("n") > 10) & (pl.col("ic").is_not_null())
        )

        ic_vals = ic_df["ic"].to_numpy()
        if len(ic_vals) == 0:
            return None

        mean_ic = float(np.mean(ic_vals))
        ic_std = float(np.std(ic_vals))
        icir = mean_ic / (ic_std + 1e-8)
        win_rate = float(np.mean(ic_vals > 0))

        monthly_stability = cls._compute_monthly_stability(ic_df)

        return {
            "mean_ic": mean_ic,
            "ic_std": ic_std,
            "icir": icir,
            "win_rate": win_rate,
            "n_days": len(ic_vals),
            "monthly_stability": monthly_stability,
        }

    @classmethod
    def _compute_monthly_stability(cls, ic_df: pl.DataFrame) -> float:
        """计算月份间IC稳定性。"""
        try:
            if "date" not in ic_df.columns:
                return 0.0
            monthly = ic_df.with_columns(
                pl.col("date").dt.month().alias("month")
            ).group_by("month").agg(
                pl.col("ic").mean().alias("monthly_ic")
            ).filter(pl.col("monthly_ic").is_not_null())

            monthly_ics = monthly["monthly_ic"].to_numpy()
            if len(monthly_ics) < 2:
                return 0.0

            positive_months = float(np.mean(monthly_ics > 0))
            return positive_months
        except Exception:
            return 0.0

    @classmethod
    def _determine_status(cls, result: ValidationResult) -> str:
        """根据验证指标确定物种状态。"""
        if (result.mean_ic >= PASS_IC_THRESHOLD
                and result.icir >= PASS_ICIR_THRESHOLD
                and result.win_rate >= PASS_WIN_RATE_THRESHOLD):
            return "PASS"

        if (result.mean_ic >= MARGINAL_IC_THRESHOLD
                and result.win_rate >= MARGINAL_WIN_RATE_THRESHOLD):
            return "MARGINAL"

        return "FAIL"

    @classmethod
    def _load_cs_data(cls) -> Optional[pl.DataFrame]:
        """加载最近3个月CS数据用于验证。"""
        from datetime import date, timedelta

        today = date.today()
        all_parts = []
        for delta in range(3):
            d = today - timedelta(days=30 * (delta + 1))
            y, m = d.year, d.month
            cs_path = PathGuard.get_cs_path("daily", year=y, month=m)
            parquet_file = cs_path / "data.parquet"
            if parquet_file.exists():
                df = PathGuard.read_parquet(str(parquet_file))
                drop_cols = [c for c in ["year", "month"] if c in df.columns]
                if drop_cols:
                    df = df.drop(drop_cols)
                all_parts.append(df)

        if not all_parts:
            return None
        return pl.concat(all_parts, how="diagonal_relaxed")

    @classmethod
    def _load_label_data(cls, cs_df: pl.DataFrame) -> Optional[pl.DataFrame]:
        """加载Label数据。"""
        try:
            cs_dates = set(cs_df["date"].unique().to_list())
            label_dir = PathGuard.get_project_root() / "storage" / "labels" / "daily"
            if not label_dir.exists():
                return None
            label_df = pl.scan_parquet(str(label_dir) + "/**/*.parquet").filter(
                pl.col("date").is_in(cs_dates)
            ).select(["date", "symbol", "excess_return_1d"]).collect()
            return label_df if not label_df.is_empty() else None
        except Exception:
            return None

    @classmethod
    def get_valid_species(cls) -> List[str]:
        """获取通过验证的物种列表。"""
        results = cls.validate_all()
        return [sid for sid, r in results.items() if r.is_valid]

    @classmethod
    def get_invalid_species(cls) -> List[str]:
        """获取未通过验证的物种列表。"""
        results = cls.validate_all()
        return [sid for sid, r in results.items() if not r.is_valid]

    @classmethod
    def save_validation_results(cls, results: Dict[str, ValidationResult]):
        """保存验证结果到缓存。"""
        import json
        cache_dir = PathGuard.get_project_root() / "storage" / "web_cache"
        PathGuard.ensure_dir(cache_dir)
        cache_path = cache_dir / "alpha_validation.json"

        data = {}
        for sid, r in results.items():
            data[sid] = {
                "species_id": r.species_id,
                "mean_ic": r.mean_ic,
                "ic_std": r.ic_std,
                "icir": r.icir,
                "win_rate": r.win_rate,
                "n_days": r.n_days,
                "monthly_stability": r.monthly_stability,
                "status": r.status,
                "is_valid": r.is_valid,
            }

        PathGuard.write_bytes(
            str(cache_path),
            json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        )
        logger.info(f"验证结果已保存: {cache_path}")
