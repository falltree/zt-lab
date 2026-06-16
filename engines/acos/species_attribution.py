"""Species Attribution Engine — 物种贡献归因引擎。

统计过去N天每个物种对Top20组合的真实贡献:
- 哪些物种选出的股票盈利了
- 哪些物种选出的股票亏损了
- 文明自动降权负贡献物种

核心原则:
不是所有物种都有贡献。可能trend_follower贡献+80%，
mean_reverter贡献-40%，最终Top20看起来很丰富，实际被拖垮。
"""
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import date, timedelta
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("species_attribution", "trainhub")


@dataclass
class SpeciesAttribution:
    species_id: str
    n_picks: int = 0
    n_profit: int = 0
    profit_rate: float = 0.0
    avg_return: float = 0.0
    total_contribution: float = 0.0
    attribution_weight: float = 1.0

    @property
    def is_positive(self) -> bool:
        return self.total_contribution > 0


class SpeciesAttributionEngine:
    """物种贡献归因引擎。

    统计过去N天每个物种选出的股票在T+1的实际收益，
    计算每个物种对Top20组合的净贡献。

    使用方式:
        attributions = SpeciesAttributionEngine.compute(n_days=20)
        for sid, attr in sorted(attributions.items(), key=lambda x: x[1].total_contribution, reverse=True):
            print(f"{sid}: 贡献={attr.total_contribution:+.4f} 盈利率={attr.profit_rate:.0%}")
    """

    @classmethod
    def compute(cls, n_days: int = 20,
                end_date: str = None) -> Dict[str, SpeciesAttribution]:
        """计算过去N天的物种贡献归因。"""
        cs_df, label_df, dates = cls._load_data(n_days, end_date)
        if cs_df is None or label_df is None or not dates:
            return {}

        from trainer.ecology.species.species_archive import SpeciesArchive
        from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
        from trainer.ecology.species.species_config import SPECIES_REGISTRY

        champions = SpeciesArchive.load_all_champions()
        if not champions:
            return {}

        species_alpha_dfs = {}
        for species_id, genome in champions.items():
            species_cfg = SPECIES_REGISTRY.get(species_id)
            factor_weights = PortfolioReplay._build_factor_weights(
                genome, cs_df.columns,
                allowed_groups=species_cfg.allowed_factor_groups if species_cfg else None
            )
            if not factor_weights:
                continue

            alpha_df = PortfolioReplay._apply_alpha_score_vectorized(
                cs_df, factor_weights, genome.cs_genome.rank_method
            )
            if "alpha_score" not in alpha_df.columns:
                continue

            alpha_col = f"alpha_{species_id}"
            species_alpha_dfs[species_id] = alpha_df.select(
                ["date", "symbol", "alpha_score"]
            ).rename({"alpha_score": alpha_col})

        if not species_alpha_dfs:
            return {}

        merged = None
        for species_id, alpha_df in species_alpha_dfs.items():
            alpha_col = f"alpha_{species_id}"
            if merged is None:
                merged = alpha_df
            else:
                merged = merged.join(alpha_df, on=["date", "symbol"], how="full", suffix=f"_{species_id}")

        alpha_cols = [c for c in merged.columns if c.startswith("alpha_")]
        for ac in alpha_cols:
            merged = merged.with_columns(pl.col(ac).fill_null(0.0))

        merged = merged.with_columns(
            sum(pl.col(ac) for ac in alpha_cols).alias("civ_alpha")
        )

        merged = merged.join(
            label_df.select(["date", "symbol", "excess_return_1d"]),
            on=["date", "symbol"], how="left"
        )

        next_date_map = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}

        attributions = {sid: SpeciesAttribution(species_id=sid) for sid in species_alpha_dfs}

        for date_val in dates:
            if date_val not in next_date_map:
                continue

            day_merged = merged.filter(pl.col("date") == date_val)
            if day_merged.is_empty():
                continue

            top20 = day_merged.sort("civ_alpha", descending=True).head(20)
            if top20.is_empty():
                continue

            top20_syms = set(top20["symbol"].to_list())

            next_date = next_date_map[date_val]
            next_label = label_df.filter(
                (pl.col("date") == next_date) & (pl.col("symbol").is_in(top20_syms))
            )
            if next_label.is_empty():
                continue

            for species_id in species_alpha_dfs:
                alpha_col = f"alpha_{species_id}"
                if alpha_col not in top20.columns:
                    continue

                day_top = top20.select(["symbol", alpha_col]).sort(alpha_col, descending=True)
                species_top_syms = set(day_top.head(5)["symbol"].to_list())
                species_in_top20 = species_top_syms & top20_syms

                if not species_in_top20:
                    continue

                species_next = next_label.filter(
                    pl.col("symbol").is_in(species_in_top20)
                )
                if species_next.is_empty():
                    continue

                rets = species_next["excess_return_1d"].drop_nulls().to_numpy()
                if len(rets) == 0:
                    continue

                attr = attributions[species_id]
                attr.n_picks += len(rets)
                attr.n_profit += int(np.sum(rets > 0))
                attr.total_contribution += float(np.sum(rets))

        for sid, attr in attributions.items():
            if attr.n_picks > 0:
                attr.profit_rate = attr.n_profit / attr.n_picks
                attr.avg_return = attr.total_contribution / attr.n_picks

        total_contribution = sum(a.total_contribution for a in attributions.values())
        for sid, attr in attributions.items():
            if total_contribution != 0:
                attr.attribution_weight = max(0.0, attr.total_contribution / (abs(total_contribution) + 1e-8))
            else:
                attr.attribution_weight = 1.0 / max(1, len(attributions))

        return attributions

    @classmethod
    def _load_data(cls, n_days: int, end_date: str = None):
        """加载CS和Label数据。"""
        try:
            if end_date:
                end = date.fromisoformat(end_date)
            else:
                end = date.today()

            start = end - timedelta(days=n_days * 2)

            all_cs = []
            all_dates = set()
            current = start
            while current <= end:
                y, m = current.year, current.month
                cs_path = PathGuard.get_cs_path("daily", year=y, month=m)
                parquet_file = cs_path / "data.parquet"
                if parquet_file.exists():
                    df = PathGuard.read_parquet(str(parquet_file))
                    drop_cols = [c for c in ["year", "month"] if c in df.columns]
                    if drop_cols:
                        df = df.drop(drop_cols)
                    all_cs.append(df)
                    all_dates.update(df["date"].unique().to_list())
                if current.month == 12:
                    current = current.replace(year=current.year + 1, month=1)
                else:
                    current = current.replace(month=current.month + 1)

            if not all_cs:
                return None, None, []

            cs_df = pl.concat(all_cs, how="diagonal_relaxed")
            dates = sorted([d for d in all_dates if start <= d <= end])[-n_days:]

            label_dir = PathGuard.get_project_root() / "storage" / "labels" / "daily"
            if not label_dir.exists():
                return None, None, []

            label_df = pl.scan_parquet(str(label_dir) + "/**/*.parquet").filter(
                pl.col("date").is_in(set(dates))
            ).select(["date", "symbol", "excess_return_1d"]).collect()

            if label_df.is_empty():
                return None, None, []

            return cs_df, label_df, dates

        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            return None, None, []

    @classmethod
    def save_attribution(cls, attributions: Dict[str, SpeciesAttribution]):
        """保存归因结果到缓存。"""
        import json
        cache_dir = PathGuard.get_project_root() / "storage" / "web_cache"
        PathGuard.ensure_dir(cache_dir)
        cache_path = cache_dir / "species_attribution.json"

        data = {}
        for sid, attr in attributions.items():
            data[sid] = {
                "species_id": attr.species_id,
                "n_picks": attr.n_picks,
                "n_profit": attr.n_profit,
                "profit_rate": attr.profit_rate,
                "avg_return": attr.avg_return,
                "total_contribution": attr.total_contribution,
                "attribution_weight": attr.attribution_weight,
                "is_positive": attr.is_positive,
            }

        PathGuard.write_bytes(
            str(cache_path),
            json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        )
        logger.info(f"物种归因结果已保存: {cache_path}")

    @classmethod
    def get_adjusted_weights(cls, base_weights: Dict[str, float],
                             attributions: Dict[str, SpeciesAttribution]) -> Dict[str, float]:
        """根据归因结果调整物种权重。

        正贡献物种保持/增加权重，负贡献物种降权。
        """
        adjusted = {}
        for sid, base_w in base_weights.items():
            attr = attributions.get(sid)
            if attr is None:
                adjusted[sid] = base_w
                continue

            if attr.is_positive:
                boost = 1.0 + min(attr.attribution_weight, 0.5)
                adjusted[sid] = base_w * boost
            else:
                penalty = max(0.1, 1.0 - abs(attr.attribution_weight))
                adjusted[sid] = base_w * penalty

        total = sum(adjusted.values())
        if total > 0:
            adjusted = {sid: w / total for sid, w in adjusted.items()}

        return adjusted
