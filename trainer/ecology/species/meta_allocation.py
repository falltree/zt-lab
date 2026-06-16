"""Meta Allocation Engine - 物种间权重分配+多物种组合回测。

核心功能:
1. 根据Civilization Router的权重分配，组合多个物种的选股结果
2. 反共识去重: Core+Hunter选股重叠时，Hunter贡献降权
3. 多物种组合回测: 每日由不同物种选股，按权重分配资金
4. 输出组合级别的Sharpe/IC/MDD等指标

Anti-Consensus机制:
- Core+Hunter选同一只股票时 → "共识叠加"
- 解法: Hunter选股与Core重叠的部分，Hunter贡献减半
- 效果: 只有Hunter独有选股才能获得全额Hunter权重
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Set
from core.logger import Logger
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.replay.portfolio_replay import PortfolioReplay
from trainer.ecology.species.species_archive import SpeciesArchive
from trainer.ecology.species.regime_router import RegimeRouter, CivilizationRouter
from trainer.ecology.species.species_config import SPECIES_REGISTRY, get_core_species, get_hunter_species
from trainer.ecology.species.risk_appetite import RiskAppetiteEngine
from trainer.ecology.stress.regime_map import RegimeMap

logger = Logger.get_logger("meta_allocation", "trainhub")

CONSENSUS_OVERLAP_PENALTY = 0.5


class MetaAllocation:
    """Meta分配引擎 - 多物种组合管理 + 反共识去重"""

    @classmethod
    def multi_species_replay(cls, cs_df: pl.DataFrame,
                             label_df: pl.DataFrame,
                             regime_map: Dict[str, str] = None,
                             enable_civilization_router: bool = True) -> Dict:
        """多物种组合回测。

        每日:
        1. 根据regime+risk_appetite确定物种权重
        2. 每个物种独立选股
        3. 反共识去重: Hunter与Core重叠部分降权
        4. 按权重合并选股结果
        5. 计算组合收益

        Returns:
            组合回测结果
        """
        champions = SpeciesArchive.load_all_champions()
        if not champions:
            logger.warning("No species champions available for meta replay")
            return {"sharpe": 0.0, "mean_ic": 0.0, "annual_return": 0.0,
                    "max_drawdown": 0.0, "n_days": 0}

        if regime_map is None:
            regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)

        if enable_civilization_router:
            species_weights_history = CivilizationRouter.route_history(
                regime_map, cs_df=cs_df
            )
        else:
            species_weights_history = RegimeRouter.route_history(
                regime_map, enable_civilization_router=False
            )

        dates = sorted(cs_df["date"].unique().to_list())
        vol_col = "vol" if "vol" in cs_df.columns else None

        portfolio_history = []
        prev_holdings = {}
        cum_pnl = 0.0

        for i, date in enumerate(dates):
            date_str = str(date)
            day_cs = cs_df.filter(pl.col("date") == date)
            if day_cs.is_empty():
                continue

            day_weights = species_weights_history.get(date_str, {})
            if not day_weights:
                day_weights = {sid: 1.0 / len(champions) for sid in champions}

            current_regime = regime_map.get(date_str, "sideways")

            core_stocks = {}
            hunter_stocks = {}

            for species_id, alloc_weight in day_weights.items():
                if species_id not in champions:
                    continue
                genome = champions[species_id]
                factor_weights = PortfolioReplay._build_factor_weights(genome, cs_df.columns)
                if not factor_weights:
                    continue

                scored_cs = PortfolioReplay._apply_alpha_score(
                    day_cs, factor_weights, genome.cs_genome.rank_method
                )
                if vol_col:
                    scored_cs = PortfolioReplay._filter_liquidity(scored_cs, vol_col)

                score_min = scored_cs["alpha_score"].min()
                score_max = scored_cs["alpha_score"].max()
                score_range = score_max - score_min
                if score_range > 1e-8:
                    scored_cs = scored_cs.with_columns(
                        ((pl.col("alpha_score") - score_min) / score_range).alias("norm_score")
                    )
                else:
                    scored_cs = scored_cs.with_columns(
                        pl.lit(0.5).alias("norm_score")
                    )

                topk = genome.portfolio_genome.topk
                scored_cs = scored_cs.with_columns(
                    pl.col("alpha_score").rank(method="ordinal", descending=True).alias("rank")
                )
                top_stocks = scored_cs.filter(pl.col("rank") <= topk)

                species_layer = SPECIES_REGISTRY[species_id].layer if species_id in SPECIES_REGISTRY else "core"

                for row in top_stocks.iter_rows(named=True):
                    sym = row["symbol"]
                    norm_score = float(row.get("norm_score", 0.5) or 0.5)
                    if species_layer == "hunter":
                        if sym not in hunter_stocks:
                            hunter_stocks[sym] = 0.0
                        hunter_stocks[sym] += norm_score * alloc_weight
                    else:
                        if sym not in core_stocks:
                            core_stocks[sym] = 0.0
                        core_stocks[sym] += norm_score * alloc_weight

            all_stocks = cls._anti_consensus_merge(core_stocks, hunter_stocks)

            if not all_stocks:
                portfolio_history.append({
                    "date": date,
                    "n_stocks": 0,
                    "portfolio_return": 0.0,
                    "portfolio_return_net": 0.0,
                    "ic": 0.0,
                    "cum_pnl": cum_pnl,
                    "regime": current_regime,
                    "n_species": len(day_weights),
                })
                continue

            sorted_stocks = sorted(all_stocks.items(), key=lambda x: -x[1])
            top_n = min(20, len(sorted_stocks))
            selected = dict(sorted_stocks[:top_n])

            day_return = 0.0
            ic_val = 0.0
            if label_df is not None and not label_df.is_empty():
                next_dates = [d for d in dates if d > date]
                next_date = next_dates[0] if next_dates else None
                if next_date is not None:
                    next_label = label_df.filter(pl.col("date") == next_date)
                    if not next_label.is_empty():
                        label_col = "excess_return_1d" if "excess_return_1d" in next_label.columns else "future_return_1d"
                        selected_syms = list(selected.keys())
                        selected_scores = list(selected.values())

                        day_label = next_label.filter(pl.col("symbol").is_in(selected_syms))
                        if not day_label.is_empty():
                            score_sum = sum(abs(s) for s in selected_scores) + 1e-8
                            merged = {}
                            for row in day_label.iter_rows(named=True):
                                merged[row["symbol"]] = float(row.get(label_col, 0.0) or 0.0)

                            weighted_return = 0.0
                            for sym, score in zip(selected_syms, selected_scores):
                                ret = merged.get(sym, 0.0)
                                weighted_return += ret * abs(score) / score_sum

                            day_return = weighted_return

                            from scipy import stats as sp_stats
                            all_scores = []
                            all_rets = []
                            score_dict = {}
                            for sym, sc in all_stocks.items():
                                score_dict[sym] = sc
                            day_all = day_cs.select(["symbol"]).join(
                                next_label.select(["symbol", label_col]),
                                on="symbol", how="inner"
                            )
                            for row in day_all.iter_rows(named=True):
                                sym = row["symbol"]
                                r = row.get(label_col)
                                s = score_dict.get(sym)
                                if s is not None and r is not None and not (isinstance(r, float) and np.isnan(r)):
                                    all_scores.append(float(s))
                                    all_rets.append(float(r))
                            if len(all_scores) > 20:
                                ic_val = float(sp_stats.spearmanr(all_scores, all_rets)[0])
                                if np.isnan(ic_val):
                                    ic_val = 0.0

            turnover = 0.0
            current_holdings = set(selected.keys())
            if prev_holdings:
                turnover = len(current_holdings.symmetric_difference(prev_holdings)) / max(len(prev_holdings), 1)
            prev_holdings = current_holdings

            tc = 0.001
            net_return = day_return - turnover * tc
            cum_pnl += net_return

            portfolio_history.append({
                "date": date,
                "n_stocks": len(selected),
                "portfolio_return": day_return,
                "portfolio_return_net": net_return,
                "ic": ic_val,
                "cum_pnl": cum_pnl,
                "regime": current_regime,
                "n_species": len(day_weights),
            })

        if not portfolio_history:
            return {"sharpe": 0.0, "mean_ic": 0.0, "annual_return": 0.0,
                    "max_drawdown": 0.0, "n_days": 0}

        returns = np.array([h["portfolio_return_net"] for h in portfolio_history])
        ics = np.array([h["ic"] for h in portfolio_history])
        ics = ics[ics != 0.0]

        mean_ret = float(np.mean(returns))
        std_ret = float(np.std(returns))
        sharpe = mean_ret / (std_ret + 1e-8) * np.sqrt(252) if std_ret > 0 else 0.0
        ann_ret = mean_ret * 252
        cum = np.cumsum(returns)
        mdd = float(np.max(np.maximum.accumulate(cum) - cum)) if len(cum) > 0 else 0.0
        mean_ic = float(np.mean(ics)) if len(ics) > 0 else 0.0

        result = {
            "portfolio_history": portfolio_history,
            "n_days": len(portfolio_history),
            "sharpe": round(sharpe, 2),
            "mean_ic": round(mean_ic, 4),
            "annual_return": round(ann_ret, 4),
            "max_drawdown": round(mdd, 4),
            "avg_turnover": round(float(np.mean([h.get("turnover", 0) for h in portfolio_history])), 4) if portfolio_history else 0.0,
            "n_species_active": len(champions),
        }

        logger.info(f"Meta Allocation replay: sharpe={result['sharpe']:.2f} "
                     f"ic={result['mean_ic']:.4f} ann_ret={result['annual_return']:.4f} "
                     f"mdd={result['max_drawdown']:.4f} n_days={result['n_days']}")

        return result

    @classmethod
    def _anti_consensus_merge(cls, core_stocks: Dict[str, float],
                               hunter_stocks: Dict[str, float]) -> Dict[str, float]:
        """反共识合并: Core+Hunter选股结果合并时，重叠部分Hunter降权。

        规则:
        1. Core选股 → 全额计入
        2. Hunter独有选股 → 全额计入（这是Hunter的价值所在）
        3. Hunter与Core重叠 → Hunter贡献减半（防止共识叠加）

        效果:
        - 大盘股如果Core和Hunter都选，不会因为"共识叠加"而score畸高
        - Hunter独有的中小盘股获得相对提升
        """
        result = dict(core_stocks)

        core_set = set(core_stocks.keys())

        for sym, hunter_score in hunter_stocks.items():
            if sym in core_set:
                result[sym] = result.get(sym, 0.0) + hunter_score * CONSENSUS_OVERLAP_PENALTY
            else:
                result[sym] = result.get(sym, 0.0) + hunter_score

        return result

    @classmethod
    def get_allocation_table(cls, regime_map: Dict[str, str] = None) -> pl.DataFrame:
        """生成regime→物种分配表。"""
        if regime_map is None:
            regime_map = RegimeMap.load()

        rows = []
        for regime in RegimeMap.REGIME_TYPES:
            allocations = RegimeRouter._compute_allocations(regime)
            n_dates = sum(1 for v in regime_map.values() if v == regime) if regime_map else 0
            row = {"regime": regime, "n_days": n_dates}
            for sid, weight in allocations.items():
                row[sid] = round(weight, 3)
            rows.append(row)

        return pl.DataFrame(rows)
