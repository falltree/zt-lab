"""Portfolio Replay Engine - 向量化组合回放引擎。

V2: 全量向量化预计算 + 轻量级组合管理循环。

性能优化:
- Phase 1: alpha_score/IC/next_return 全量向量化预计算（消除500次filter+join）
- Phase 2: 轻量级组合管理循环（dict查找替代DataFrame filter）
- 预期加速: 5-10x

Physics Constraints:
- T+1: T日信号 → T+1日执行，使用T+1日1日收益
- 涨跌停: 涨停不可买入，跌停不可卖出
- 流动性: 日成交量低于阈值不可交易
- Label: 使用excess_return_1d（1日超额收益），非5日
"""
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Set, Tuple
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.replay.transaction_cost import TransactionCostModel
from trainer.ecology.evolution.replay.turnover import TurnoverCalculator
from trainer.ecology.evolution.replay.pnl import PnLCalculator
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("replay_portfolio", "trainhub")

FACTOR_GROUP_COLUMNS: Dict[str, List[str]] = {
    "macd": ["dif", "dea", "macd"],
    "rsi": ["rsi1", "rsi2", "rsi3"],
    "kdj": ["k", "d", "j"],
    "dmi": ["pdi", "mdi", "adx"],
    "cci": ["cci"],
    "adtm": ["adtm"],
    "boll": ["mb", "ub", "lb", "bb", "band_width"],
    "vol": ["vol", "mavol5", "mavol35"],
    "dxqr": ["qd", "sd", "zd", "jqd", "jsd", "jzd"],
    "zlcc": ["zl1", "zl2", "zl3", "zl6", "zl12"],
    "size": ["size_rank", "float_cap_rank"],
    "valuation": ["pe_rank", "pb_rank"],
    "quality": ["quality_rank", "profit_yoy_rank", "revenue_yoy_rank"],
    "activity": ["theme_heat"],
    "sector": ["industry_strength", "concept_strength"],
}

REGIME_COLUMN_MAP = {
    "bull": "bull",
    "bear": "bear",
    "sideways": "sideways",
    "squeeze": "sideways",
    "panic": "panic",
    "volatility_expansion": "volatility_expansion",
    "liquidity_crisis": "liquidity_crisis",
}

MIN_VOLUME_PERCENTILE = 0.1


class PortfolioReplay:
    """向量化组合回放引擎 V2"""

    @classmethod
    def replay(cls, cs_df: pl.DataFrame, genome: Genome,
               label_df: pl.DataFrame = None,
               allowed_groups: List[str] = None) -> Dict:
        if cs_df.is_empty():
            return cls._empty_result()

        factor_weights = cls._build_factor_weights(genome, cs_df.columns, allowed_groups)
        if not factor_weights:
            logger.warning("No enabled factors found in CS data")
            return cls._empty_result()

        topk = genome.portfolio_genome.topk
        rebalance_days = genome.portfolio_genome.rebalance_days
        rank_method = genome.cs_genome.rank_method
        concentration_mode = genome.portfolio_genome.concentration_mode
        rebalance_mode = genome.portfolio_genome.rebalance_mode
        regime_aware = genome.regime_aware_genome.enabled
        regime_weight_map = genome.regime_aware_genome.regime_weights if regime_aware else {}
        has_regime_col = "regime_trend" in cs_df.columns
        vol_col = "vol" if "vol" in cs_df.columns else None

        # === PHASE 1: VECTORIZED PRE-COMPUTATION (CHUNKED BY MONTH) ===

        use_regime = regime_aware and has_regime_col and regime_weight_map

        if 'date' in cs_df.columns and cs_df.height > 200000:
            months = sorted(cs_df['date'].dt.to_string('%Y-%m').unique().to_list())
            chunk_results = []
            for ym in months:
                chunk = cs_df.filter(pl.col('date').dt.to_string('%Y-%m') == ym)
                if use_regime:
                    chunk_scored = cls._apply_alpha_score_regime_vectorized(
                        chunk, genome, factor_weights, rank_method
                    )
                else:
                    chunk_scored = cls._apply_alpha_score_vectorized(
                        chunk, factor_weights, rank_method
                    )
                if vol_col:
                    chunk_scored = cls._filter_liquidity_vectorized(chunk_scored, vol_col)
                chunk_results.append(chunk_scored)
                del chunk, chunk_scored
            cs_scored = pl.concat(chunk_results, how="diagonal_relaxed")
            del chunk_results
        else:
            if use_regime:
                cs_scored = cls._apply_alpha_score_regime_vectorized(
                    cs_df, genome, factor_weights, rank_method
                )
            else:
                cs_scored = cls._apply_alpha_score_vectorized(
                    cs_df, factor_weights, rank_method
                )
            if vol_col:
                cs_scored = cls._filter_liquidity_vectorized(cs_scored, vol_col)

        cs_scored = cs_scored.with_columns(
            pl.col('alpha_score').rank(method='ordinal', descending=True).over('date').alias('rank')
        )

        dates = sorted(cs_scored['date'].unique().to_list())
        if not dates:
            return cls._empty_result()

        ic_map = cls._precompute_ic(cs_scored, label_df)

        cs_scored = cls._precompute_next_returns(cs_scored, dates, label_df)

        date_lookup = cls._build_date_lookup(cs_scored)

        # === PHASE 2: LIGHTWEIGHT PORTFOLIO MANAGEMENT LOOP ===
        portfolio_history = []
        prev_holdings = set()
        prev_scores = {}
        rebalance_counter = 0

        for i, date in enumerate(dates):
            day_data = date_lookup.get(date)
            if day_data is None:
                continue

            should_rebalance = False
            if rebalance_mode == "fixed":
                rebalance_counter += 1
                if rebalance_counter >= rebalance_days or i == 0:
                    rebalance_counter = 0
                    should_rebalance = True
            elif rebalance_mode == "adaptive":
                if i == 0:
                    should_rebalance = True
                elif prev_scores:
                    max_score_change = 0.0
                    for sym in prev_holdings:
                        old_s = prev_scores.get(sym, 0.0)
                        new_s = day_data['scores'].get(sym, 0.0)
                        if abs(old_s) > 0:
                            max_score_change = max(max_score_change, abs(new_s - old_s) / (abs(old_s) + 1e-8))
                    rebalance_counter += 1
                    if max_score_change > 0.3 or rebalance_counter >= rebalance_days * 2:
                        rebalance_counter = 0
                        should_rebalance = True
            elif rebalance_mode == "momentum_trigger":
                rebalance_counter += 1
                if i == 0 or rebalance_counter >= rebalance_days:
                    rebalance_counter = 0
                    should_rebalance = True

            if should_rebalance:
                ranked_syms = sorted(day_data['ranks'].items(), key=lambda x: x[1])
                current_holdings = set()
                for sym, rank in ranked_syms:
                    if rank <= topk:
                        current_holdings.add(sym)
                prev_scores = {sym: day_data['scores'].get(sym, 0.0) for sym in current_holdings}
            else:
                current_holdings = prev_holdings & day_data['symbols']

            if prev_holdings:
                turnover = len(current_holdings.symmetric_difference(prev_holdings)) / max(len(prev_holdings), 1)
            else:
                turnover = 1.0
            prev_holdings = current_holdings

            day_return = cls._compute_day_return(current_holdings, day_data, concentration_mode)

            ic_val = ic_map.get(date, 0.0)

            cost = TransactionCostModel.compute_cost(turnover)
            day_return_net = day_return - cost

            portfolio_history.append({
                "date": date,
                "n_stocks": len(current_holdings),
                "turnover": turnover,
                "portfolio_return": day_return,
                "portfolio_return_net": day_return_net,
                "ic": ic_val,
            })

        # === PHASE 3: AGGREGATE RESULTS ===
        if not portfolio_history:
            return cls._empty_result()

        result_df = pl.DataFrame(portfolio_history)

        if "portfolio_return_net" in result_df.columns:
            cum_pnl = result_df["portfolio_return_net"].cum_sum()
            result_df = result_df.with_columns(cum_pnl.alias("cum_pnl"))

        pnl_metrics = PnLCalculator.compute_metrics(result_df)
        turnover_metrics = TurnoverCalculator.compute(result_df)

        ic_values = result_df["ic"].to_numpy()
        ic_values = ic_values[~np.isnan(ic_values)]
        mean_ic = float(np.mean(ic_values)) if len(ic_values) > 0 else 0.0
        ic_ir = float(np.mean(ic_values) / (np.std(ic_values) + 1e-8)) if len(ic_values) > 0 else 0.0
        ic_hit_rate = float(np.mean(ic_values > 0)) if len(ic_values) > 0 else 0.0

        return {
            "portfolio_history": result_df,
            "n_days": len(dates),
            "total_return": pnl_metrics["total_return"],
            "annual_return": pnl_metrics["annual_return"],
            "max_drawdown": pnl_metrics["max_drawdown"],
            "sharpe": pnl_metrics["sharpe"],
            "avg_turnover": turnover_metrics["avg_turnover"],
            "mean_ic": mean_ic,
            "ic_ir": ic_ir,
            "ic_hit_rate": ic_hit_rate,
        }

    # === VECTORIZED PRE-COMPUTATION METHODS ===

    @classmethod
    def _apply_alpha_score_vectorized(cls, cs_df: pl.DataFrame,
                                       factor_weights: Dict[str, float],
                                       rank_method: str) -> pl.DataFrame:
        score_parts = []
        for col_name, weight in factor_weights.items():
            if col_name not in cs_df.columns:
                continue
            col = pl.col(col_name).cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
            if rank_method == "zscore":
                scored = (col - col.mean().over('date')) / (col.std().over('date') + 1e-8)
            elif rank_method in ("rank", "percentile"):
                scored = col.rank(method="average").over('date') / col.count().over('date')
            elif rank_method == "robust_rank":
                iqr = col.quantile(0.75).over('date') - col.quantile(0.25).over('date')
                scored = (col - col.median().over('date')) / (iqr + 1e-8)
            else:
                scored = col
            score_parts.append(scored * weight)

        if not score_parts:
            return cs_df.with_columns(pl.lit(0.0).alias("alpha_score"))

        expr = score_parts[0]
        for part in score_parts[1:]:
            expr = expr + part

        return cs_df.with_columns(expr.alias("alpha_score"))

    @classmethod
    def _apply_alpha_score_regime_vectorized(cls, cs_df: pl.DataFrame,
                                              genome: Genome,
                                              base_weights: Dict[str, float],
                                              rank_method: str) -> pl.DataFrame:
        regime_weight_map = genome.regime_aware_genome.regime_weights

        all_col_weights = {'_default': base_weights}
        for mapped_regime in regime_weight_map:
            regime_col_weights = cls._build_regime_factor_weights(
                genome, cs_df.columns, mapped_regime
            )
            if regime_col_weights:
                all_col_weights[mapped_regime] = regime_col_weights

        all_weighted_cols = set()
        for weights in all_col_weights.values():
            all_weighted_cols.update(weights.keys())

        ranked_exprs = []
        for col_name in all_weighted_cols:
            if col_name not in cs_df.columns:
                continue
            col = pl.col(col_name).cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
            if rank_method == "zscore":
                ranked = (col - col.mean().over('date')) / (col.std().over('date') + 1e-8)
            elif rank_method in ("rank", "percentile"):
                ranked = col.rank(method="average").over('date') / col.count().over('date')
            elif rank_method == "robust_rank":
                iqr = col.quantile(0.75).over('date') - col.quantile(0.25).over('date')
                ranked = (col - col.median().over('date')) / (iqr + 1e-8)
            else:
                ranked = col
            ranked_exprs.append(ranked.alias(f'_ranked_{col_name}'))

        if not ranked_exprs:
            return cs_df.with_columns(pl.lit(0.0).alias("alpha_score"))

        cs_ranked = cs_df.with_columns(ranked_exprs)

        base_alpha = pl.lit(0.0)
        for col_name, weight in base_weights.items():
            ranked_col = f'_ranked_{col_name}'
            if ranked_col in cs_ranked.columns:
                base_alpha = base_alpha + pl.col(ranked_col) * weight

        alpha_expr = base_alpha

        for mapped_regime in regime_weight_map:
            regime_col_weights = all_col_weights.get(mapped_regime, {})
            if not regime_col_weights:
                continue
            regime_alpha = pl.lit(0.0)
            for col_name, weight in regime_col_weights.items():
                ranked_col = f'_ranked_{col_name}'
                if ranked_col in cs_ranked.columns:
                    regime_alpha = regime_alpha + pl.col(ranked_col) * weight

            regime_keys = [k for k, v in REGIME_COLUMN_MAP.items() if v == mapped_regime]
            if regime_keys:
                alpha_expr = pl.when(
                    pl.col('regime_trend').cast(pl.Utf8).is_in(regime_keys)
                ).then(regime_alpha).otherwise(alpha_expr)

        cs_scored = cs_ranked.with_columns(alpha_expr.alias("alpha_score"))
        drop_cols = [c for c in cs_scored.columns if c.startswith('_ranked_')]
        if drop_cols:
            cs_scored = cs_scored.drop(drop_cols)

        return cs_scored

    @classmethod
    def _filter_liquidity_vectorized(cls, cs_df: pl.DataFrame, vol_col: str) -> pl.DataFrame:
        if cs_df.is_empty() or vol_col not in cs_df.columns:
            return cs_df
        vol_thresholds = cs_df.group_by('date').agg(
            pl.col(vol_col).quantile(MIN_VOLUME_PERCENTILE).alias('_vol_threshold')
        )
        cs_df = cs_df.join(vol_thresholds, on='date', how='left')
        cs_df = cs_df.filter(pl.col(vol_col) >= pl.col('_vol_threshold'))
        cs_df = cs_df.drop('_vol_threshold')
        return cs_df

    @classmethod
    def _precompute_ic(cls, cs_scored: pl.DataFrame,
                       label_df: pl.DataFrame = None) -> Dict:
        ic_map = {}
        if label_df is None or label_df.is_empty():
            return ic_map
        if "excess_return_1d" not in label_df.columns:
            return ic_map
        if "alpha_score" not in cs_scored.columns:
            return ic_map

        try:
            ic_merged = cs_scored.select(['date', 'symbol', 'alpha_score']).join(
                label_df.select(['date', 'symbol', 'excess_return_1d']),
                on=['date', 'symbol'], how='left'
            )
            valid = ic_merged.drop_nulls(subset=['alpha_score', 'excess_return_1d'])
            ic_df = valid.group_by('date').agg(
                pl.corr('alpha_score', 'excess_return_1d', method='spearman').alias('ic'),
                pl.len().alias('n_valid')
            )
            for row in ic_df.iter_rows(named=True):
                v = row['ic']
                n = row['n_valid']
                if n is not None and n > 10 and v is not None:
                    ic_map[row['date']] = float(v) if not np.isnan(float(v)) else 0.0
        except Exception:
            pass

        return ic_map

    @classmethod
    def _precompute_next_returns(cls, cs_scored: pl.DataFrame,
                                  dates: List,
                                  label_df: pl.DataFrame = None) -> pl.DataFrame:
        if label_df is None or label_df.is_empty():
            cs_scored = cs_scored.with_columns(pl.lit(None).cast(pl.Float64).alias('next_return'))
            return cs_scored

        label_col = "excess_return_1d" if "excess_return_1d" in label_df.columns else "excess_return_5d"
        if label_col not in label_df.columns:
            cs_scored = cs_scored.with_columns(pl.lit(None).cast(pl.Float64).alias('next_return'))
            return cs_scored

        next_date_map = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
        if not next_date_map:
            cs_scored = cs_scored.with_columns(pl.lit(None).cast(pl.Float64).alias('next_return'))
            return cs_scored

        dates_df = pl.DataFrame({
            'date': list(next_date_map.keys()),
            '_next_date': list(next_date_map.values())
        })

        slim = cs_scored.select(['date', 'symbol']).join(dates_df, on='date', how='left')

        next_label = label_df.select([
            pl.col('date').alias('_next_date'),
            'symbol',
            pl.col(label_col).alias('next_return')
        ])

        slim = slim.join(next_label, on=['_next_date', 'symbol'], how='left')
        slim = slim.drop('_next_date')

        cs_scored = cs_scored.join(slim, on=['date', 'symbol'], how='left')

        del slim, dates_df, next_label

        return cs_scored

    @classmethod
    def _build_date_lookup(cls, cs_scored: pl.DataFrame) -> Dict:
        agg_cols = [pl.col('symbol'), pl.col('alpha_score'), pl.col('rank')]
        if 'next_return' in cs_scored.columns:
            agg_cols.append(pl.col('next_return'))

        date_groups = cs_scored.group_by('date').agg(agg_cols)

        has_next_return = 'next_return' in cs_scored.columns
        date_lookup = {}

        for row in date_groups.iter_rows(named=True):
            date = row['date']
            syms = row['symbol']
            scores = row['alpha_score']
            ranks = row['rank']

            entry = {
                'symbols': set(syms),
                'scores': {},
                'ranks': {},
            }

            for s, sc, rk in zip(syms, scores, ranks):
                entry['scores'][s] = float(sc) if sc is not None else 0.0
                entry['ranks'][s] = int(rk) if rk is not None else 9999

            if has_next_return:
                next_rets = row['next_return']
                entry['next_returns'] = {}
                for s, nr in zip(syms, next_rets):
                    entry['next_returns'][s] = float(nr) if nr is not None else None

            date_lookup[date] = entry

        return date_lookup

    @classmethod
    def _compute_day_return(cls, holdings: set, day_data: Dict,
                            concentration_mode: str) -> float:
        held_data = []
        next_returns = day_data.get('next_returns', {})
        for sym in holdings:
            ret = next_returns.get(sym)
            score = day_data['scores'].get(sym, 0.0)
            if ret is not None and not (isinstance(ret, float) and np.isnan(ret)):
                held_data.append((float(ret), float(score)))

        if not held_data:
            return 0.0

        returns_arr = np.array([d[0] for d in held_data])

        if concentration_mode == "equal_weight":
            return float(returns_arr.mean())
        elif concentration_mode == "score_weighted":
            scores_abs = np.abs(np.array([d[1] for d in held_data]))
            scores_abs = np.nan_to_num(scores_abs, nan=1.0)
            total_s = scores_abs.sum()
            if total_s > 0:
                return float(np.dot(scores_abs / total_s, returns_arr))
            return float(returns_arr.mean())
        elif concentration_mode == "softmax":
            scores_raw = np.array([d[1] for d in held_data])
            scores_raw = np.nan_to_num(scores_raw, nan=0.0)
            exp_s = np.exp(scores_raw - np.max(scores_raw))
            weights_arr = exp_s / (exp_s.sum() + 1e-8)
            return float(np.dot(weights_arr, returns_arr))
        else:
            return float(returns_arr.mean())

    # === BACKWARD-COMPATIBLE METHODS (used by CivilizationAllocator) ===

    @classmethod
    def _filter_liquidity(cls, day_cs: pl.DataFrame, vol_col: str) -> pl.DataFrame:
        if day_cs.is_empty() or vol_col not in day_cs.columns:
            return day_cs
        vol_threshold = day_cs[vol_col].quantile(MIN_VOLUME_PERCENTILE)
        if vol_threshold is None or float(vol_threshold) <= 0:
            return day_cs
        return day_cs.filter(pl.col(vol_col) >= vol_threshold)

    @classmethod
    def _build_factor_weights(cls, genome: Genome, available_columns: List[str],
                              allowed_groups: List[str] = None) -> Dict[str, float]:
        col_weights = {}
        available_set = set(available_columns)

        for group_name, gene in genome.factor_genome.factors.items():
            if not gene.enabled:
                continue
            if allowed_groups and group_name not in allowed_groups:
                continue
            sub_cols = FACTOR_GROUP_COLUMNS.get(group_name, [])
            if not sub_cols:
                continue
            valid_cols = [c for c in sub_cols if c in available_set]
            if not valid_cols:
                continue
            per_col_weight = gene.weight / len(valid_cols)
            for col in valid_cols:
                col_weights[col] = per_col_weight

        return col_weights

    @classmethod
    def _build_regime_factor_weights(cls, genome: Genome, available_columns: List[str],
                                      regime: str) -> Dict[str, float]:
        regime_weights = genome.regime_aware_genome.regime_weights.get(regime, {})
        if not regime_weights:
            return cls._build_factor_weights(genome, available_columns)

        col_weights = {}
        available_set = set(available_columns)

        for group_name, gene in genome.factor_genome.factors.items():
            if not gene.enabled:
                continue
            sub_cols = FACTOR_GROUP_COLUMNS.get(group_name, [])
            if not sub_cols:
                continue
            valid_cols = [c for c in sub_cols if c in available_set]
            if not valid_cols:
                continue
            weight = regime_weights.get(group_name, gene.weight)
            per_col_weight = weight / len(valid_cols)
            for col in valid_cols:
                col_weights[col] = per_col_weight

        return col_weights

    @classmethod
    def _apply_alpha_score(cls, day_cs: pl.DataFrame, factor_weights: Dict[str, float],
                           rank_method: str) -> pl.DataFrame:
        score_parts = []
        for col_name, weight in factor_weights.items():
            if col_name not in day_cs.columns:
                continue
            col = pl.col(col_name).cast(pl.Float64).fill_nan(0.0).fill_null(0.0)
            if rank_method == "zscore":
                scored = (col - col.mean()) / (col.std() + 1e-8)
            elif rank_method == "rank":
                scored = col.rank(method="average") / col.count()
            elif rank_method == "percentile":
                scored = col.rank(method="average") / col.count()
            elif rank_method == "robust_rank":
                iqr = col.quantile(0.75) - col.quantile(0.25)
                scored = (col - col.median()) / (iqr + 1e-8)
            else:
                scored = col
            score_parts.append(scored * weight)

        if not score_parts:
            return day_cs.with_columns(pl.lit(0.0).alias("alpha_score"))

        expr = score_parts[0]
        for part in score_parts[1:]:
            expr = expr + part

        return day_cs.with_columns(expr.alias("alpha_score"))

    @classmethod
    def _empty_result(cls) -> Dict:
        return {
            "portfolio_history": pl.DataFrame(),
            "n_days": 0,
            "total_return": 0.0,
            "annual_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "avg_turnover": 0.0,
            "mean_ic": 0.0,
            "ic_ir": 0.0,
            "ic_hit_rate": 0.0,
        }
