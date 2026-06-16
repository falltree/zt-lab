"""Risk Appetite Engine - 市场风险偏好识别引擎。

核心思想: volatile有两种:
- Risk-on Volatile: AI行情/小票狂潮/情绪主升 → Hunter主导
- Risk-off Volatile: 股灾/去杠杆/恐慌 → Core主导

识别指标:
1. 小票相对强度 (中证2000 vs 沪深300 proxy)
2. 上涨扩散率 (正收益股票占比)
3. 成交额扩散 (小票成交额占比)
4. 高Beta扩散 (高波动股平均收益)
5. 涨停扩散 (极端正收益股票数量)

输出: risk_appetite ∈ {risk_on, neutral, risk_off}
      confidence ∈ [0, 1]
"""
import polars as pl
import numpy as np
from typing import Dict, Optional, Tuple
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("risk_appetite", "trainhub")

RISK_ON_THRESHOLD = 0.35
RISK_OFF_THRESHOLD = -0.20
SMALLCAP_PROXY_TOPK = 300
LARGECAP_PROXY_TOPK = 50


class RiskAppetiteEngine:
    """市场风险偏好识别引擎"""

    RISK_STATES = ["risk_on", "neutral", "risk_off"]

    _cache = None
    _cache_date = None

    @classmethod
    def assess(cls, cs_df: pl.DataFrame = None,
               date_str: str = None,
               regime: str = None) -> Dict:
        """评估市场风险偏好。

        优先使用RS矩阵（指数生态），降级使用个股统计推断。

        Returns:
            {
                "risk_appetite": "risk_on" | "neutral" | "risk_off",
                "confidence": float [0, 1],
                "risk_vector": {
                    "smallcap_strength": float,
                    "growth_strength": float,
                    "tech_strength": float,
                    "defensive_strength": float,
                    "resource_cycle": float,
                },
                "signals": {...},
                "civilization_allocation": {
                    "core_weight": float,
                    "hunter_weight": float,
                }
            }
        """
        risk_vector = cls._load_risk_vector(date_str)

        if risk_vector:
            return cls._assess_from_rs_matrix(risk_vector, regime, date_str)

        if cs_df is None or (hasattr(cs_df, 'is_empty') and cs_df.is_empty()):
            return cls._default_assessment(regime)

        signals = cls._compute_signals(cs_df)
        risk_score = cls._compute_risk_score(signals, regime)
        risk_appetite = cls._classify(risk_score)
        confidence = cls._compute_confidence(signals)
        allocation = cls._compute_civilization_allocation(risk_appetite, confidence)

        risk_vector = {
            "smallcap_strength": signals.get("smallcap_strength", 0.0),
            "growth_strength": signals.get("advance_decline", 0.0),
            "tech_strength": signals.get("high_beta_return", 0.0),
            "defensive_strength": -signals.get("advance_decline", 0.0),
            "resource_cycle": 0.0,
        }

        return {
            "risk_appetite": risk_appetite,
            "risk_score": round(risk_score, 4),
            "confidence": round(confidence, 4),
            "risk_vector": {k: round(v, 4) for k, v in risk_vector.items()},
            "signals": {k: round(v, 4) for k, v in signals.items()},
            "civilization_allocation": allocation,
            "source": "stock_inference",
        }

    @classmethod
    def _load_risk_vector(cls, date_str: str = None) -> Optional[Dict[str, float]]:
        """从RS矩阵加载风险偏好向量。"""
        try:
            from engines.ecology.rs_matrix import RSMatrixEngine
            vector = RSMatrixEngine.get_risk_vector(date_str)
            if vector and len(vector) >= 3:
                return vector
        except Exception:
            pass
        return None

    @classmethod
    def _assess_from_rs_matrix(cls, risk_vector: Dict[str, float],
                                regime: str = None,
                                date_str: str = None) -> Dict:
        """基于RS矩阵的风险偏好评估（质变级升级）。"""
        smallcap = risk_vector.get("smallcap_strength", 0.0)
        growth = risk_vector.get("growth_strength", 0.0)
        tech = risk_vector.get("tech_strength", 0.0)
        defensive = risk_vector.get("defensive_strength", 0.0)
        resource = risk_vector.get("resource_cycle", 0.0)
        microcap = risk_vector.get("microcap_mania", 0.0)
        ai = risk_vector.get("ai_cycle", 0.0)

        risk_score = (
            smallcap * 0.25
            + growth * 0.20
            + tech * 0.20
            + microcap * 0.15
            + ai * 0.10
            - defensive * 0.15
            + resource * 0.05
        )

        if regime == "bull":
            risk_score += 0.10
        elif regime == "bear":
            risk_score -= 0.15

        risk_appetite = cls._classify(risk_score)

        signal_vals = [abs(v) for v in risk_vector.values() if v is not None]
        avg_magnitude = float(np.mean(signal_vals)) if signal_vals else 0.0
        n_positive = sum(1 for v in risk_vector.values() if v is not None and v > 0.1)
        n_total = max(1, len([v for v in risk_vector.values() if v is not None]))
        agreement = n_positive / n_total
        confidence = min(1.0, agreement * 0.6 + avg_magnitude * 0.4)

        allocation = cls._compute_civilization_allocation(risk_appetite, confidence)

        return {
            "risk_appetite": risk_appetite,
            "risk_score": round(risk_score, 4),
            "confidence": round(confidence, 4),
            "risk_vector": {k: round(v, 4) for k, v in risk_vector.items()},
            "signals": {},
            "civilization_allocation": allocation,
            "source": "rs_matrix",
        }

    @classmethod
    def assess_history(cls, cs_df: pl.DataFrame,
                       regime_map: Dict[str, str] = None) -> Dict[str, Dict]:
        """为历史每一天评估风险偏好。

        Returns:
            {date_str: assessment_dict}
        """
        if cs_df is None or cs_df.is_empty():
            return {}

        if regime_map is None:
            regime_map = {}

        dates = sorted(cs_df["date"].unique().to_list())
        result = {}

        for date in dates:
            date_str = str(date)
            day_cs = cs_df.filter(pl.col("date") == date)
            if day_cs.is_empty():
                continue
            regime = regime_map.get(date_str, "sideways")
            result[date_str] = cls.assess(day_cs, date_str, regime)

        n_on = sum(1 for v in result.values() if v["risk_appetite"] == "risk_on")
        n_off = sum(1 for v in result.values() if v["risk_appetite"] == "risk_off")
        n_neutral = sum(1 for v in result.values() if v["risk_appetite"] == "neutral")
        logger.info(f"Risk appetite history: risk_on={n_on} neutral={n_neutral} risk_off={n_off}")

        return result

    @classmethod
    def _compute_signals(cls, cs_df: pl.DataFrame) -> Dict[str, float]:
        """计算5个风险偏好信号。"""
        signals = {}

        signals["smallcap_strength"] = cls._signal_smallcap_strength(cs_df)
        signals["advance_decline"] = cls._signal_advance_decline(cs_df)
        signals["volume_dispersion"] = cls._signal_volume_dispersion(cs_df)
        signals["high_beta_return"] = cls._signal_high_beta_return(cs_df)
        signals["limit_up_ratio"] = cls._signal_limit_up_ratio(cs_df)

        return signals

    @classmethod
    def _signal_smallcap_strength(cls, cs_df: pl.DataFrame) -> float:
        """小票相对强度: 小市值股票平均收益 vs 大市值股票平均收益。

        使用成交量作为市值代理（成交量大的通常是大盘股）。
        小票跑赢 → risk_on
        """
        if "vol" not in cs_df.columns:
            return 0.0

        vol_col = cs_df["vol"].drop_nulls()
        if vol_col.is_empty() or vol_col.len() < 100:
            return 0.0

        q75 = float(vol_col.quantile(0.75))
        q25 = float(vol_col.quantile(0.25))

        small_cs = cs_df.filter(pl.col("vol") <= q25)
        large_cs = cs_df.filter(pl.col("vol") >= q75)

        if small_cs.is_empty() or large_cs.is_empty():
            return 0.0

        ret_col = None
        for col in ["excess_return_1d", "future_return_1d", "close"]:
            if col in cs_df.columns:
                ret_col = col
                break

        if ret_col is None:
            return 0.0

        small_ret = float(small_cs[ret_col].drop_nulls().mean() or 0.0)
        large_ret = float(large_cs[ret_col].drop_nulls().mean() or 0.0)

        if ret_col == "close" and "open" in cs_df.columns:
            small_ret = 0.0
            large_ret = 0.0

        strength = small_ret - large_ret
        return float(np.clip(strength * 20, -1.0, 1.0))

    @classmethod
    def _signal_advance_decline(cls, cs_df: pl.DataFrame) -> float:
        """上涨扩散率: 正收益股票占比。

        大部分股票上涨 → risk_on
        大部分股票下跌 → risk_off
        """
        ret_col = None
        for col in ["excess_return_1d", "future_return_1d"]:
            if col in cs_df.columns:
                ret_col = col
                break

        if ret_col is None:
            return 0.0

        rets = cs_df[ret_col].drop_nulls()
        if rets.is_empty():
            return 0.0

        advance_ratio = float((rets > 0).sum()) / rets.len()
        return float(np.clip((advance_ratio - 0.5) * 2, -1.0, 1.0))

    @classmethod
    def _signal_volume_dispersion(cls, cs_df: pl.DataFrame) -> float:
        """成交额扩散: 小票成交额占比。

        小票成交活跃 → risk_on（资金流向中小盘）
        大票成交集中 → risk_off（资金避险大盘）
        """
        if "amount" not in cs_df.columns and "vol" not in cs_df.columns:
            return 0.0

        vol_col_name = "amount" if "amount" in cs_df.columns else "vol"
        vol_data = cs_df.select(["symbol", vol_col_name]).drop_nulls()
        if vol_data.is_empty() or vol_data.height < 100:
            return 0.0

        q25 = float(vol_data[vol_col_name].quantile(0.25))
        q75 = float(vol_data[vol_col_name].quantile(0.75))

        if q75 <= 0:
            return 0.0

        small_vol = float(vol_data.filter(pl.col(vol_col_name) <= q25)[vol_col_name].sum())
        large_vol = float(vol_data.filter(pl.col(vol_col_name) >= q75)[vol_col_name].sum())

        total = small_vol + large_vol
        if total <= 0:
            return 0.0

        small_ratio = small_vol / total
        return float(np.clip((small_ratio - 0.3) * 3.0, -1.0, 1.0))

    @classmethod
    def _signal_high_beta_return(cls, cs_df: pl.DataFrame) -> float:
        """高Beta扩散: 高波动股平均收益。

        高波动股赚钱 → risk_on（市场追逐风险）
        高波动股亏钱 → risk_off（市场规避风险）
        """
        if "vol" not in cs_df.columns:
            return 0.0

        ret_col = None
        for col in ["excess_return_1d", "future_return_1d"]:
            if col in cs_df.columns:
                ret_col = col
                break

        if ret_col is None:
            return 0.0

        vol_data = cs_df.select(["symbol", "vol", ret_col]).drop_nulls()
        if vol_data.is_empty() or vol_data.height < 100:
            return 0.0

        q75 = float(vol_data["vol"].quantile(0.75))
        high_beta = vol_data.filter(pl.col("vol") >= q75)

        if high_beta.is_empty():
            return 0.0

        high_beta_ret = float(high_beta[ret_col].mean() or 0.0)
        return float(np.clip(high_beta_ret * 20, -1.0, 1.0))

    @classmethod
    def _signal_limit_up_ratio(cls, cs_df: pl.DataFrame) -> float:
        """涨停扩散: 极端正收益股票占比。

        大量涨停 → risk_on（情绪高潮/题材扩散）
        无涨停 → neutral或risk_off
        """
        ret_col = None
        for col in ["excess_return_1d", "future_return_1d"]:
            if col in cs_df.columns:
                ret_col = col
                break

        if ret_col is None:
            return 0.0

        rets = cs_df[ret_col].drop_nulls()
        if rets.is_empty() or rets.len() < 100:
            return 0.0

        limit_up_threshold = 0.08
        n_limit_up = int((rets > limit_up_threshold).sum())
        ratio = n_limit_up / rets.len()

        return float(np.clip(ratio * 10, 0.0, 1.0))

    @classmethod
    def _compute_risk_score(cls, signals: Dict[str, float],
                            regime: str = None) -> float:
        """综合计算风险偏好分数。

        加权组合5个信号 + regime辅助修正。
        正值 → risk_on, 负值 → risk_off
        """
        weights = {
            "smallcap_strength": 0.25,
            "advance_decline": 0.25,
            "volume_dispersion": 0.15,
            "high_beta_return": 0.20,
            "limit_up_ratio": 0.15,
        }

        score = 0.0
        for sig_name, weight in weights.items():
            val = signals.get(sig_name, 0.0)
            score += val * weight

        if regime == "bull":
            score += 0.15
        elif regime == "bear":
            score -= 0.20
        elif regime == "volatile":
            pass
        elif regime == "sideways":
            score -= 0.05

        return float(np.clip(score, -1.0, 1.0))

    @classmethod
    def _classify(cls, risk_score: float) -> str:
        """将风险偏好分数分类。"""
        if risk_score > RISK_ON_THRESHOLD:
            return "risk_on"
        elif risk_score < RISK_OFF_THRESHOLD:
            return "risk_off"
        else:
            return "neutral"

    @classmethod
    def _compute_confidence(cls, signals: Dict[str, float]) -> float:
        """计算风险偏好判断的置信度。

        信号方向越一致 → 置信度越高。
        """
        vals = list(signals.values())
        if not vals:
            return 0.0

        n_positive = sum(1 for v in vals if v > 0.1)
        n_negative = sum(1 for v in vals if v < -0.1)
        n_total = len(vals)

        agreement = max(n_positive, n_negative) / n_total
        avg_magnitude = float(np.mean([abs(v) for v in vals]))

        confidence = agreement * 0.6 + min(1.0, avg_magnitude * 2) * 0.4
        return float(np.clip(confidence, 0.0, 1.0))

    @classmethod
    def _compute_civilization_allocation(cls, risk_appetite: str,
                                          confidence: float) -> Dict[str, float]:
        """根据风险偏好计算文明分配比例。

        risk_on:  Hunter主导 (最高70%)
        neutral:  Core主导 (60%)
        risk_off: Core绝对主导 (最高85%)

        confidence越高，偏离neutral越大。
        """
        base_allocations = {
            "risk_on": (0.30, 0.70),
            "neutral": (0.60, 0.40),
            "risk_off": (0.85, 0.15),
        }

        core_base, hunter_base = base_allocations.get(risk_appetite, (0.60, 0.40))

        neutral_core = 0.60
        deviation = (core_base - neutral_core) * confidence

        core_weight = float(np.clip(neutral_core + deviation, 0.10, 0.90))
        hunter_weight = 1.0 - core_weight

        return {
            "core_weight": round(core_weight, 4),
            "hunter_weight": round(hunter_weight, 4),
        }

    @classmethod
    def _default_assessment(cls, regime: str = None) -> Dict:
        """无法计算时的默认评估。"""
        if regime == "bull":
            alloc = {"core_weight": 0.45, "hunter_weight": 0.55}
            appetite = "risk_on"
        elif regime == "bear":
            alloc = {"core_weight": 0.80, "hunter_weight": 0.20}
            appetite = "risk_off"
        else:
            alloc = {"core_weight": 0.60, "hunter_weight": 0.40}
            appetite = "neutral"

        return {
            "risk_appetite": appetite,
            "risk_score": 0.0,
            "confidence": 0.0,
            "signals": {
                "smallcap_strength": 0.0,
                "advance_decline": 0.0,
                "volume_dispersion": 0.0,
                "high_beta_return": 0.0,
                "limit_up_ratio": 0.0,
            },
            "civilization_allocation": alloc,
        }
