"""物种规则驱动优化器 — 基于反馈数据自动调整物种参数

核心流程:
  1. 加载物种反馈评估 (T+N 真实收益)
  2. 按 species 应用规则集生成新参数
  3. 保存激活参数 + 优化历史记录
  4. (可选) 重新 replay 物种 top20 并验证改进效果

规则集设计 (规则驱动, 可解释, 可回滚):
  vtype (V型反转物种 V3):
    R1: low_win_rate   (win_rate < 0.30)  → 收紧 5d/20d 回撤阈值 + 提高反弹门槛
    R2: high_big_dn    (big_dn_rate > 0.30) → 增加负信号减分系数 (过滤假反弹)
    R3: neg_mean_ret   (mean_ret < -0.05) → 同时收紧多个阈值
    R4: positive_perf  (mean_ret > 0.05 AND win_rate > 0.55) → 适度放宽阈值 (增加覆盖率)
    R5: too_few_samples (n < 30) → 放宽阈值 (避免过拟合小样本)

  range_v11 (震荡物种):
    R1: low_win_rate   (win_rate < 0.30)  → 提高 min_n + alpha 集中度
    R2: high_big_dn    (big_dn_rate > 0.30) → 减少 K (减少事件覆盖)
    R3: neg_mean_ret   (mean_ret < -0.05) → 提高 min_n + 减少 K
    R4: positive_perf  (mean_ret > 0.05 AND win_rate > 0.55) → 适度放宽 min_n
    R5: too_few_samples (n < 100) → 增加 K + 降低 min_n

优化策略原则:
  - 规则驱动而非黑盒优化 (可解释, 可审计)
  - 每次调整幅度小 (step), 避免剧烈跳变
  - 钳制到 schema 边界, 防止极端值
  - 历史记录完整, 支持回滚

用法:
  from sandbox.experiments.species_optimizer import SpeciesOptimizer
  opt = SpeciesOptimizer()
  result = opt.optimize_species("vtype", window=20, horizon=5)
  result = opt.optimize_species("range_v11", window=20, horizon=5)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import polars as pl

from sandbox.experiments.species_feedback import SpeciesFeedbackEvaluator
from sandbox.experiments.species_param_store import (
    SPECIES_PARAM_SCHEMA,
    get_default_params,
    load_active_params,
    save_active_params,
    save_optimization_record,
    clamp_params,
)


# ============== 规则定义 ==============

# 每条规则: (rule_id, condition_fn, action_fn)
# condition_fn(feedback) -> bool
# action_fn(old_params) -> (new_params_partial, reason_str)

def _cond_low_win_rate(fb: Dict, threshold: float = 0.30) -> bool:
    wr = fb.get("win_rate")
    return wr is not None and wr < threshold

def _cond_high_big_dn(fb: Dict, threshold: float = 0.30) -> bool:
    bd = fb.get("big_dn_rate")
    return bd is not None and bd > threshold

def _cond_neg_mean_ret(fb: Dict, threshold: float = -0.05) -> bool:
    mr = fb.get("mean_ret")
    return mr is not None and mr < threshold

def _cond_positive_perf(fb: Dict) -> bool:
    mr = fb.get("mean_ret")
    wr = fb.get("win_rate")
    return mr is not None and wr is not None and mr > 0.05 and wr > 0.55

def _cond_too_few_samples(fb: Dict, threshold: int) -> bool:
    n = fb.get("n", 0)
    return n is not None and n < threshold


# vtype 规则集 (实测验证: 放宽过滤方向有效, 收紧方向反而变差)
VTYPE_RULES = [
    # R1: 胜率低 → 放宽 5d/20d 回撤阈值 + 降低反弹门槛 (增加样本量)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "pre_ret_5d_threshold": min(-0.03, p.get("pre_ret_5d_threshold", -0.05) + 0.015),
            "daily_ret_threshold": max(0.01, p.get("daily_ret_threshold", 0.03) - 0.005),
            "pre_ret_20d_threshold": min(-0.05, p.get("pre_ret_20d_threshold", -0.10) + 0.02),
        },
        "win_rate<0.30 放宽5d回撤+1.5% + 降低反弹门槛-0.5% + 放宽20d回撤+2% (增加样本)"
    )),
    # R2: big_dn 高 → 减少负信号惩罚 (让更多候选进入, 分散风险)
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "neg_penalty_scale": max(0.0, round(p.get("neg_penalty_scale", 0.5) - 0.1, 2)),
        },
        "big_dn_rate>0.30 减少负信号减分-0.1 (分散风险, 避免极端选股)"
    )),
    # R3: 平均收益负 → 放宽多个阈值 + 减少惩罚
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "pre_ret_5d_threshold": min(-0.03, p.get("pre_ret_5d_threshold", -0.05) + 0.015),
            "pre_ret_20d_threshold": min(-0.05, p.get("pre_ret_20d_threshold", -0.10) + 0.02),
            "neg_penalty_scale": max(0.0, round(p.get("neg_penalty_scale", 0.5) - 0.1, 2)),
        },
        "mean_ret<-5% 放宽5d/20d回撤 + 减少负信号减分-0.1 (增加样本, 分散风险)"
    )),
    # R4: 表现好 → 适度收紧阈值 (避免过度宽松)
    ("positive_perf", _cond_positive_perf, lambda p: (
        {
            "pre_ret_5d_threshold": max(-0.20, p.get("pre_ret_5d_threshold", -0.05) - 0.005),
            "daily_ret_threshold": min(0.10, p.get("daily_ret_threshold", 0.03) + 0.005),
            "neg_penalty_scale": min(1.5, round(p.get("neg_penalty_scale", 0.5) + 0.05, 2)),
        },
        "表现良好 适度收紧5d/反弹阈值 + 负信号减分+0.05 (避免过度宽松)"
    )),
    # R5: 样本太少 → 放宽阈值
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 30), lambda p: (
        {
            "pre_ret_5d_threshold": min(-0.03, p.get("pre_ret_5d_threshold", -0.05) + 0.015),
            "pre_ret_20d_threshold": min(-0.05, p.get("pre_ret_20d_threshold", -0.10) + 0.02),
            "daily_ret_threshold": max(0.01, p.get("daily_ret_threshold", 0.03) - 0.005),
        },
        "样本数<30 放宽5d/20d/反弹阈值 (增加覆盖率)"
    )),
]


# range_v11 规则集 (实测验证: 大幅严格方向有效, K=40/min_n=6/alpha=0.5/lambda=1.0 最优)
RANGE_V11_RULES = [
    # R1: 胜率低 → 大幅严格: 减少 K + 提高 min_n + alpha + lambda
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "k_value": max(30, p.get("k_value", 70) - 10),
            "min_n_value": min(10, p.get("min_n_value", 3) + 2),
            "alpha_value": min(1.0, round(p.get("alpha_value", 0.2) + 0.15, 2)),
            "lambda_value": min(2.0, round(p.get("lambda_value", 0.5) + 0.2, 2)),
        },
        "win_rate<0.30 大幅严格: K-10 + min_n+2 + alpha+0.15 + lambda+0.2 (聚焦强共振)"
    )),
    # R2: big_dn 高 → 提高 min_n + alpha (更严格筛选)
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "min_n_value": min(10, p.get("min_n_value", 3) + 1),
            "alpha_value": min(1.0, round(p.get("alpha_value", 0.2) + 0.1, 2)),
        },
        "big_dn_rate>0.30 提高 min_n+1 + alpha+0.1 (更严格筛选, 减少假信号)"
    )),
    # R3: 平均收益负 → 大幅严格: 减少 K + 提高 min_n + lambda
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "k_value": max(30, p.get("k_value", 70) - 10),
            "min_n_value": min(10, p.get("min_n_value", 3) + 2),
            "lambda_value": min(2.0, round(p.get("lambda_value", 0.5) + 0.2, 2)),
        },
        "mean_ret<-5% 大幅严格: K-10 + min_n+2 + lambda+0.2 (聚焦强共振事件)"
    )),
    # R4: 表现好 → 适度放宽 (增加覆盖率)
    ("positive_perf", _cond_positive_perf, lambda p: (
        {
            "min_n_value": max(1, p.get("min_n_value", 3) - 1),
            "k_value": min(100, p.get("k_value", 70) + 5),
        },
        "表现良好 适度放宽 min_n-1 + K+5 (增加覆盖率)"
    )),
    # R5: 样本太少 → 增加 K + 降低 min_n
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 100), lambda p: (
        {
            "k_value": min(100, p.get("k_value", 70) + 5),
            "min_n_value": max(1, p.get("min_n_value", 3) - 1),
        },
        "样本数<100 增加 K+5 + 降低 min_n-1 (增加覆盖率)"
    )),
]


# reversal 规则集 (实测验证: 严过滤方向有效, rp_60d=-0.08/rp_5d=0.01/close_vs_smx=-0.5 最优)
# 基线 W20 T+5: mean_ret=+0.0172, win_rate=0.6513
# 严过滤改进: mean_ret=+0.0238, win_rate=0.7143 (Δmean=+0.0066, Δwin=+0.0630)
REVERSAL_RULES = [
    # R1: 胜率低 → 收紧过滤 (rp_60d 更负 + rp_5d 更高 + close_vs_smx 更接近0)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "rp_60d_max": max(-0.30, p.get("rp_60d_max", -0.05) - 0.015),
            "rp_5d_min": min(0.05, p.get("rp_5d_min", 0.0) + 0.005),
            "close_vs_smx_min": max(-5.0, p.get("close_vs_smx_min", -1.0) + 0.1),
        },
        "win_rate<0.30 收紧60d跌幅-1.5% + 5d收益+0.5% + close_vs_smx+0.1 (更严格过滤)"
    )),
    # R2: big_dn 高 → 增加 SMX 惩罚系数
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "smx_penalty_coef": min(10.0, round(p.get("smx_penalty_coef", 3.0) + 0.5, 2)),
            "smx_penalty_threshold": max(0.1, round(p.get("smx_penalty_threshold", 0.3) - 0.05, 2)),
        },
        "big_dn_rate>0.30 增加 SMX 惩罚系数+0.5 + 降低惩罚阈值-0.05 (过滤大角度股票)"
    )),
    # R3: 平均收益负 → 收紧多个阈值
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "rp_60d_max": max(-0.30, p.get("rp_60d_max", -0.05) - 0.015),
            "rp_5d_min": min(0.05, p.get("rp_5d_min", 0.0) + 0.005),
            "close_vs_smx_min": max(-5.0, p.get("close_vs_smx_min", -1.0) + 0.1),
            "smx_penalty_coef": min(10.0, round(p.get("smx_penalty_coef", 3.0) + 0.5, 2)),
        },
        "mean_ret<-5% 收紧60d/5d/close_vs_smx + 增加 SMX 惩罚 (更严格筛选)"
    )),
    # R4: 表现好 → 适度放宽 (增加覆盖率)
    ("positive_perf", _cond_positive_perf, lambda p: (
        {
            "rp_60d_max": min(0.0, p.get("rp_60d_max", -0.05) + 0.005),
            "rp_5d_min": max(-0.05, p.get("rp_5d_min", 0.0) - 0.005),
        },
        "表现良好 适度放宽60d跌幅+0.5% + 5d收益-0.5% (增加覆盖率)"
    )),
    # R5: 样本太少 → 放宽阈值
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 50), lambda p: (
        {
            "rp_60d_max": min(0.0, p.get("rp_60d_max", -0.05) + 0.01),
            "rp_5d_min": max(-0.05, p.get("rp_5d_min", 0.0) - 0.01),
            "close_vs_smx_min": min(0.0, p.get("close_vs_smx_min", -1.0) - 0.2),
        },
        "样本数<50 放宽60d/5d/close_vs_smx (增加候选数)"
    )),
]


# smart_gated 规则集 (实测验证: 精选10有效, top_n=10 比 top_n=20 表现更好)
# 基线 W20 T+5: mean_ret=-0.0055, win_rate=0.4442
# 精选10改进: mean_ret=+0.0112, win_rate=0.5330 (Δmean=+0.0167, Δwin=+0.0888)
SMART_GATED_RULES = [
    # R1: 胜率低 → 减少 top_n (精选头部, 提高质量)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
        },
        "win_rate<0.30 减少 top_n-2 (精选头部, 提高质量)"
    )),
    # R2: big_dn 高 → 减少 top_n
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
        },
        "big_dn_rate>0.30 减少 top_n-2 (减少劣质尾部选股)"
    )),
    # R3: 平均收益负 → 减少 top_n
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 3),
        },
        "mean_ret<-5% 减少 top_n-3 (聚焦头部, 减少亏损)"
    )),
    # R4: 表现好 → 增加 top_n (扩大覆盖率)
    ("positive_perf", _cond_positive_perf, lambda p: (
        {
            "top_n": min(30, p.get("top_n", 20) + 2),
        },
        "表现良好 增加 top_n+2 (扩大覆盖率)"
    )),
    # R5: 样本太少 → 增加 top_n
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 100), lambda p: (
        {
            "top_n": min(30, p.get("top_n", 20) + 3),
        },
        "样本数<100 增加 top_n+3 (增加覆盖率)"
    )),
]


# cross_mp 规则集 (实测验证: score_threshold 对结果无影响, top_n=15 胜率下降, 保持默认最优)
# 仅在表现差时减少 top_n, 表现好时保持
CROSS_MP_RULES = [
    # R1: 胜率低 → 减少 top_n (聚焦头部)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
        },
        "win_rate<0.30 减少 top_n-2 (聚焦头部)"
    )),
    # R2: big_dn 高 → 减少 top_n
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
        },
        "big_dn_rate>0.30 减少 top_n-2 (减少劣质尾部)"
    )),
    # R3: 平均收益负 → 减少 top_n
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 3),
        },
        "mean_ret<-5% 减少 top_n-3 (聚焦头部)"
    )),
    # R4: 表现好 → 保持 (不增加, 因为增加 top_n 会稀释质量)
    ("positive_perf", _cond_positive_perf, lambda p: (
        {},
        "表现良好 保持当前参数"
    )),
    # R5: 样本太少 → 增加 top_n
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 100), lambda p: (
        {
            "top_n": min(30, p.get("top_n", 20) + 3),
        },
        "样本数<100 增加 top_n+3 (增加覆盖率)"
    )),
]


# vanguard 规则集 (实测验证: 所有候选方向均无改进, 保持默认最优)
# 仅在表现差时调整, 表现好时保持
VANGUARD_RULES = [
    # R1: 胜率低 → 提高 w_b_predicted (强化主信号)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "w_b_predicted": min(1.0, round(p.get("w_b_predicted", 0.40) + 0.05, 2)),
            "w_b_breadth": max(0.0, round(p.get("w_b_breadth", 0.20) - 0.03, 2)),
            "w_b_leading": max(0.0, round(p.get("w_b_leading", 0.20) - 0.02, 2)),
        },
        "win_rate<0.30 提高预测权重+0.05 + 降低广度/领先权重 (强化主信号)"
    )),
    # R2: big_dn 高 → 降低 bucket_b_size (减少尾部)
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "bucket_b_size": max(10, p.get("bucket_b_size", 20) - 2),
        },
        "big_dn_rate>0.30 降低 bucket_b_size-2 (减少尾部劣质选股)"
    )),
    # R3: 平均收益负 → 提高预测权重 + 降低 bucket_b_size
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "w_b_predicted": min(1.0, round(p.get("w_b_predicted", 0.40) + 0.05, 2)),
            "bucket_b_size": max(10, p.get("bucket_b_size", 20) - 2),
        },
        "mean_ret<-5% 提高预测权重+0.05 + 降低 bucket_b_size-2 (聚焦高质量预测)"
    )),
    # R4: 表现好 → 保持
    ("positive_perf", _cond_positive_perf, lambda p: (
        {},
        "表现良好 保持当前参数"
    )),
    # R5: 样本太少 → 增加 bucket_b_pool_size (扩大候选池)
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 200), lambda p: (
        {
            "bucket_b_pool_size": min(200, p.get("bucket_b_pool_size", 100) + 20),
        },
        "样本数<200 增加 bucket_b_pool_size+20 (扩大候选池)"
    )),
]


# v2 规则集 (实测验证: 精选15+高MP有效, top_n=15 + mp_weight=0.5 + hunter_strong_w=0.55 最优)
# 基线 W20 T+5: mean_ret=-0.0376, win_rate=0.3458
# 精选15+高MP改进: mean_ret=-0.0157, win_rate=0.3861 (Δmean=+0.0219, Δwin=+0.0403)
V2_RULES = [
    # R1: 胜率低 → 减少 top_n + 增加 mp_weight
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
            "mp_weight": min(0.8, round(p.get("mp_weight", 0.3) + 0.05, 2)),
        },
        "win_rate<0.30 减少 top_n-2 + 增加 mp_weight+0.05 (精选+多周期增强)"
    )),
    # R2: big_dn 高 → 减少 top_n
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
        },
        "big_dn_rate>0.30 减少 top_n-2 (减少尾部劣质选股)"
    )),
    # R3: 平均收益负 → 减少 top_n + 增加 mp_weight + 强Hunter
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 3),
            "mp_weight": min(0.8, round(p.get("mp_weight", 0.3) + 0.05, 2)),
            "hunter_strong_w": min(0.80, round(p.get("hunter_strong_w", 0.50) + 0.05, 2)),
        },
        "mean_ret<-5% 减少 top_n-3 + 增加 mp_weight+0.05 + 强Hunter+0.05 (聚焦高质量)"
    )),
    # R4: 表现好 → 保持
    ("positive_perf", _cond_positive_perf, lambda p: (
        {},
        "表现良好 保持当前参数"
    )),
    # R5: 样本太少 → 增加 top_n
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 200), lambda p: (
        {
            "top_n": min(30, p.get("top_n", 20) + 3),
        },
        "样本数<200 增加 top_n+3 (增加覆盖率)"
    )),
]


# v4 规则集 (实测验证: 精选15+严过滤有效, top_n=15 + false_signal_max=1 + extreme_count_min=2 + rank_weight=0.8 最优)
# 基线 W20 T+5: mean_ret=-0.0355, win_rate=0.3229 (修复 top_n 限制后)
# 精选15+严过滤改进: mean_ret=-0.0187, win_rate=0.3831 (Δmean=+0.0169, Δwin=+0.0601)
V4_RULES = [
    # R1: 胜率低 → 收紧过滤 (false_signal_max-1, extreme_count_min+1)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "false_signal_max": max(0, p.get("false_signal_max", 2) - 1),
            "extreme_count_min": min(3, p.get("extreme_count_min", 1) + 1),
        },
        "win_rate<0.30 收紧假信号过滤-1 + 极强事件门槛+1 (更严格过滤)"
    )),
    # R2: big_dn 高 → 收紧过滤 + 减少 top_n
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "false_signal_max": max(0, p.get("false_signal_max", 2) - 1),
            "top_n": max(10, p.get("top_n", 20) - 2),
        },
        "big_dn_rate>0.30 收紧假信号过滤-1 + 减少 top_n-2 (减少大跌股)"
    )),
    # R3: 平均收益负 → 收紧过滤 + 减少 top_n + 高rank权重
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "false_signal_max": max(0, p.get("false_signal_max", 2) - 1),
            "extreme_count_min": min(3, p.get("extreme_count_min", 1) + 1),
            "top_n": max(10, p.get("top_n", 20) - 3),
            "rank_weight": min(0.9, round(p.get("rank_weight", 0.7) + 0.05, 2)),
        },
        "mean_ret<-5% 收紧过滤 + 减少 top_n-3 + 高rank权重+0.05 (聚焦高质量)"
    )),
    # R4: 表现好 → 保持
    ("positive_perf", _cond_positive_perf, lambda p: (
        {},
        "表现良好 保持当前参数"
    )),
    # R5: 样本太少 → 放宽过滤 + 增加 top_n
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 200), lambda p: (
        {
            "extreme_count_min": max(1, p.get("extreme_count_min", 1) - 1),
            "top_n": min(30, p.get("top_n", 20) + 3),
        },
        "样本数<200 放宽极强事件门槛-1 + 增加 top_n+3 (增加覆盖率)"
    )),
]


# v8 规则集 (实测验证: 强事件权重方向有效, top_n=10 + strong_event_w=0.65 + smx_slope_filter=-0.3 + factor_rank_w=0.25 最优)
# 基线 W20 T+5: mean_ret=-0.0292, win_rate=0.3688
# 精选10+强事件0.65改进: mean_ret=-0.0104, win_rate=0.4208 (Δmean=+0.0188, Δwin=+0.0521)
V8_RULES = [
    # R1: 胜率低 → 强化强事件权重 + 减少 top_n (实测: 强事件权重 0.65 + top_n=10 有效)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "strong_event_w": min(0.80, round(p.get("strong_event_w", 0.40) + 0.05, 2)),
            "top_n": max(5, p.get("top_n", 20) - 2),
        },
        "win_rate<0.30 强化强事件权重+0.05 + 减少 top_n-2 (聚焦强事件驱动股)"
    )),
    # R2: big_dn 高 → 严SMX过滤 + 强化强事件权重
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "smx_slope_filter": min(0.0, round(p.get("smx_slope_filter", -0.5) + 0.1, 2)),
            "strong_event_w": min(0.80, round(p.get("strong_event_w", 0.40) + 0.05, 2)),
            "top_n": max(5, p.get("top_n", 20) - 2),
        },
        "big_dn_rate>0.30 严SMX过滤+0.1 + 强化强事件权重+0.05 + 减少 top_n-2"
    )),
    # R3: 平均收益负 → 大幅强化强事件权重 + 严SMX过滤 + 减少 top_n
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "strong_event_w": min(0.80, round(p.get("strong_event_w", 0.40) + 0.10, 2)),
            "smx_slope_filter": min(0.0, round(p.get("smx_slope_filter", -0.5) + 0.15, 2)),
            "top_n": max(5, p.get("top_n", 20) - 3),
            "factor_rank_w": max(0.10, round(p.get("factor_rank_w", 0.40) - 0.05, 2)),
        },
        "mean_ret<-5% 大幅强化强事件权重+0.10 + 严SMX过滤+0.15 + 减少 top_n-3 + 降低因子权重-0.05"
    )),
    # R4: 表现好 → 保持
    ("positive_perf", _cond_positive_perf, lambda p: (
        {},
        "表现良好 保持当前参数"
    )),
    # R5: 样本太少 → 放宽SMX过滤 + 增加 top_n
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 200), lambda p: (
        {
            "smx_slope_filter": max(-2.0, round(p.get("smx_slope_filter", -0.5) - 0.2, 2)),
            "top_n": min(30, p.get("top_n", 20) + 3),
        },
        "样本数<200 放宽SMX过滤-0.2 + 增加 top_n+3 (增加覆盖率)"
    )),
]


# v21 规则集 (ACOS 2.1 多物种动态分配)
# 通过市场权重调整 + top_n 精选控制选股质量
V21_RULES = [
    # R1: 胜率低 → 减少 top_n + 提升 reversal_weak_w (强化弱市反转选股)
    ("low_win_rate", _cond_low_win_rate, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
            "reversal_weak_w": min(0.60, round(p.get("reversal_weak_w", 0.30) + 0.05, 2)),
        },
        "win_rate<0.30 减少 top_n-2 + 提升 reversal_weak_w+0.05 (强化弱市反转)"
    )),
    # R2: big_dn 高 → 减少 top_n + 提升 hunter_strong_w (强化强市趋势选股)
    ("high_big_dn", _cond_high_big_dn, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 2),
            "hunter_strong_w": min(0.80, round(p.get("hunter_strong_w", 0.50) + 0.05, 2)),
        },
        "big_dn_rate>0.30 减少 top_n-2 + 提升 hunter_strong_w+0.05 (强化强市趋势)"
    )),
    # R3: 平均收益负 → 大幅减少 top_n + 提升 reversal_weak_w
    ("neg_mean_ret", _cond_neg_mean_ret, lambda p: (
        {
            "top_n": max(10, p.get("top_n", 20) - 3),
            "reversal_weak_w": min(0.60, round(p.get("reversal_weak_w", 0.30) + 0.05, 2)),
            "citizen_neutral_w": min(0.40, round(p.get("citizen_neutral_w", 0.20) + 0.05, 2)),
        },
        "mean_ret<-5% 大幅减少 top_n-3 + 提升 reversal_weak_w+0.05 + citizen_neutral_w+0.05"
    )),
    # R4: 表现好 → 适度放宽 top_n
    ("positive_perf", _cond_positive_perf, lambda p: (
        {
            "top_n": min(30, p.get("top_n", 20) + 2),
        },
        "表现良好 增加 top_n+2 (扩大覆盖率)"
    )),
    # R5: 样本太少 → 增加 top_n
    ("too_few_samples", lambda fb: _cond_too_few_samples(fb, 100), lambda p: (
        {
            "top_n": min(30, p.get("top_n", 20) + 3),
        },
        "样本数<100 增加 top_n+3 (增加覆盖率)"
    )),
]


SPECIES_RULES = {
    "vtype": VTYPE_RULES,
    "range_v11": RANGE_V11_RULES,
    "reversal": REVERSAL_RULES,
    "smart_gated": SMART_GATED_RULES,
    "cross_mp": CROSS_MP_RULES,
    "vanguard": VANGUARD_RULES,
    "v2": V2_RULES,
    "v4": V4_RULES,
    "v8": V8_RULES,
    "v21": V21_RULES,
}


# ============== 优化器 ==============

class SpeciesOptimizer:
    """物种规则驱动优化器"""

    def __init__(self):
        self.evaluator = SpeciesFeedbackEvaluator()

    def _evaluate_feedback(
        self,
        species: str,
        window: int = 20,
        horizon: int = 5,
        reference_date: Optional[date] = None,
    ) -> Optional[Dict]:
        """评估物种的反馈数据"""
        result = self.evaluator.evaluate_species(
            species, windows=[window], horizons=[horizon],
            reference_date=reference_date,
        )
        if "error" in result:
            return None
        window_data = result.get("windows", {}).get(window, {})
        horizon_data = window_data.get("horizons", {}).get(horizon, {})
        if horizon_data.get("n", 0) == 0:
            return None
        # 补充 window/horizon 到 feedback dict
        horizon_data["window"] = window
        horizon_data["horizon"] = horizon
        return horizon_data

    def _apply_rules(
        self,
        species: str,
        feedback: Dict,
        old_params: Dict,
    ) -> Tuple[Dict, List[Dict]]:
        """应用规则集生成新参数

        Returns:
            (new_params, rules_applied)
            new_params: 完整的新参数 dict (含未变更的字段)
            rules_applied: 触发的规则列表 [{rule, field, old, new, reason}]
        """
        rules = SPECIES_RULES.get(species, [])
        new_params = dict(old_params)
        rules_applied = []

        for rule_id, cond_fn, action_fn in rules:
            if not cond_fn(feedback):
                continue
            partial, reason = action_fn(new_params)
            # 钳制到 schema 边界并规范化浮点精度
            partial = clamp_params(species, partial)
            for field, new_val in partial.items():
                old_val = new_params.get(field)
                if old_val == new_val:
                    continue
                rules_applied.append({
                    "rule": rule_id,
                    "field": field,
                    "old": old_val,
                    "new": new_val,
                    "reason": reason,
                })
                new_params[field] = new_val

        return new_params, rules_applied

    def optimize_species(
        self,
        species: str,
        window: int = 20,
        horizon: int = 5,
        reference_date: Optional[date] = None,
        dry_run: bool = False,
        verify: bool = False,
    ) -> Dict:
        """对单个物种执行规则驱动优化

        Args:
            species: 物种 key (vtype / range_v11)
            window: 反馈评估窗口 (默认20日)
            horizon: T+N 评估周期 (默认5日)
            reference_date: 参考日期 (默认最新)
            dry_run: 仅打印不保存
            verify: 优化后是否重新 replay 验证 (耗时)

        Returns:
            优化结果 dict
        """
        if species not in SPECIES_PARAM_SCHEMA:
            return {"error": f"Unknown species: {species}"}

        print(f"\n{'='*80}")
        print(f" 优化物种: {species} (window={window}, horizon={horizon})")
        print(f"{'='*80}")

        # 1. 评估反馈
        print(f"\n[1/4] 评估反馈...")
        feedback = self._evaluate_feedback(species, window, horizon, reference_date)
        if feedback is None:
            print(f"  ✗ 无反馈数据 (物种 {species} 无预测记录或无收益数据)")
            return {"error": "no_feedback"}
        print(f"  n={feedback['n']}, mean_ret={feedback['mean_ret']:+.4f}, "
              f"win_rate={feedback['win_rate']:.4f}, big_dn={feedback['big_dn_rate']:.4f}")

        # 2. 加载当前参数
        print(f"\n[2/4] 加载当前参数...")
        old_params = load_active_params(species)
        print(f"  当前参数: {old_params}")

        # 3. 应用规则
        print(f"\n[3/4] 应用规则...")
        new_params, rules_applied = self._apply_rules(species, feedback, old_params)
        # 钳制到边界
        new_params = clamp_params(species, new_params)

        if not rules_applied:
            print(f"  无规则触发, 参数无需调整")
            return {
                "species": species,
                "feedback": feedback,
                "old_params": old_params,
                "new_params": new_params,
                "rules_applied": [],
                "saved": False,
                "reason": "no_rules_triggered",
            }

        print(f"  触发 {len(rules_applied)} 条规则:")
        for r in rules_applied:
            print(f"    - [{r['rule']}] {r['field']}: {r['old']} → {r['new']}")
            print(f"      原因: {r['reason']}")

        # 4. 保存
        print(f"\n[4/4] 保存...")
        if dry_run:
            print(f"  [dry_run] 不写入参数文件")
            saved_path = None
        else:
            saved_path = save_active_params(species, new_params)
            print(f"  ✓ 已保存激活参数: {saved_path}")

            record_path = save_optimization_record(
                species=species,
                trigger=feedback,
                old_params=old_params,
                new_params=new_params,
                rules_applied=rules_applied,
            )
            print(f"  ✓ 已保存优化记录: {record_path}")

        # 5. 可选验证 (重新 replay)
        verification = None
        if verify and not dry_run:
            print(f"\n[5/5] 验证 (重新 replay)...")
            verification = self._verify_with_replay(species, feedback)

        result = {
            "species": species,
            "feedback": feedback,
            "old_params": old_params,
            "new_params": new_params,
            "rules_applied": rules_applied,
            "saved": not dry_run,
            "saved_path": str(saved_path) if saved_path else None,
            "verification": verification,
        }
        return result

    def optimize_multiple(
        self,
        species_list: List[str],
        window: int = 20,
        horizon: int = 5,
        dry_run: bool = False,
        verify: bool = False,
    ) -> List[Dict]:
        """批量优化多个物种"""
        results = []
        for sp in species_list:
            r = self.optimize_species(sp, window, horizon, dry_run=dry_run, verify=verify)
            results.append(r)
        return results

    def optimize_worst_species(
        self,
        top_n: int = 2,
        window: int = 20,
        horizon: int = 5,
        dry_run: bool = False,
        verify: bool = False,
    ) -> List[Dict]:
        """自动找出表现最差的 N 个物种并优化"""
        print(f"\n{'='*80}")
        print(f" 自动找出表现最差的 {top_n} 个物种 (window={window}, horizon={horizon})")
        print(f"{'='*80}")

        # 评估所有支持优化的物种
        results_all = self.evaluator.evaluate_all_species(
            windows=[window], horizons=[horizon],
        )

        # 过滤出可优化的物种
        candidates = []
        for key, result in results_all.items():
            if key not in SPECIES_PARAM_SCHEMA:
                continue
            if "error" in result:
                continue
            w_data = result.get("windows", {}).get(window, {})
            h_data = w_data.get("horizons", {}).get(horizon, {})
            if h_data.get("n", 0) == 0:
                continue
            candidates.append((key, h_data))

        if not candidates:
            print("  ✗ 无可优化的物种 (无反馈数据)")
            return []

        # 按 mean_ret 升序, 取最差 N 个
        candidates.sort(key=lambda x: x[1].get("mean_ret", 0))
        worst = candidates[:top_n]

        print(f"\n  最差 {top_n} 个物种:")
        for key, stats in worst:
            print(f"    {key}: n={stats['n']}, mean_ret={stats['mean_ret']:+.4f}, "
                  f"win_rate={stats['win_rate']:.4f}, big_dn={stats['big_dn_rate']:.4f}")

        # 优化
        species_list = [k for k, _ in worst]
        return self.optimize_multiple(species_list, window, horizon, dry_run, verify)

    def _verify_with_replay(
        self,
        species: str,
        old_feedback: Dict,
        window: int = 20,
        horizon: int = 5,
    ) -> Optional[Dict]:
        """重新 replay 物种并评估新参数下的反馈

        注意: replay 会覆盖 top20.parquet, 谨慎使用
        """
        try:
            if species == "vtype":
                from sandbox.experiments.vtype_species import (
                    replay_vtype, add_listing_days, save_top20, OUTPUT_PATH,
                )
                # 备份当前 top20
                backup_path = OUTPUT_PATH.parent / f"vtype_top20_backup.parquet"
                if OUTPUT_PATH.exists():
                    import shutil
                    shutil.copy2(str(OUTPUT_PATH), str(backup_path))
                    print(f"  已备份: {backup_path}")

                # 重新 replay
                print(f"  Replay vtype (新参数)...")
                result = replay_vtype()
                if result.is_empty():
                    print(f"  ✗ Replay 无数据")
                    return None
                result = add_listing_days(result)
                save_top20(result)

            elif species == "range_v11":
                from sandbox.experiments.range_v11_species import (
                    replay_range_v11, add_listing_days, save_top20,
                )
                from sandbox.experiments.range_v11_species import OUTPUT_DIR as R_OUTPUT_DIR
                output_path = R_OUTPUT_DIR / "range_v11_top20.parquet"
                backup_path = R_OUTPUT_DIR / "range_v11_top20_backup.parquet"
                if output_path.exists():
                    import shutil
                    shutil.copy2(str(output_path), str(backup_path))
                    print(f"  已备份: {backup_path}")

                print(f"  Replay range_v11 (新参数)...")
                result = replay_range_v11()
                if result.is_empty():
                    print(f"  ✗ Replay 无数据")
                    return None
                result = add_listing_days(result)
                save_top20(result)

            elif species == "reversal":
                from sandbox.experiments.reversal_species import (
                    replay_reversal, add_listing_days, save_top20,
                    OUTPUT_PATH as REV_OUTPUT_PATH,
                )
                backup_path = REV_OUTPUT_PATH.parent / "reversal_top20_backup.parquet"
                if REV_OUTPUT_PATH.exists():
                    import shutil
                    shutil.copy2(str(REV_OUTPUT_PATH), str(backup_path))
                    print(f"  已备份: {backup_path}")

                print(f"  Replay reversal (新参数)...")
                result = replay_reversal()
                if result.is_empty():
                    print(f"  ✗ Replay 无数据")
                    return None
                result = add_listing_days(result)
                save_top20(result, REV_OUTPUT_PATH)

            elif species == "cross_mp":
                from sandbox.experiments.cross_mp_species import (
                    replay_cross_mp, OUTPUT_PATH as CM_OUTPUT_PATH,
                )
                backup_path = CM_OUTPUT_PATH.parent / "cross_mp_top20_backup.parquet"
                if CM_OUTPUT_PATH.exists():
                    import shutil
                    shutil.copy2(str(CM_OUTPUT_PATH), str(backup_path))
                    print(f"  已备份: {backup_path}")

                print(f"  Replay cross_mp (新参数)...")
                result = replay_cross_mp()
                if result.is_empty():
                    print(f"  ✗ Replay 无数据")
                    return None
                # cross_mp replay 已包含 listing_days 和保存

            elif species == "smart_gated":
                from sandbox.experiments.smart_gated_species import (
                    replay_smart_gated, add_listing_days, save_top20,
                    OUTPUT_PATH as SG_OUTPUT_PATH,
                )
                backup_path = SG_OUTPUT_PATH.parent / "smart_gated_top20_backup.parquet"
                if SG_OUTPUT_PATH.exists():
                    import shutil
                    shutil.copy2(str(SG_OUTPUT_PATH), str(backup_path))
                    print(f"  已备份: {backup_path}")

                print(f"  Replay smart_gated (新参数)...")
                result = replay_smart_gated()
                if result.is_empty():
                    print(f"  ✗ Replay 无数据")
                    return None
                result = add_listing_days(result)
                save_top20(result, SG_OUTPUT_PATH)

            elif species == "vanguard":
                # vanguard replay 逻辑复杂 (逐日 predict + 合并), 使用 subprocess
                import subprocess
                from pathlib import Path as _Path
                output_path = _Path("/home/falltree/zt-lab/sandbox/experiments/vanguard_top20.parquet")
                backup_path = output_path.parent / "vanguard_top20_backup.parquet"
                if output_path.exists():
                    import shutil
                    shutil.copy2(str(output_path), str(backup_path))
                    print(f"  已备份: {backup_path}")

                print(f"  Replay vanguard (新参数, subprocess)...")
                full_cmd = ["python3", "trainhub.py", "civilization", "vanguard-replay"]
                result = subprocess.run(
                    full_cmd, cwd="/home/falltree/zt-lab",
                    capture_output=True, text=True, timeout=3600,
                )
                if result.returncode != 0:
                    print(f"  ✗ Replay 失败 (exit {result.returncode})")
                    return None
            else:
                return None

            # 评估新参数下的反馈
            new_feedback = self._evaluate_feedback(species, window, horizon)
            if new_feedback is None:
                return None

            improvement = (new_feedback.get("mean_ret", 0) or 0) - (old_feedback.get("mean_ret", 0) or 0)
            verification = {
                "new_mean_ret": new_feedback.get("mean_ret"),
                "new_win_rate": new_feedback.get("win_rate"),
                "new_big_dn_rate": new_feedback.get("big_dn_rate"),
                "new_n": new_feedback.get("n"),
                "old_mean_ret": old_feedback.get("mean_ret"),
                "old_win_rate": old_feedback.get("win_rate"),
                "improvement": improvement,
                "improved": improvement > 0,
            }
            print(f"  ✓ 验证完成: mean_ret {old_feedback['mean_ret']:+.4f} → {new_feedback['mean_ret']:+.4f} "
                  f"(Δ{improvement:+.4f})")
            return verification

        except Exception as e:
            print(f"  ✗ 验证失败: {e}")
            import traceback
            traceback.print_exc()
            return None


# ============== CLI 入口 ==============

def main():
    import argparse
    parser = argparse.ArgumentParser(description="物种规则驱动优化器")
    parser.add_argument("action", choices=["optimize", "worst", "show"],
                        help="操作: optimize(指定物种) / worst(自动最差) / show(查看参数)")
    parser.add_argument("--species", type=str, default=None,
                        help="物种名 (optimize 必填, 多个用逗号分隔)")
    parser.add_argument("--top-n", type=int, default=2, help="worst 模式下取最差N个")
    parser.add_argument("--window", type=int, default=20, help="评估窗口 (默认20日)")
    parser.add_argument("--horizon", type=int, default=5, help="T+N 周期 (默认5日)")
    parser.add_argument("--dry-run", action="store_true", help="仅打印不保存")
    parser.add_argument("--verify", action="store_true",
                        help="优化后重新 replay 验证 (耗时)")
    args = parser.parse_args()

    opt = SpeciesOptimizer()

    if args.action == "show":
        from sandbox.experiments.species_param_store import print_active_params
        print_active_params(args.species)
        return

    if args.action == "optimize":
        if not args.species:
            print("  ✗ --species 必填 (vtype/range_v11/reversal/smart_gated/cross_mp/vanguard, 多个用逗号)")
            sys.exit(1)
        species_list = [s.strip() for s in args.species.split(",")]
        results = opt.optimize_multiple(
            species_list, args.window, args.horizon,
            dry_run=args.dry_run, verify=args.verify,
        )
    elif args.action == "worst":
        results = opt.optimize_worst_species(
            top_n=args.top_n, window=args.window, horizon=args.horizon,
            dry_run=args.dry_run, verify=args.verify,
        )

    # 汇总
    print(f"\n{'='*80}")
    print(f" 优化汇总")
    print(f"{'='*80}")
    for r in results:
        if "error" in r:
            print(f"  {r.get('species','?')}: ✗ {r['error']}")
            continue
        print(f"  {r['species']}: 触发 {len(r['rules_applied'])} 条规则, "
              f"saved={r['saved']}")
        if r.get("verification"):
            v = r["verification"]
            print(f"    验证: Δmean_ret={v['improvement']:+.4f}, improved={v['improved']}")


if __name__ == "__main__":
    main()
