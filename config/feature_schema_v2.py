"""
Feature Schema Freeze — V2.0
Epoch-0 初始化：冻结所有feature schema，确保训练和生产使用完全相同的feature空间。

此文件定义了V2系统的完整feature schema，任何修改必须通过版本升级。
"""
from datetime import date

FEATURE_VERSION = "v2.0"
FREEZE_DATE = "2026-05-24"

# ================================================================
# Factor Schema (33 factors, 10 groups)
# ================================================================
FACTOR_SCHEMA = {
    "DMI": ["pdi", "mdi", "adx"],
    "DXQR": ["qd", "sd", "zd", "jqd", "jsd", "jzd"],
    "ZLCC": ["zl1", "zl2", "zl3", "zl6", "zl12"],
    "RSI": ["rsi1", "rsi2", "rsi3"],
    "KDJ": ["k", "d", "j"],
    "VOL": ["vol", "mavol5", "mavol35"],
    "ADTM": ["adtm"],
    "BOLL": ["mb", "ub", "lb", "bb", "band_width"],
    "MACD": ["dif", "dea", "macd"],
    "CCI": ["cci"],
}

ALL_FACTORS = []
for _group, _factors in FACTOR_SCHEMA.items():
    ALL_FACTORS.extend(_factors)

# ================================================================
# Event Schema (20 daily events)
# ================================================================
DAILY_EVENT_SCHEMA = [
    "ev_vol_compression_breakout",
    "ev_boll_expansion_return",
    "ev_volume_price_diverge_down",
    "ev_zl_cross_up_single",
    "ev_zl_cross_up_multi",
    "ev_zl_converging",
    "ev_zl_consensus_up",
    "ev_zl_cross_converging",
    "ev_zl_cross_consensus",
    "ev_zl_bullish_regime",
    "ev_zl_activation",
    "ev_zl_solo_breakout",
    "ev_dxqr_bottom_diverge",
    "ev_combo_zl_cross_diverge",
    "ev_combo_zl_converge_diverge",
    "ev_combo_zl_cross_rsi_oversold",
    "ev_combo_zl_converge_rsi",
    "ev_combo_zl_consensus_boll",
    "ev_combo_zl_activation_adx",
    "ev_combo_bottom_div_rsi_bb",
]

# ================================================================
# Intraday Event Schema (24 features)
# ================================================================
INTRADAY_EVENT_SCHEMA = [
    "ev60_macd_golden_count", "ev60_macd_death_count",
    "ev60_macd_hist_last", "ev60_macd_hist_mean", "ev60_macd_hist_trend",
    "ev60_kd_golden_count", "ev60_kd_death_count",
    "ev60_dmi_bullish_bars",
    "ev60_above_upper_band_count", "ev60_below_lower_band_count",
    "ev60_bw_mean", "ev60_bw_last", "ev60_bw_trend",
    "ev60_cci_overbought_bars", "ev60_cci_oversold_bars",
    "ev60_vol_total", "ev60_vol_last", "ev60_vol_std",
    "ev60_vol_surge_count",
    "ev60_strong_trend_bars", "ev60_weak_trend_bars",
    "ev60_rsi_overbought_bars", "ev60_rsi_oversold_bars",
    "ev60_n_bars",
]

# ================================================================
# Intraday State Schema (32 features)
# ================================================================
INTRADAY_STATE_SCHEMA = [
    "st60_bullish_bars", "st60_bullish_ratio",
    "st60_intraday_return", "st60_avg_bar_return", "st60_return_volatility",
    "st60_dif_positive_ratio",
    "st60_avg_bar_range", "st60_max_bar_range", "st60_range_volatility",
    "st60_bw_mean", "st60_bw_last", "st60_bw_delta",
    "st60_vol_total", "st60_vol_avg", "st60_vol_std", "st60_vol_close_strength",
    "st60_amount_total", "st60_amount_close_strength",
    "st60_adx_mean", "st60_adx_last",
    "st60_rsi_mean", "st60_rsi_last", "st60_rsi_delta",
    "st60_cci_mean", "st60_cci_last",
    "st60_n_bars",
    "st60_trend_strength", "st60_volatility_regime",
    "st60_flow_regime", "st60_trend_regime",
    "st60_rsi_regime", "st60_risk_score",
]

# ================================================================
# M60 Aggregation Schema
# ================================================================
M60_STAT_SUFFIXES = ["_mean", "_last", "_max", "_std", "_trend"]
M60_CROSS_SIGNALS = ["m60_k_d_cross", "m60_dif_dea_cross", "m60_pdi_mdi_cross"]

M60_MICROSTRUCTURE_SCHEMA = [
    "m60_micro_range", "m60_micro_close_position",
    "m60_micro_upper_wick", "m60_micro_lower_wick",
    "m60_micro_intraday_return", "m60_micro_direction",
    "m60_micro_close_concentration", "m60_micro_close_volume_ratio",
    "m60_micro_volume_acceleration", "m60_micro_late_volume_strength",
    "m60_late_strength", "m60_late_strength_4bar",
    "m60_afternoon_return_flow", "m60_open_surge_pullback",
    "m60_open_surge_flag", "m60_volatility_compression",
    "m60_trend_persistence", "m60_intraday_reversal",
    "m60_volume_price_divergence", "m60_high_timing",
    "m60_low_timing", "m60_volume_skew",
]

# ================================================================
# Cross-Sectional Schema
# ================================================================
CS_SUFFIXES = ["_rank", "_pctrank", "_zscore", "_decile"]

# ================================================================
# Decay Schema
# ================================================================
DECAY_WINDOWS = [5, 10, 20]

# ================================================================
# Interaction Schema
# ================================================================
INTERACTION_PAIRS = [
    ("vol", "mavol35"),
    ("dif", "dea"),
    ("pdi", "mdi"),
    ("k", "d"),
    ("rsi1", "adx"),
    ("cci", "adx"),
    ("bb", "band_width"),
    ("adtm", "vol"),
]

# ================================================================
# Regime Schema
# ================================================================
REGIME_LABELS = ["regime_trend", "regime_vol", "regime_liquidity"]
REGIME_NAMES_MAP = {
    0: "squeeze",
    1: "strong_trend",
    2: "weak_trend",
    3: "panic",
    4: "momentum",
    5: "reversal",
}

# ================================================================
# Label Schema
# ================================================================
LABEL_SCHEMA = {
    "primary_label": "excess_return_5d",
    "rank_label": "label_rank_bin",
    "return_columns": [
        "future_return_1d", "future_return_5d",
        "future_return_10d", "future_return_20d",
    ],
    "excess_columns": [
        "excess_return_1d", "excess_return_5d",
        "excess_return_10d", "excess_return_20d",
    ],
}

# ================================================================
# Leakage Prevention Rules
# ================================================================
LEAKAGE_RULES = {
    "EOD_ALPHA": True,  # End-of-Day alpha system
    "feature_timestamp": "close",  # Features computed at close
    "label_start": "T+1",  # Labels start from next trading day
    "intraday_aggregation": "full_day",  # Uses all intraday bars (EOD only)
    "forbidden_in_production": LABEL_SCHEMA["return_columns"] + LABEL_SCHEMA["excess_columns"] + [
        "label_rank_bin", "label_rank", "label_rank_pct",
        "sample_weight", "persist_5d", "persist_10d", "persist_20d",
    ],
}

# ================================================================
# Version Metadata
# ================================================================
SCHEMA_METADATA = {
    "feature_version": FEATURE_VERSION,
    "freeze_date": FREEZE_DATE,
    "n_factors": len(ALL_FACTORS),
    "n_daily_events": len(DAILY_EVENT_SCHEMA),
    "n_intraday_events": len(INTRADAY_EVENT_SCHEMA),
    "n_intraday_states": len(INTRADAY_STATE_SCHEMA),
    "n_cs_features": len(ALL_FACTORS) * len(CS_SUFFIXES),
    "n_decay_features": len(ALL_FACTORS) * len(DECAY_WINDOWS),
    "n_interaction_features": len(INTERACTION_PAIRS) * 2,
    "estimated_total": (
        len(ALL_FACTORS)  # raw factors
        + len(ALL_FACTORS) * len(M60_STAT_SUFFIXES) + len(M60_CROSS_SIGNALS) + len(M60_MICROSTRUCTURE_SCHEMA)  # m60
        + len(DAILY_EVENT_SCHEMA)  # daily events
        + len(INTRADAY_EVENT_SCHEMA)  # intraday events
        + len(INTRADAY_STATE_SCHEMA)  # intraday states
        + len(ALL_FACTORS) * len(CS_SUFFIXES)  # cross-sectional
        + len(ALL_FACTORS) * len(DECAY_WINDOWS)  # decay
        + len(INTERACTION_PAIRS) * 2  # interactions
        + 28  # regime
        + 41  # cs_alpha
    ),
}
