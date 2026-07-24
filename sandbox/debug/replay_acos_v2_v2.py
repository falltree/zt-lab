"""
ACOS v2 Replay - 模拟6月11-12日选股
核心问题：Record 0的species_weights全为0.0，但top20仍有明确排序
假设：旧代码在weights全为0时使用等权fallback
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import json
from pathlib import Path
from trainer.civilization.civilization_runtime import CivilizationRuntime

PROJECT_ROOT = Path("/home/falltree/zt-lab")

# Record 0使用的物种及其family（从evolution log推断）
# SP_089: reversal → Guardian
# SP_085: reversal → Guardian  
# SP_088: volume_price → Citizen
# SP_086: volume_price → Citizen
# SP_092: volume_price → Citizen
# SP_098: volume_price → Citizen
# SP_102: volume_price → Citizen
# SP_090: volume_price → Citizen
# SP_091: quality → Guardian (quality映射到Guardian)
# SP_097: volume_price → Citizen

RECORD0_SPECIES = {
    "SP_089": "Guardian",
    "SP_085": "Guardian",
    "SP_088": "Citizen",
    "SP_086": "Citizen",
    "SP_092": "Citizen",
    "SP_098": "Citizen",
    "SP_102": "Citizen",
    "SP_090": "Citizen",
    "SP_091": "Guardian",
    "SP_097": "Citizen",
}

# 从prediction_log获取的原始top20
LOG_TOP20 = {
    "2026-06-11": ['688146', '603124', '688610', '301377', '600378', '688668', '603186', '688456', '002636', '688519', '603663', '300666', '603929', '688498', '688082', '600367', '301217', '003043', '688268', '688056'],
    "2026-06-12": ['301377', '603124', '688146', '002636', '688456', '301217', '688668', '001399', '001331', '603186', '605318', '688082', '688662', '688056', '003043', '600378', '300666', '688507', '688519', '301528'],
}

# ============================================================
# 模拟：使用Record 0的物种 + 等权 + 默认策略权重 + crisis regime
# ============================================================
print("=" * 80)
print("模拟1: Record 0物种 + 等权 + 默认策略权重 + crisis regime")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    date_str_dash = target_date[:4] + "-" + target_date[4:6] + "-" + target_date[6:8]
    log_top20 = LOG_TOP20[date_str_dash]
    
    print(f"\n--- {target_date} ---")
    
    cs_df = CivilizationRuntime._load_latest_cs(target_date)
    if cs_df is None or cs_df.is_empty():
        print("  无CS数据!")
        continue
    
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, target_date)
    if cs_df.is_empty():
        print("  Universe过滤后无数据!")
        continue
    
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, target_date)
    
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]
    
    print(f"  CS数据: {len(cs_df)} 只股票, {len(cs_df.columns)} 列")
    
    # 对每个物种计算评分
    species_scores = {}
    for sid, strategy_type in RECORD0_SPECIES.items():
        factor_weights = dict(CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS.get(strategy_type, {}))
        
        # 使用crisis regime调整
        factor_weights = CivilizationRuntime._adjust_weights_for_regime(
            factor_weights, strategy_type, "crisis"
        )
        
        factor_config = CivilizationRuntime.STRATEGY_FACTOR_MAP.get(strategy_type, {})
        target_factors = factor_config.get("factors", [])
        valid_factors = [f for f in target_factors if f in available_factor_cols]
        
        if not valid_factors:
            print(f"  {sid} ({strategy_type}): 无可用因子!")
            continue
        
        # 计算加权排名评分
        rank_exprs = []
        weights = []
        for f in valid_factors:
            w = factor_weights.get(f, 1.0)
            abs_w = abs(w)
            weights.append(abs_w)
            if w < 0:
                rank_exprs.append(
                    (1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w
                )
            else:
                rank_exprs.append(
                    pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w
                )
        
        total_weight = sum(weights)
        avg_rank = pl.sum_horizontal(rank_exprs) / total_weight
        
        scored = cs_df.select(pl.col("symbol"), avg_rank.alias("score"))
        scores_dict = dict(zip(scored["symbol"].to_list(), scored["score"].to_list()))
        species_scores[sid] = scores_dict
        
        top3 = sorted(scores_dict.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"  {sid} ({strategy_type}): top3={[(c, round(s, 4)) for c, s in top3]}")
    
    # 等权共识选股
    species_weights = {sid: 1.0 / len(species_scores) for sid in species_scores}
    top_n = CivilizationRuntime._select_top_n_independent(
        species_scores, species_weights, n=20, date_str=target_date
    )
    
    our_top20 = [item["code"] for item in top_n]
    match = set(our_top20) & set(log_top20)
    print(f"\n  Our top20:  {our_top20}")
    print(f"  Log top20:  {log_top20}")
    print(f"  Match: {len(match)}/20")
    print(f"  Only in ours: {sorted(set(our_top20) - set(log_top20))}")
    print(f"  Only in log:  {sorted(set(log_top20) - set(our_top20))}")

# ============================================================
# 模拟2：只用Hunter物种 + 默认Hunter权重
# ============================================================
print("\n" + "=" * 80)
print("模拟2: 只用Hunter物种 + 默认Hunter权重 + volatile regime")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    date_str_dash = target_date[:4] + "-" + target_date[4:6] + "-" + target_date[6:8]
    log_top20 = LOG_TOP20[date_str_dash]
    
    print(f"\n--- {target_date} ---")
    
    cs_df = CivilizationRuntime._load_latest_cs(target_date)
    if cs_df is None or cs_df.is_empty():
        continue
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, target_date)
    if cs_df.is_empty():
        continue
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, target_date)
    
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]
    
    # 单物种Hunter
    species_scores = {}
    for sid in ["HUNTER_1"]:  # 虚拟ID
        factor_weights = dict(CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS["Hunter"])
        factor_weights = CivilizationRuntime._adjust_weights_for_regime(
            factor_weights, "Hunter", "volatile"
        )
        
        factor_config = CivilizationRuntime.STRATEGY_FACTOR_MAP["Hunter"]
        target_factors = factor_config["factors"]
        valid_factors = [f for f in target_factors if f in available_factor_cols]
        
        rank_exprs = []
        weights = []
        for f in valid_factors:
            w = factor_weights.get(f, 1.0)
            abs_w = abs(w)
            weights.append(abs_w)
            if w < 0:
                rank_exprs.append(
                    (1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w
                )
            else:
                rank_exprs.append(
                    pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w
                )
        
        total_weight = sum(weights)
        avg_rank = pl.sum_horizontal(rank_exprs) / total_weight
        
        scored = cs_df.select(pl.col("symbol"), avg_rank.alias("score"))
        scores_dict = dict(zip(scored["symbol"].to_list(), scored["score"].to_list()))
        species_scores[sid] = scores_dict
    
    species_weights = {sid: 1.0 for sid in species_scores}
    top_n = CivilizationRuntime._select_top_n_independent(
        species_scores, species_weights, n=20, date_str=target_date
    )
    
    our_top20 = [item["code"] for item in top_n]
    match = set(our_top20) & set(log_top20)
    print(f"  Our top20:  {our_top20}")
    print(f"  Log top20:  {log_top20}")
    print(f"  Match: {len(match)}/20")

# ============================================================
# 模拟3：只用Hunter物种 + 不同regime
# ============================================================
print("\n" + "=" * 80)
print("模拟3: 只用Hunter物种 + 不同regime对比")
print("=" * 80)

for regime in ["neutral", "risk_on", "bull", "volatile", "risk_off", "crisis"]:
    cs_df = CivilizationRuntime._load_latest_cs("20260612")
    if cs_df is None or cs_df.is_empty():
        continue
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, "20260612")
    if cs_df.is_empty():
        continue
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, "20260612")
    
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]
    
    factor_weights = dict(CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS["Hunter"])
    factor_weights = CivilizationRuntime._adjust_weights_for_regime(
        factor_weights, "Hunter", regime
    )
    
    factor_config = CivilizationRuntime.STRATEGY_FACTOR_MAP["Hunter"]
    target_factors = factor_config["factors"]
    valid_factors = [f for f in target_factors if f in available_factor_cols]
    
    rank_exprs = []
    weights = []
    for f in valid_factors:
        w = factor_weights.get(f, 1.0)
        abs_w = abs(w)
        weights.append(abs_w)
        if w < 0:
            rank_exprs.append(
                (1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w
            )
        else:
            rank_exprs.append(
                pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w
            )
    
    total_weight = sum(weights)
    avg_rank = pl.sum_horizontal(rank_exprs) / total_weight
    
    scored = cs_df.select(pl.col("symbol"), avg_rank.alias("score"))
    top20 = scored.sort("score", descending=True).head(20)["symbol"].to_list()
    
    log_top20 = LOG_TOP20["2026-06-12"]
    match = set(top20) & set(log_top20)
    print(f"  {regime:12s}: top5={top20[:5]}, match={len(match)}/20")

# ============================================================
# 模拟4：检查log top20的股票特征
# ============================================================
print("\n" + "=" * 80)
print("模拟4: 6月12日log top20的因子特征")
print("=" * 80)

cs_df = CivilizationRuntime._load_latest_cs("20260612")
if cs_df is not None and not cs_df.is_empty():
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, "20260612")
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, "20260612")
    
    log_top20 = LOG_TOP20["2026-06-12"]
    
    # 显示top20股票的关键因子值
    key_factors = ["bb", "ub", "lb", "band_width", "rsi1", "j", "dif", "macd", "cci", "adx", "vol"]
    available = [f for f in key_factors if f in cs_df.columns]
    
    top20_df = cs_df.filter(pl.col("symbol").is_in(log_top20))
    other_df = cs_df.filter(~pl.col("symbol").is_in(log_top20))
    
    print(f"\n  Log top20 ({len(top20_df)} stocks) vs Others ({len(other_df)} stocks):")
    for f in available:
        top20_mean = top20_df[f].mean()
        other_mean = other_df[f].mean()
        print(f"    {f:12s}: top20={top20_mean:.4f}, others={other_mean:.4f}, diff={top20_mean - other_mean:.4f}")

print("\nDone!")
