"""
ACOS v2 Replay - 精细调参，寻找最佳Hunter权重匹配
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
from pathlib import Path
from trainer.civilization.civilization_runtime import CivilizationRuntime

PROJECT_ROOT = Path("/home/falltree/zt-lab")

LOG_TOP20 = {
    "20260611": ['688146', '603124', '688610', '301377', '600378', '688668', '603186', '688456', '002636', '688519', '603663', '300666', '603929', '688498', '688082', '600367', '301217', '003043', '688268', '688056'],
    "20260612": ['301377', '603124', '688146', '002636', '688456', '301217', '688668', '001399', '001331', '603186', '605318', '688082', '688662', '688056', '003043', '600378', '300666', '688507', '688519', '301528'],
}

def compute_hunter_top20(cs_df, factor_weights, available_factor_cols, n=20):
    """使用指定Hunter因子权重计算top20"""
    # Hunter因子集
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
    top20 = scored.sort("score", descending=True).head(n)["symbol"].to_list()
    return top20

# 加载CS数据
cs_cache = {}
for target_date in ["20260611", "20260612"]:
    cs_df = CivilizationRuntime._load_latest_cs(target_date)
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, target_date)
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, target_date)
    cs_cache[target_date] = cs_df

available_factor_cols = {d: [c for c in cs.columns if c not in {
    "date", "symbol", "name", "close", "open", "high", "low",
    "volume", "amount", "return", "returns",
}] for d, cs in cs_cache.items()}

# ============================================================
# 实验1: 调整bb权重（bb是Hunter最核心的因子）
# ============================================================
print("=" * 80)
print("实验1: 调整bb权重")
print("=" * 80)

base_weights = dict(CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS["Hunter"])
print(f"默认Hunter权重: {base_weights}")

for bb_w in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
    w = dict(base_weights)
    w["bb"] = bb_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20 = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  bb={bb_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, avg={sum(matches)/2:.1f}")

# ============================================================
# 实验2: 调整ub权重
# ============================================================
print("\n" + "=" * 80)
print("实验2: 调整ub权重")
print("=" * 80)

for ub_w in [1.0, 1.5, 2.0, 2.5, 3.0]:
    w = dict(base_weights)
    w["ub"] = ub_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20 = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  ub={ub_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, avg={sum(matches)/2:.1f}")

# ============================================================
# 实验3: 调整j权重
# ============================================================
print("\n" + "=" * 80)
print("实验3: 调整j权重")
print("=" * 80)

for j_w in [1.0, 1.5, 2.0, 2.5, 3.0]:
    w = dict(base_weights)
    w["j"] = j_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20 = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  j={j_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, avg={sum(matches)/2:.1f}")

# ============================================================
# 实验4: 调整cci权重
# ============================================================
print("\n" + "=" * 80)
print("实验4: 调整cci权重")
print("=" * 80)

for cci_w in [1.0, 1.3, 1.5, 2.0, 2.5, 3.0]:
    w = dict(base_weights)
    w["cci"] = cci_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20 = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  cci={cci_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, avg={sum(matches)/2:.1f}")

# ============================================================
# 实验5: 去掉ce_*因子（因为没有critical events数据）
# ============================================================
print("\n" + "=" * 80)
print("实验5: 去掉ce_*因子")
print("=" * 80)

w_no_ce = {k: v for k, v in base_weights.items() if not k.startswith("ce_")}
print(f"去掉ce_*后的权重: {w_no_ce}")

for target_date in ["20260611", "20260612"]:
    top20 = compute_hunter_top20(cs_cache[target_date], w_no_ce, available_factor_cols[target_date])
    match = len(set(top20) & set(LOG_TOP20[target_date]))
    print(f"  {target_date}: match={match}/20")
    print(f"    Our: {top20}")
    print(f"    Log: {LOG_TOP20[target_date]}")

# ============================================================
# 实验6: 只用bb+ub+j+cci（最核心的4个动量因子）
# ============================================================
print("\n" + "=" * 80)
print("实验6: 只用核心动量因子")
print("=" * 80)

for combo_name, combo_weights in [
    ("bb+ub", {"bb": 1.5, "ub": 1.5}),
    ("bb+ub+j", {"bb": 1.5, "ub": 1.5, "j": 1.5}),
    ("bb+ub+j+cci", {"bb": 1.5, "ub": 1.5, "j": 1.5, "cci": 1.3}),
    ("bb+ub+j+cci+dif", {"bb": 1.5, "ub": 1.5, "j": 1.5, "cci": 1.3, "dif": 1.3}),
    ("bb+ub+j+cci+rsi1", {"bb": 1.5, "ub": 1.5, "j": 1.5, "cci": 1.3, "rsi1": 1.2}),
    ("bb+ub+j+cci+adx", {"bb": 1.5, "ub": 1.5, "j": 1.5, "cci": 1.3, "adx": 1.2}),
    ("bb+ub+j+cci+macd", {"bb": 1.5, "ub": 1.5, "j": 1.5, "cci": 1.3, "macd": 1.5}),
]:
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20 = compute_hunter_top20(cs_cache[target_date], combo_weights, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  {combo_name:30s}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, avg={sum(matches)/2:.1f}")

# ============================================================
# 实验7: 网格搜索最优权重组合
# ============================================================
print("\n" + "=" * 80)
print("实验7: 网格搜索最优权重")
print("=" * 80)

best_match = 0
best_weights = None

# 搜索bb和cci的权重
for bb_w in [1.0, 1.5, 2.0, 2.5, 3.0]:
    for cci_w in [1.0, 1.3, 1.5, 2.0, 2.5]:
        for j_w in [1.0, 1.5, 2.0, 2.5]:
            w = dict(base_weights)
            w["bb"] = bb_w
            w["cci"] = cci_w
            w["j"] = j_w
            
            total_match = 0
            for target_date in ["20260611", "20260612"]:
                top20 = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
                match = len(set(top20) & set(LOG_TOP20[target_date]))
                total_match += match
            
            if total_match > best_match:
                best_match = total_match
                best_weights = dict(w)

print(f"  Best: bb={best_weights['bb']}, cci={best_weights['cci']}, j={best_weights['j']}")
print(f"  Total match: {best_match}/40")

# 用最佳权重显示详细结果
for target_date in ["20260611", "20260612"]:
    top20 = compute_hunter_top20(cs_cache[target_date], best_weights, available_factor_cols[target_date])
    match = len(set(top20) & set(LOG_TOP20[target_date]))
    print(f"\n  {target_date}: match={match}/20")
    print(f"    Our: {top20}")
    print(f"    Log: {LOG_TOP20[target_date]}")
    print(f"    Only in ours: {sorted(set(top20) - set(LOG_TOP20[target_date]))}")
    print(f"    Only in log:  {sorted(set(LOG_TOP20[target_date]) - set(top20))}")

# ============================================================
# 实验8: 更广泛的网格搜索
# ============================================================
print("\n" + "=" * 80)
print("实验8: 更广泛的网格搜索（含ub, dif, macd, rsi1, adx）")
print("=" * 80)

best_match2 = best_match
best_weights2 = dict(best_weights)

for bb_w in [1.5, 2.0, 2.5, 3.0]:
    for ub_w in [1.0, 1.5, 2.0]:
        for cci_w in [1.3, 1.5, 2.0, 2.5]:
            for j_w in [1.5, 2.0, 2.5]:
                w = dict(base_weights)
                w["bb"] = bb_w
                w["ub"] = ub_w
                w["cci"] = cci_w
                w["j"] = j_w
                
                total_match = 0
                for target_date in ["20260611", "20260612"]:
                    top20 = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
                    match = len(set(top20) & set(LOG_TOP20[target_date]))
                    total_match += match
                
                if total_match > best_match2:
                    best_match2 = total_match
                    best_weights2 = dict(w)

print(f"  Best: bb={best_weights2['bb']}, ub={best_weights2['ub']}, cci={best_weights2['cci']}, j={best_weights2['j']}")
print(f"  Total match: {best_match2}/40")

for target_date in ["20260611", "20260612"]:
    top20 = compute_hunter_top20(cs_cache[target_date], best_weights2, available_factor_cols[target_date])
    match = len(set(top20) & set(LOG_TOP20[target_date]))
    print(f"\n  {target_date}: match={match}/20")
    print(f"    Our: {top20}")
    print(f"    Log: {LOG_TOP20[target_date]}")
    print(f"    Only in ours: {sorted(set(top20) - set(LOG_TOP20[target_date]))}")
    print(f"    Only in log:  {sorted(set(LOG_TOP20[target_date]) - set(top20))}")

print("\nDone!")
