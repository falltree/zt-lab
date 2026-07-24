"""
ACOS v2 Replay - 进一步优化 + 分析不匹配股票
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

def compute_hunter_top20(cs_df, factor_weights, available_factor_cols, n=20):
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
    top20_df = scored.sort("score", descending=True).head(n)
    return top20_df["symbol"].to_list(), top20_df

# ============================================================
# 分析不匹配股票的因子特征
# ============================================================
print("=" * 80)
print("分析不匹配股票的因子特征")
print("=" * 80)

# 当前最佳权重
best_w = {'ub': 2.0, 'bb': 3.0, 'band_width': 1.0, 'dif': 1.3, 'macd': 1.5, 'rsi1': 1.2, 'k': 1.3, 'j': 1.5, 'cci': 2.5, 'adx': 1.2}

for target_date in ["20260612"]:
    cs_df = cs_cache[target_date]
    our_top20, scored_df = compute_hunter_top20(cs_df, best_w, available_factor_cols[target_date])
    log_top20 = LOG_TOP20[target_date]
    
    only_in_ours = set(our_top20) - set(log_top20)
    only_in_log = set(log_top20) - set(our_top20)
    
    print(f"\n--- {target_date} ---")
    print(f"  Only in ours: {sorted(only_in_ours)}")
    print(f"  Only in log:  {sorted(only_in_log)}")
    
    # 查看这些股票的因子值
    key_factors = ["bb", "ub", "lb", "band_width", "rsi1", "j", "dif", "macd", "cci", "adx", "k"]
    available = [f for f in key_factors if f in cs_df.columns]
    
    for code in sorted(only_in_ours | only_in_log):
        row = cs_df.filter(pl.col("symbol") == code)
        if row.is_empty():
            print(f"  {code}: not found in CS data")
            continue
        source = "OURS" if code in only_in_ours else "LOG"
        vals = {f: row[f][0] for f in available}
        # 获取排名
        score_row = scored_df.filter(pl.col("symbol") == code)
        rank_in_ours = our_top20.index(code) + 1 if code in our_top20 else "N/A"
        score_val = score_row["score"][0] if not score_row.is_empty() else "N/A"
        print(f"  {code} ({source}): rank={rank_in_ours}, score={score_val:.4f}")
        for f in available:
            print(f"    {f}: {vals[f]:.4f}")

# ============================================================
# 更广泛的网格搜索
# ============================================================
print("\n" + "=" * 80)
print("更广泛的网格搜索")
print("=" * 80)

best_match = 0
best_weights = None

# 搜索更多参数
for bb_w in [2.0, 2.5, 3.0, 3.5, 4.0]:
    for ub_w in [1.5, 2.0, 2.5, 3.0]:
        for cci_w in [1.5, 2.0, 2.5, 3.0]:
            for j_w in [1.0, 1.5, 2.0, 2.5]:
                for dif_w in [0.5, 1.0, 1.3, 1.5]:
                    w = {
                        'ub': ub_w, 'bb': bb_w, 'band_width': 1.0,
                        'dif': dif_w, 'macd': 1.5, 'rsi1': 1.2,
                        'k': 1.3, 'j': j_w, 'cci': cci_w, 'adx': 1.2,
                    }
                    
                    total_match = 0
                    for target_date in ["20260611", "20260612"]:
                        top20, _ = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
                        match = len(set(top20) & set(LOG_TOP20[target_date]))
                        total_match += match
                    
                    if total_match > best_match:
                        best_match = total_match
                        best_weights = dict(w)

print(f"Best match: {best_match}/40")
print(f"Best weights: {best_weights}")

for target_date in ["20260611", "20260612"]:
    top20, _ = compute_hunter_top20(cs_cache[target_date], best_weights, available_factor_cols[target_date])
    match = len(set(top20) & set(LOG_TOP20[target_date]))
    print(f"\n  {target_date}: match={match}/20")
    print(f"    Our: {top20}")
    print(f"    Log: {LOG_TOP20[target_date]}")
    only_in_ours = sorted(set(top20) - set(LOG_TOP20[target_date]))
    only_in_log = sorted(set(LOG_TOP20[target_date]) - set(top20))
    print(f"    Only in ours: {only_in_ours}")
    print(f"    Only in log:  {only_in_log}")

# ============================================================
# 尝试去掉band_width因子
# ============================================================
print("\n" + "=" * 80)
print("尝试去掉band_width因子")
print("=" * 80)

for bw in [0.0, 0.5, 1.0]:
    w = dict(best_weights)
    if bw == 0.0:
        w.pop('band_width', None)
    else:
        w['band_width'] = bw
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20, _ = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  band_width={bw}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, total={sum(matches)}/40")

# ============================================================
# 尝试不同macd权重
# ============================================================
print("\n" + "=" * 80)
print("尝试不同macd权重")
print("=" * 80)

for macd_w in [0.5, 1.0, 1.5, 2.0, 2.5]:
    w = dict(best_weights)
    w['macd'] = macd_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20, _ = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  macd={macd_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, total={sum(matches)}/40")

# ============================================================
# 尝试不同rsi1权重
# ============================================================
print("\n" + "=" * 80)
print("尝试不同rsi1权重")
print("=" * 80)

for rsi1_w in [0.5, 1.0, 1.2, 1.5, 2.0]:
    w = dict(best_weights)
    w['rsi1'] = rsi1_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20, _ = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  rsi1={rsi1_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, total={sum(matches)}/40")

# ============================================================
# 尝试不同k权重
# ============================================================
print("\n" + "=" * 80)
print("尝试不同k权重")
print("=" * 80)

for k_w in [0.5, 1.0, 1.3, 1.5, 2.0]:
    w = dict(best_weights)
    w['k'] = k_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20, _ = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  k={k_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, total={sum(matches)}/40")

# ============================================================
# 尝试不同adx权重
# ============================================================
print("\n" + "=" * 80)
print("尝试不同adx权重")
print("=" * 80)

for adx_w in [0.5, 1.0, 1.2, 1.5, 2.0]:
    w = dict(best_weights)
    w['adx'] = adx_w
    
    matches = []
    for target_date in ["20260611", "20260612"]:
        top20, _ = compute_hunter_top20(cs_cache[target_date], w, available_factor_cols[target_date])
        match = len(set(top20) & set(LOG_TOP20[target_date]))
        matches.append(match)
    
    print(f"  adx={adx_w}: 6/11={matches[0]}/20, 6/12={matches[1]}/20, total={sum(matches)}/40")

print("\nDone!")
