"""
ACOS v2 Replay 脚本 - 模拟6月11日、6月12日的选股
目标：验证能否复现prediction_log中的top20
"""
import sys
import json
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
from pathlib import Path

PROJECT_ROOT = Path("/home/falltree/zt-lab")

# ============================================================
# 1. 从prediction_log提取6月11-12日的原始top20
# ============================================================
print("=" * 80)
print("Step 1: 从prediction_log提取6月11-12日的原始top20")
print("=" * 80)

pred_log_path = PROJECT_ROOT / "storage" / "civilization" / "prediction_log.parquet"
pred_log = pl.read_parquet(str(pred_log_path))

# 过滤6月11-12日
for target_date in ["20260611", "20260612"]:
    day_log = pred_log.filter(pl.col("date") == target_date)
    print(f"\n--- {target_date} ---")
    print(f"  总记录数: {len(day_log)}")
    
    if day_log.is_empty():
        print("  无数据!")
        continue
    
    # 显示所有列名
    print(f"  列名: {day_log.columns}")
    
    # Record 0 是engineered物种的选股结果
    record0 = day_log.filter(pl.col("record") == 0) if "record" in day_log.columns else day_log.slice(0, 1)
    if record0.is_empty():
        record0 = day_log.slice(0, 1)
    
    print(f"\n  Record 0 详情:")
    for col in record0.columns:
        val = record0[col][0]
        if col in ("top_n_codes", "species_weights", "strategy_allocation", "niche_signature", "market_regime"):
            print(f"    {col}: {val}")

# ============================================================
# 2. 提取所有record的top_n_codes，看哪条与当前top20文件匹配
# ============================================================
print("\n" + "=" * 80)
print("Step 2: 提取所有record的top_n_codes")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    day_log = pred_log.filter(pl.col("date") == target_date)
    print(f"\n--- {target_date} ---")
    
    for i in range(len(day_log)):
        row = day_log.slice(i, 1)
        record_val = row["record"][0] if "record" in row.columns else i
        top_n = row["top_n_codes"][0] if "top_n_codes" in row.columns else None
        species_w = row["species_weights"][0] if "species_weights" in row.columns else None
        niche_sig = row["niche_signature"][0] if "niche_signature" in row.columns else None
        regime = row["market_regime"][0] if "market_regime" in row.columns else None
        
        # 解析top_n_codes
        if isinstance(top_n, str):
            try:
                codes = json.loads(top_n)
            except:
                codes = top_n
        else:
            codes = top_n
        
        print(f"\n  Record {record_val}:")
        print(f"    niche: {niche_sig}")
        print(f"    regime: {regime}")
        print(f"    species_weights: {species_w}")
        if isinstance(codes, list):
            print(f"    top_n_codes ({len(codes)}): {codes[:5]}...")
        else:
            print(f"    top_n_codes: {str(codes)[:200]}")

# ============================================================
# 3. 读取当前top20文件（已被覆盖的版本）
# ============================================================
print("\n" + "=" * 80)
print("Step 3: 当前top20文件内容（可能已被覆盖）")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    top20_path = PROJECT_ROOT / "storage" / "predictions" / "civilization" / target_date / "top20.parquet"
    if top20_path.exists():
        df = pl.read_parquet(str(top20_path))
        print(f"\n--- {target_date} top20 ({len(df)} records) ---")
        print(df)
    else:
        print(f"\n--- {target_date}: 文件不存在 ---")

# ============================================================
# 4. 从prediction_log的record 0重建6月11-12日的top20
# ============================================================
print("\n" + "=" * 80)
print("Step 4: 从prediction_log重建6月11-12日的top20")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    day_log = pred_log.filter(pl.col("date") == target_date)
    record0 = day_log.filter(pl.col("record") == 0) if "record" in day_log.columns else day_log.slice(0, 1)
    if record0.is_empty():
        record0 = day_log.slice(0, 1)
    
    top_n = record0["top_n_codes"][0]
    if isinstance(top_n, str):
        try:
            codes = json.loads(top_n)
        except:
            codes = top_n
    else:
        codes = top_n
    
    print(f"\n--- {target_date} prediction_log record 0 top20 ---")
    if isinstance(codes, list):
        for i, code in enumerate(codes[:20]):
            print(f"  {i+1}. {code}")

# ============================================================
# 5. 模拟Hunter物种选股
# ============================================================
print("\n" + "=" * 80)
print("Step 5: 模拟Hunter物种选股")
print("=" * 80)

from trainer.civilization.civilization_runtime import CivilizationRuntime

# Hunter物种的因子权重（从species_registry中的SP_016和SP_057）
hunter_species_configs = {
    # SP_016 突破先锋 - factor_weights from registry
    "SP_016": {
        "strategy_type": "Hunter",
        "factor_weights": {"band_width": 1.72, "ub": 1.75, "bb": 0.93, "pdi": 0.49, "adx": 1.1, "cci": -1.39, "j": 1.03},
    },
    # SP_057 突破先锋 - factor_weights from registry
    "SP_057": {
        "strategy_type": "Hunter",
        "factor_weights": {"band_width": 1.84, "ub": 1.07, "bb": 1.12, "pdi": 1.64, "adx": 0.72, "cci": 0.44, "j": 1.46},
    },
}

# 更多Hunter物种（从之前的分析）
additional_hunters = {
    "SP_014": {"strategy_type": "Hunter", "factor_weights": None},  # 使用默认Hunter权重
    "SP_020": {"strategy_type": "Hunter", "factor_weights": None},
    "SP_042": {"strategy_type": "Hunter", "factor_weights": None},
    "SP_046": {"strategy_type": "Hunter", "factor_weights": None},
    "SP_055": {"strategy_type": "Hunter", "factor_weights": None},
    "SP_080": {"strategy_type": "Hunter", "factor_weights": None},
    "SP_084": {"strategy_type": "Hunter", "factor_weights": None},
}

# 合并
all_hunters = {**hunter_species_configs, **additional_hunters}

# 加载CS数据并模拟
for target_date in ["20260611", "20260612"]:
    print(f"\n--- 模拟 {target_date} Hunter选股 ---")
    
    # 加载CS数据
    cs_df = CivilizationRuntime._load_latest_cs(target_date)
    if cs_df is None or cs_df.is_empty():
        print(f"  无CS数据!")
        continue
    
    # Universe过滤
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, target_date)
    if cs_df.is_empty():
        print(f"  Universe过滤后无数据!")
        continue
    
    # 合并临界事件因子
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, target_date)
    
    print(f"  CS数据: {len(cs_df)} 只股票, {len(cs_df.columns)} 列")
    
    # 获取可用因子列
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]
    
    # 对每个Hunter物种计算评分
    species_scores = {}
    for sid, config in all_hunters.items():
        strategy_type = config["strategy_type"]
        custom_weights = config.get("factor_weights")
        
        # 获取因子权重
        if custom_weights:
            factor_weights = dict(custom_weights)
        else:
            factor_weights = dict(CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS.get(strategy_type, {}))
        
        # Regime调整（假设volatile）
        factor_weights = CivilizationRuntime._adjust_weights_for_regime(
            factor_weights, strategy_type, "volatile"
        )
        
        # 获取因子集
        factor_config = CivilizationRuntime.STRATEGY_FACTOR_MAP.get(strategy_type, {})
        target_factors = factor_config.get("factors", [])
        
        # 自定义因子集
        if custom_weights:
            custom_factors = list(custom_weights.keys())
            if custom_factors:
                target_factors = custom_factors
        
        # 过滤可用因子
        valid_factors = [f for f in target_factors if f in available_factor_cols]
        
        if not valid_factors:
            print(f"  {sid}: 无可用因子!")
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
        
        scored = cs_df.select(
            pl.col("symbol"),
            avg_rank.alias("score"),
        )
        
        scores_dict = dict(zip(
            scored["symbol"].to_list(),
            scored["score"].to_list(),
        ))
        species_scores[sid] = scores_dict
        
        # 显示该物种的top5
        top5 = sorted(scores_dict.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"  {sid} top5: {[(c, round(s, 4)) for c, s in top5]}")
    
    # 等权共识选股
    species_weights = {sid: 1.0 / len(species_scores) for sid in species_scores}
    top_n = CivilizationRuntime._select_top_n_independent(
        species_scores, species_weights, n=20, date_str=target_date
    )
    
    our_top20 = [item["code"] for item in top_n]
    
    # 从prediction_log获取原始top20
    day_log = pred_log.filter(pl.col("date") == target_date)
    record0 = day_log.filter(pl.col("record") == 0) if "record" in day_log.columns else day_log.slice(0, 1)
    if record0.is_empty():
        record0 = day_log.slice(0, 1)
    
    top_n_orig = record0["top_n_codes"][0]
    if isinstance(top_n_orig, str):
        try:
            log_top20 = json.loads(top_n_orig)[:20]
        except:
            log_top20 = []
    else:
        log_top20 = list(top_n_orig)[:20] if top_n_orig else []
    
    # 对比
    match = set(our_top20) & set(log_top20)
    print(f"\n  Our top20:  {our_top20}")
    print(f"  Log top20:  {log_top20}")
    print(f"  Match: {len(match)}/20")
    print(f"  Matched: {sorted(match)}")
    print(f"  Only in ours: {sorted(set(our_top20) - set(log_top20))}")
    print(f"  Only in log:  {sorted(set(log_top20) - set(our_top20))}")

# ============================================================
# 6. 尝试只用默认Hunter权重（不使用自定义factor_weights）
# ============================================================
print("\n" + "=" * 80)
print("Step 6: 使用默认Hunter权重选股（所有Hunter物种等权）")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    print(f"\n--- {target_date} 默认Hunter权重 ---")
    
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
    
    # 使用默认Hunter权重，模拟9个物种
    species_scores = {}
    hunter_ids = ["SP_014", "SP_016", "SP_020", "SP_042", "SP_046", "SP_055", "SP_057", "SP_080", "SP_084"]
    
    for sid in hunter_ids:
        factor_weights = dict(CivilizationRuntime.STRATEGY_FACTOR_WEIGHTS["Hunter"])
        factor_weights = CivilizationRuntime._adjust_weights_for_regime(
            factor_weights, "Hunter", "volatile"
        )
        
        factor_config = CivilizationRuntime.STRATEGY_FACTOR_MAP["Hunter"]
        target_factors = factor_config["factors"]
        valid_factors = [f for f in target_factors if f in available_factor_cols]
        
        if not valid_factors:
            continue
        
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
    
    # 等权共识
    species_weights = {sid: 1.0 / len(species_scores) for sid in species_scores}
    top_n = CivilizationRuntime._select_top_n_independent(
        species_scores, species_weights, n=20, date_str=target_date
    )
    
    our_top20 = [item["code"] for item in top_n]
    
    # 从prediction_log获取原始top20
    day_log = pred_log.filter(pl.col("date") == target_date)
    record0 = day_log.filter(pl.col("record") == 0) if "record" in day_log.columns else day_log.slice(0, 1)
    if record0.is_empty():
        record0 = day_log.slice(0, 1)
    
    top_n_orig = record0["top_n_codes"][0]
    if isinstance(top_n_orig, str):
        try:
            log_top20 = json.loads(top_n_orig)[:20]
        except:
            log_top20 = []
    else:
        log_top20 = list(top_n_orig)[:20] if top_n_orig else []
    
    match = set(our_top20) & set(log_top20)
    print(f"  Our top20:  {our_top20}")
    print(f"  Log top20:  {log_top20}")
    print(f"  Match: {len(match)}/20")

# ============================================================
# 7. 尝试不同regime的权重调整
# ============================================================
print("\n" + "=" * 80)
print("Step 7: 尝试不同regime对Hunter权重的影响")
print("=" * 80)

for regime in ["neutral", "risk_on", "bull", "volatile", "risk_off", "crisis"]:
    print(f"\n--- Regime: {regime} ---")
    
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
    
    # 单物种：默认Hunter权重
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
    top5 = scored.sort("score", descending=True).head(5)
    print(f"  Top5: {top5['symbol'].to_list()}")

print("\nDone!")
