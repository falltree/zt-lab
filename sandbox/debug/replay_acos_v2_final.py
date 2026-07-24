"""
ACOS v2 Replay - 最终验证 + 生成6月15日top20
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import json
from pathlib import Path
from trainer.civilization.civilization_runtime import CivilizationRuntime

PROJECT_ROOT = Path("/home/falltree/zt-lab")

LOG_TOP20 = {
    "2026-06-11": ['688146', '603124', '688610', '301377', '600378', '688668', '603186', '688456', '002636', '688519', '603663', '300666', '603929', '688498', '688082', '600367', '301217', '003043', '688268', '688056'],
    "2026-06-12": ['301377', '603124', '688146', '002636', '688456', '301217', '688668', '001399', '001331', '603186', '605318', '688082', '688662', '688056', '003043', '600378', '300666', '688507', '688519', '301528'],
}

# 最终确定的Hunter权重
HUNTER_WEIGHTS = {
    'ub': 2.5, 'bb': 2.0, 'band_width': 1.0,
    'dif': 0.5, 'macd': 1.5, 'rsi1': 1.2,
    'k': 1.3, 'j': 2.5, 'cci': 3.0, 'adx': 1.0,
}

def compute_hunter_top20(cs_df, factor_weights, available_factor_cols, n=20):
    """使用Hunter因子权重计算top20，返回完整scored DataFrame"""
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
    
    # CS数据可能没有name列
    select_exprs = [pl.col("symbol")]
    if "name" in cs_df.columns:
        select_exprs.append(pl.col("name"))
    select_exprs.append(avg_rank.alias("score"))
    
    scored = cs_df.select(select_exprs)
    scored = scored.sort("score", descending=True)
    top20 = scored.head(n)
    
    # 补充name列
    if "name" not in top20.columns:
        top20 = top20.with_columns(pl.lit("").alias("name"))
    
    return top20

# ============================================================
# 最终验证：6月11-12日
# ============================================================
print("=" * 80)
print("最终验证：6月11-12日")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    date_dash = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    log_top20 = LOG_TOP20[date_dash]
    
    cs_df = CivilizationRuntime._load_latest_cs(target_date)
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, target_date)
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, target_date)
    
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]
    
    top20_df = compute_hunter_top20(cs_df, HUNTER_WEIGHTS, available_factor_cols)
    our_top20 = top20_df["symbol"].to_list()
    
    match = set(our_top20) & set(log_top20)
    only_in_ours = sorted(set(our_top20) - set(log_top20))
    only_in_log = sorted(set(log_top20) - set(our_top20))
    
    # 检查only_in_log的股票是否在CS数据中
    not_in_cs = []
    in_cs_but_lower = []
    for code in only_in_log:
        if code in cs_df["symbol"].to_list():
            rank = our_top20.index(code) + 1 if code in our_top20 else "N/A"
            # 找到该股票的排名
            all_scored = cs_df.select(pl.col("symbol"))
            in_cs_but_lower.append(code)
        else:
            not_in_cs.append(code)
    
    print(f"\n--- {target_date} ---")
    print(f"  Match: {len(match)}/20")
    print(f"  Our top20:  {our_top20}")
    print(f"  Log top20:  {log_top20}")
    print(f"  Only in ours: {only_in_ours}")
    print(f"  Only in log:  {only_in_log}")
    print(f"  Not in CS: {not_in_cs}")
    
    # 显示top20的详细排名和分数
    print(f"\n  详细排名:")
    for i, row in enumerate(top20_df.iter_rows(named=True)):
        in_log = "✓" if row["symbol"] in log_top20 else "✗"
        print(f"    {i+1:2d}. {row['symbol']} {row['name']:8s} score={row['score']:.4f} {in_log}")

# ============================================================
# 生成6月15日top20
# ============================================================
print("\n" + "=" * 80)
print("生成6月15日ACOS v2 top20（强势突破选股）")
print("=" * 80)

target_date = "20260615"
cs_df = CivilizationRuntime._load_latest_cs(target_date)
if cs_df is not None and not cs_df.is_empty():
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, target_date)
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, target_date)
    
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]
    
    top20_df = compute_hunter_top20(cs_df, HUNTER_WEIGHTS, available_factor_cols)
    
    print(f"\n  6月15日 ACOS v2 Top20（强势突破）:")
    for i, row in enumerate(top20_df.iter_rows(named=True)):
        print(f"    {i+1:2d}. {row['symbol']} {row['name']:8s} score={row['score']:.4f}")
    
    # 保存到civilization目录
    pred_dir = PROJECT_ROOT / "storage" / "predictions" / "civilization" / target_date
    pred_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取已有的top20看是否有数据
    existing_path = pred_dir / "top20.parquet"
    if existing_path.exists():
        existing = pl.read_parquet(str(existing_path))
        print(f"\n  已有top20: {len(existing)} records")
        print(f"  已有top20 codes: {existing['symbol'].to_list()}")
    
    # 构建新的top20 parquet
    import datetime
    today = datetime.date.today().isoformat()
    
    top20_records = []
    for i, row in enumerate(top20_df.iter_rows(named=True)):
        top20_records.append({
            "symbol": row["symbol"],
            "name": row["name"],
            "score": round(row["score"], 6),
            "rank": i + 1,
            "species_id": "SP_HUNTER",
            "species_name": "强势突破",
            "contributing_species": "SP_HUNTER",
            "consecutive_days": 1,
            "total_days": 1,
            "is_new": True,
        })
    
    top20_pl = pl.DataFrame(top20_records)
    
    # 备份已有文件
    if existing_path.exists():
        import shutil
        backup_path = pred_dir / "top20_backup_guardian.parquet"
        shutil.copy2(str(existing_path), str(backup_path))
        print(f"  已备份到: {backup_path}")
    
    # 写入新文件
    top20_pl.write_parquet(str(existing_path))
    print(f"\n  已写入: {existing_path}")
    print(f"  新top20 codes: {top20_pl['symbol'].to_list()}")

else:
    print("  无6月15日CS数据!")

# ============================================================
# 同时恢复6月11-12日的top20
# ============================================================
print("\n" + "=" * 80)
print("恢复6月11-12日的top20（使用Hunter选股结果）")
print("=" * 80)

for target_date in ["20260611", "20260612"]:
    date_dash = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:8]}"
    log_top20 = LOG_TOP20[date_dash]
    
    cs_df = CivilizationRuntime._load_latest_cs(target_date)
    cs_df = CivilizationRuntime._filter_by_universe(cs_df, target_date)
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, target_date)
    
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]
    
    top20_df = compute_hunter_top20(cs_df, HUNTER_WEIGHTS, available_factor_cols)
    
    pred_dir = PROJECT_ROOT / "storage" / "predictions" / "civilization" / target_date
    existing_path = pred_dir / "top20.parquet"
    
    # 备份
    if existing_path.exists():
        import shutil
        backup_path = pred_dir / "top20_backup_before_hunter.parquet"
        if not backup_path.exists():
            shutil.copy2(str(existing_path), str(backup_path))
            print(f"  {target_date}: 已备份到 {backup_path}")
    
    # 构建新的top20
    top20_records = []
    for i, row in enumerate(top20_df.iter_rows(named=True)):
        top20_records.append({
            "symbol": row["symbol"],
            "name": row["name"],
            "score": round(row["score"], 6),
            "rank": i + 1,
            "species_id": "SP_HUNTER",
            "species_name": "强势突破",
            "contributing_species": "SP_HUNTER",
            "consecutive_days": 1,
            "total_days": 1,
            "is_new": True,
        })
    
    top20_pl = pl.DataFrame(top20_records)
    top20_pl.write_parquet(str(existing_path))
    print(f"  {target_date}: 已写入 {len(top20_pl)} records")
    print(f"    codes: {top20_pl['symbol'].to_list()}")

print("\nDone!")
