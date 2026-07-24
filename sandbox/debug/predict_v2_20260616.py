"""
ACOS v2 6月16日预测 - Hunter强势突破选股
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import polars as pl
import json
from pathlib import Path
from collections import Counter
from core.path_guard import PathGuard
from trainer.civilization.civilization_runtime import CivilizationRuntime

PROJECT_ROOT = Path("/home/falltree/zt-lab")
TARGET_DATE = "20260616"

# Hunter强势突破权重
HUNTER_WEIGHTS = {
    'ub': 2.5, 'bb': 2.0, 'band_width': 1.0,
    'dif': 0.5, 'macd': 1.5, 'rsi1': 1.2,
    'k': 1.3, 'j': 2.5, 'cci': 3.0, 'adx': 1.0,
}

# 加载CS数据
print("加载CS数据...")
cs_df = CivilizationRuntime._load_latest_cs(TARGET_DATE)
if cs_df is None or cs_df.is_empty():
    print("无CS数据!")
    sys.exit(1)

cs_df = CivilizationRuntime._filter_by_universe(cs_df, TARGET_DATE)
if cs_df.is_empty():
    print("Universe过滤后无数据!")
    sys.exit(1)

cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, TARGET_DATE)

available_factor_cols = [c for c in cs_df.columns if c not in {
    "date", "symbol", "name", "close", "open", "high", "low",
    "volume", "amount", "return", "returns",
}]

print(f"CS数据: {len(cs_df)} 只股票, {len(cs_df.columns)} 列")

# Hunter因子评分
factor_config = CivilizationRuntime.STRATEGY_FACTOR_MAP["Hunter"]
target_factors = factor_config["factors"]
valid_factors = [f for f in target_factors if f in available_factor_cols]

print(f"可用因子: {valid_factors}")

rank_exprs = []
weights = []
for f in valid_factors:
    w = HUNTER_WEIGHTS.get(f, 1.0)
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
scored = scored.sort("score", descending=True)
top20_df = scored.head(20)

# 加载名称映射
name_map_path = PathGuard.get_meta_path('symbol_name_map.parquet')
name_map = {}
if PathGuard.exists(name_map_path):
    nm = PathGuard.read_parquet(name_map_path)
    name_map = dict(zip(nm['symbol'].to_list(), nm['name'].to_list()))

# 计算上榜天数（从civilization/子目录读取历史）
CIV_DIR = PROJECT_ROOT / "storage" / "predictions" / "civilization"
current_symbols = set(top20_df["symbol"].to_list())

date_dirs = sorted([
    d.name for d in CIV_DIR.iterdir()
    if d.is_dir() and d.name.startswith("20") and len(d.name) == 8 and d.name.isdigit()
    and d.name < TARGET_DATE
], reverse=True)

recent_symbols_list = []
checked = 0
for dd in date_dirs:
    pred_path = CIV_DIR / dd / "top20.parquet"
    if pred_path.exists():
        try:
            prev_df = pl.read_parquet(str(pred_path))
            if "symbol" in prev_df.columns:
                recent_symbols_list.append((dd, set(prev_df["symbol"].to_list())))
        except:
            pass
        checked += 1
        if checked >= 20:
            break

symbol_appear_days = Counter()
symbol_consecutive = {}

for sym in current_symbols:
    total = 0
    for _, syms in recent_symbols_list:
        if sym in syms:
            total += 1
    symbol_appear_days[sym] = total
    
    consecutive = 0
    for _, syms in recent_symbols_list:
        if sym in syms:
            consecutive += 1
        else:
            break
    symbol_consecutive[sym] = consecutive

# 构建输出
top20_records = []
for i, row in enumerate(top20_df.iter_rows(named=True)):
    code = row["symbol"]
    total = symbol_appear_days.get(code, 0)
    consec = symbol_consecutive.get(code, 0)
    is_new = (total == 0)
    
    top20_records.append({
        "symbol": code,
        "name": name_map.get(code, code),
        "score": round(row["score"], 6),
        "rank": i + 1,
        "species_id": "SP_HUNTER",
        "species_name": "强势突破",
        "contributing_species": "SP_HUNTER",
        "consecutive_days": consec + 1,
        "total_days": total + 1,
        "is_new": is_new,
    })

top20_pl = pl.DataFrame(top20_records)

# 保存
pred_dir = CIV_DIR / TARGET_DATE
pred_dir.mkdir(parents=True, exist_ok=True)
output_path = pred_dir / "top20.parquet"
top20_pl.write_parquet(str(output_path))

# 同步到根目录旧格式
root_pred_dir = PROJECT_ROOT / "storage" / "predictions" / TARGET_DATE
root_pred_dir.mkdir(parents=True, exist_ok=True)
root_output_path = root_pred_dir / "top20.parquet"
top20_pl.write_parquet(str(root_output_path))

# 更新latest
latest_path = PROJECT_ROOT / "storage" / "predictions" / "latest" / "top20.parquet"
latest_path.parent.mkdir(parents=True, exist_ok=True)
top20_pl.write_parquet(str(latest_path))

print(f"\nACOS v2 6月16日 Top20（强势突破）:")
for row in top20_records:
    status = "NEW" if row["is_new"] else f"{row['consecutive_days']}/{row['total_days']}"
    print(f"  {row['rank']:2d}. {row['symbol']} {row['name']:8s} score={row['score']:.4f} {status}")

print(f"\n已保存到: {output_path}")
