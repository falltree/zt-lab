"""Smart-Gated 物种 V6 — Regime-Gated 物种融合 (Meta-Species)

物种定义 (V6 = V1 + bear 严格化):
  根据当日 market regime (bull/sideways/bear/panic) 切换不同的物种组合
  - bull/sideways: 进攻型 cross_mp 为主, vtype/v2/reversal 补充
  - bear: 严格仅用 reversal (宁缺毋滥, 不补充, 0 picks > 劣质 picks)
  - panic: 防守型 reversal 为主, vtype/cross_mp 补充 (捕捉反弹)

V6 配置:
  bull:     primary=['cross_mp']  secondary=['vtype', 'v2', 'reversal']
  sideways: primary=['cross_mp']  secondary=['vtype', 'v2', 'reversal']
  bear:     primary=['reversal']  secondary=[] (严格)
  panic:    primary=['reversal']  secondary=['vtype', 'cross_mp']

Regime 分类方法 (无前视, 仅用历史数据):
  - panic: market_ret_5d < -3% (近5日市场跌幅超3%)
  - bear:  ma20 < ma60 AND market_ret_5d < -1% (均线空头+近5日下跌)
  - bull:  ma20 > ma60 AND market_ret_5d > 0 (均线多头+近5日上涨)
  - sideways: 其他

V6 vs V1 关键改进 (V6 整体 +0.98% vs V1 +0.95%, 但 bear 大幅改善):
  - V1 在 bear regime 用 vtype/cross_mp/v2 补充 reversal 不足 → 引入负向贡献
  - V6 在 bear regime 严格只用 reversal, 不补充 → 0 picks 天数避开劣质补充
  - 改善: Bear regime +0.71% (-0.26% → +0.45%), 2026-07 +0.89% (-1.69% → -0.80%)

V6 vs Reversal 物种本质区别:
  - Reversal 是基础物种: 单一逻辑 (超跌反弹+因子共振), 严格入场, 候选稀疏
  - V6 是 Meta-Species: 不直接选股, 而是根据 regime 切换调用其他物种
  - V6 在 bear regime 完全等于 reversal (严格, 不补充)
  - V6 在 bull/sideways/panic regime 调用 cross_mp/vtype/v2 等其他物种
  - V6 是 "元策略", reversal 是 "子策略"

永久禁用物种 (全 regime 跑输 random):
  v8, v4, vanguard

输出格式 (与 reversal/vtype/cross_mp 一致):
  date, symbol, name, rank, score, species_id, source,
  is_new, consecutive_days, total_days
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from engines.universe.symbol_name_map import SymbolNameMap

PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"

OUTPUT_PATH = OUTPUT_DIR / "smart_gated_top20.parquet"

# ============== 物种配置 V6 ==============

SPECIES_ID = "SP_SMART_GATED_V6"
SOURCE = "smart_gated"

# V6 配置: V1 + bear 严格化 (只用 reversal, 不补充)
SMART_GATED_V6_CONFIG = {
    "bull":     {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"]},
    "sideways": {"primary": ["cross_mp"], "secondary": ["vtype", "v2", "reversal"]},
    "bear":     {"primary": ["reversal"], "secondary": []},  # 严格 bear, 不补充
    "panic":    {"primary": ["reversal"], "secondary": ["vtype", "cross_mp"]},
}

# 永久禁用物种 (全 regime 跑输 random)
DISABLED_SPECIES = {"v8", "v4", "vanguard"}

# 子物种 top20 parquet 文件路径
SPECIES_FILES = {
    "v8":        OUTPUT_DIR / "hunter_v8_top20.parquet",
    "v4":        OUTPUT_DIR / "hunter_v4_top20.parquet",
    "v2":        OUTPUT_DIR / "v2_top20.parquet",
    "vanguard":  OUTPUT_DIR / "vanguard_top20.parquet",
    "vtype":     OUTPUT_DIR / "vtype_top20.parquet",
    "reversal":  OUTPUT_DIR / "reversal_top20.parquet",
    "cross_mp":  OUTPUT_DIR / "cross_mp_top20.parquet",
}

TOP_N = 20
WARMUP_DAYS = 120  # 用于计算 market ma20/ma60/ret_5d

# ============== 自动进化参数加载 ==============

def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量

    自动进化系统 (species_optimizer) 通过修改 storage/species_params/active/smart_gated.json
    调整这些参数, 本函数在 predict/replay 入口处调用以同步最新参数.
    """
    global TOP_N, WARMUP_DAYS

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("smart_gated")
        TOP_N = params.get("top_n", TOP_N)
        WARMUP_DAYS = params.get("warmup_days", WARMUP_DAYS)
        return params
    except Exception:
        return {
            "top_n": TOP_N,
            "warmup_days": WARMUP_DAYS,
        }


# 模块加载时同步一次参数
load_params()

# ============== 工具函数 ==============


def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def load_raw_close(start_date, end_date):
    """加载 raw close (用于计算 market regime)"""
    files = _list_parquet_files(start_date, end_date, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    raw = pl.read_parquet(files, columns=["symbol", "date", "close"])
    raw = raw.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    raw = raw.sort(["symbol", "date"]).unique(subset=["symbol", "date"])
    return raw


def compute_market_features(raw_df):
    """计算 market regime (bull/sideways/bear/panic), 无前视

    基于 market median close + ma20/ma60 + ret_5d:
      - panic: ret_5d < -3%
      - bear:  ma20 < ma60 AND ret_5d < -1%
      - bull:  ma20 > ma60 AND ret_5d > 0
      - sideways: 其他
    """
    daily = raw_df.group_by("date", maintain_order=True).agg(
        pl.col("close").median().alias("market_close"),
    )
    daily = daily.sort("date")
    daily = daily.with_columns([
        pl.col("market_close").rolling_mean(20).alias("market_ma20"),
        pl.col("market_close").rolling_mean(60).alias("market_ma60"),
    ])
    daily = daily.with_columns(
        (pl.col("market_close") / pl.col("market_close").shift(5) - 1.0)
        .cast(pl.Float32).alias("market_ret_5d")
    )

    def _classify(ma20, ma60, ret5d):
        if ma60 is None or ma20 is None or ret5d is None:
            return None
        if isinstance(ret5d, float) and np.isnan(ret5d):
            return None
        if ret5d < -0.03:
            return "panic"
        if ma20 < ma60 and ret5d < -0.01:
            return "bear"
        if ma20 > ma60 and ret5d > 0:
            return "bull"
        return "sideways"

    ma20_arr = daily["market_ma20"].to_list()
    ma60_arr = daily["market_ma60"].to_list()
    ret5d_arr = daily["market_ret_5d"].to_list()
    regime_arr = [_classify(m20, m60, r) for m20, m60, r in zip(ma20_arr, ma60_arr, ret5d_arr)]
    daily = daily.with_columns(pl.Series("regime", regime_arr, dtype=pl.Utf8))
    daily = daily.filter(pl.col("regime").is_not_null())
    return daily.select(["date", "market_close", "market_ma20", "market_ma60",
                          "market_ret_5d", "regime"])


def load_species_top20(species_names=None):
    """加载子物种 top20 parquet, 返回 {name: DataFrame[date, symbol, rank]}"""
    if species_names is None:
        species_names = set(SPECIES_FILES.keys()) - DISABLED_SPECIES

    out = {}
    for name in species_names:
        path = SPECIES_FILES.get(name)
        if path is None or not path.exists():
            continue
        df = pl.read_parquet(str(path))
        cols = df.columns
        if "date" not in cols or "symbol" not in cols or "rank" not in cols:
            continue
        df = df.select(["date", "symbol", "rank"])
        df = df.unique(subset=["date", "symbol"])
        out[name] = df
    return out


def build_smart_gated_picks(species_data, regime_df, config=None):
    """根据 regime 配置构建 smart-gated picks

    Args:
        species_data: {name: DataFrame[date, symbol, rank]}
        regime_df: DataFrame[date, regime]
        config: regime → {primary, secondary} 配置 (默认 V6)

    Returns:
        DataFrame[date, symbol, source, rank, species_id]
    """
    if config is None:
        config = SMART_GATED_V6_CONFIG

    # 建立 date → {species_name: [picks]} 索引
    date_to_species_picks = defaultdict(dict)
    for name, df in species_data.items():
        for (d, group) in df.group_by("date", maintain_order=True):
            d_key = d[0] if isinstance(d, tuple) else d
            picks = group.sort("rank").select(["symbol", "rank"]).to_dicts()
            date_to_species_picks[d_key][name] = picks

    regime_map = {row["date"]: row["regime"]
                   for row in regime_df.select(["date", "regime"]).iter_rows(named=True)}

    smart_picks_rows = []
    n_days = 0
    n_no_picks = 0
    bear_no_picks_days = 0

    for d in sorted(date_to_species_picks.keys()):
        if d not in regime_map:
            continue
        regime = regime_map[d]
        regime_cfg = config.get(regime, config["sideways"])
        primary_species = regime_cfg["primary"]
        secondary_species = regime_cfg["secondary"]
        day_picks = date_to_species_picks[d]

        # 收集候选 picks (primary 全部 + secondary 补充)
        candidate_picks = []
        seen_symbols = set()

        # primary: priority=0
        for sp in primary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] in seen_symbols:
                    continue
                candidate_picks.append((pick["symbol"], sp, pick["rank"], 0))
                seen_symbols.add(pick["symbol"])

        # secondary: priority=1
        for sp in secondary_species:
            if sp not in day_picks:
                continue
            for pick in day_picks[sp]:
                if pick["symbol"] in seen_symbols:
                    continue
                candidate_picks.append((pick["symbol"], sp, pick["rank"], 1))
                seen_symbols.add(pick["symbol"])

        if not candidate_picks:
            n_no_picks += 1
            if regime == "bear":
                bear_no_picks_days += 1
            continue

        # 排序: 先按 priority, 再按 rank
        candidate_picks.sort(key=lambda x: (x[3], x[2]))

        # 截断至 TOP_N
        final_picks = candidate_picks[:TOP_N]
        n_days += 1

        for i, (sym, sp, rank, prio) in enumerate(final_picks):
            smart_picks_rows.append({
                "date": d,
                "symbol": sym,
                "source": sp,  # 实际来源物种 (cross_mp/vtype/v2/reversal)
                "rank": i + 1,
                "primary_priority": prio,
                "species_id": SPECIES_ID,
                "final_score": float(TOP_N - i),  # 评分: rank=1 → 20, rank=20 → 1
            })

    smart_df = pl.DataFrame(smart_picks_rows) if smart_picks_rows else pl.DataFrame()
    if not smart_df.is_empty():
        print(f"    Smart-Gated picks: {len(smart_df):,} 行, {n_days} 天")
        print(f"    无 picks 天数: {n_no_picks} (bear regime 无 picks: {bear_no_picks_days})")
        print(f"    物种分布:")
        sp_counts = smart_df.group_by("source").len().sort("len", descending=True)
        for row in sp_counts.iter_rows(named=True):
            print(f"      {row['source']:<10} {row['len']:>8,} ({row['len']/len(smart_df)*100:.1f}%)")
    return smart_df


def _format_top20(topn_df):
    """格式化输出: 添加 name, species_id, source, 重命名 score, 重排 rank"""
    if topn_df.is_empty():
        return pl.DataFrame()
    name_map = SymbolNameMap.get_name_map()
    topn_df = topn_df.with_columns(
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ''), return_dtype=pl.Utf8).alias("name")
    )
    topn_df = topn_df.with_columns([
        pl.lit(SPECIES_ID).alias("species_id"),
        pl.lit(SOURCE).alias("source_meta"),  # 元物种标识 (source 列保留实际子物种)
    ])
    topn_df = topn_df.rename({"final_score": "score"})
    # source 列保留实际子物种 (cross_mp/vtype/v2/reversal), 用于 web 显示
    # 但增加 source_meta 列标识来自 smart_gated
    topn_df = topn_df.rename({"source_meta": "meta_source"})
    # 排序: score 降序
    topn_df = topn_df.sort(["date", "score"], descending=[False, True])
    topn_df = topn_df.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("date").cast(pl.Int64).alias("rank")
    )
    return topn_df


# ============== 单日预测 ==============

def predict_smart_gated(date_key, n=20):
    """单日 Smart-Gated V6 预测

    Args:
        date_key: YYYYMMDD 或 YYYY-MM-DD
        n: 返回 top n (默认 20)

    Returns:
        DataFrame[date, symbol, name, rank, score, species_id, source, meta_source]
    """
    # 同步自动进化参数
    load_params()
    # 接受 YYYYMMDD 或 YYYY-MM-DD
    clean = date_key.replace("-", "")
    target_dt = date(int(clean[:4]), int(clean[4:6]), int(clean[6:8]))

    # 加载 raw close 用于计算 regime (需要 warmup 120 天计算 ma60)
    raw_start = target_dt - timedelta(days=WARMUP_DAYS * 2)
    raw_end = target_dt
    raw = load_raw_close(raw_start, raw_end)
    if raw.is_empty():
        print(f"  无 raw close 数据: {raw_start} ~ {raw_end}")
        return None
    regime_df = compute_market_features(raw)
    regime_today = regime_df.filter(pl.col("date") == target_dt)
    if regime_today.is_empty():
        print(f"  {target_dt} 无法计算 regime (可能 ma60 未就绪)")
        return None

    regime = regime_today["regime"][0]
    print(f"  {target_dt} regime = {regime}")

    # 加载子物种 top20
    species_data = load_species_top20()
    if not species_data:
        print(f"  无子物种数据")
        return None

    # 过滤到目标日
    species_data_at_date = {}
    for name, df in species_data.items():
        df_d = df.filter(pl.col("date") == target_dt)
        if not df_d.is_empty():
            species_data_at_date[name] = df_d

    if not species_data_at_date:
        print(f"  {target_dt} 无任何子物种 picks")
        return None

    # 构建当日 picks
    smart_df = build_smart_gated_picks(species_data_at_date, regime_df)
    if smart_df.is_empty():
        print(f"  {target_dt} (regime={regime}) 无 picks (可能 bear regime 且 reversal 无候选)")
        return None

    del raw, regime_df, species_data
    gc.collect()

    result = _format_top20(smart_df)
    if n > 0 and len(result) > n:
        result = result.head(n)
    return result


# ============== 全量 Replay ==============

def replay_smart_gated(start_date=None, end_date=None):
    """全量 Smart-Gated V6 Replay

    Args:
        start_date: YYYY-MM-DD (默认 2022-01-01)
        end_date:   YYYY-MM-DD (默认 today)

    Returns:
        DataFrame[date, symbol, name, rank, score, species_id, source, meta_source]
    """
    # 同步自动进化参数
    load_params()
    print(f"  smart_gated 参数: top_n={TOP_N}, warmup_days={WARMUP_DAYS}")
    print(f"\n[Smart-Gated V6 Replay]")
    scan_start = date.fromisoformat(start_date) if start_date else date(2022, 1, 1)
    scan_end = date.fromisoformat(end_date) if end_date else date.today()
    print(f"  范围: {scan_start} ~ {scan_end}")

    # Step 1: 加载子物种 top20 (replay 整个时间范围)
    print(f"\n[Step 1] 加载子物种 top20 ...")
    species_data = load_species_top20()
    if not species_data:
        print(f"  无子物种数据")
        return pl.DataFrame()
    for name, df in species_data.items():
        # 过滤到目标范围
        df = df.filter((pl.col("date") >= scan_start) & (pl.col("date") <= scan_end))
        species_data[name] = df
        if not df.is_empty():
            print(f"  ✓ {name}: {len(df):,} 行, {df['date'].n_unique()} 天")

    # Step 2: 加载 raw close 用于计算 regime
    print(f"\n[Step 2] 加载 raw close + 计算 market regime ...")
    raw_start = scan_start - timedelta(days=WARMUP_DAYS * 2)
    raw_end = scan_end
    raw = load_raw_close(raw_start, raw_end)
    if raw.is_empty():
        print(f"  无 raw close 数据")
        return pl.DataFrame()
    regime_df = compute_market_features(raw)
    regime_df = regime_df.filter((pl.col("date") >= scan_start) & (pl.col("date") <= scan_end))
    print(f"  regime 分布:")
    regime_counts = regime_df.group_by("regime").len().sort("len", descending=True)
    for row in regime_counts.iter_rows(named=True):
        print(f"    {row['regime']:<10} {row['len']:>6} 天 ({row['len']/len(regime_df)*100:.1f}%)")

    del raw
    gc.collect()

    # Step 3: 构建 smart-gated picks
    print(f"\n[Step 3] 构建 Smart-Gated V6 picks ...")
    smart_df = build_smart_gated_picks(species_data, regime_df)
    if smart_df.is_empty():
        print(f"  无 picks")
        return pl.DataFrame()

    # Step 4: 格式化
    print(f"\n[Step 4] 格式化输出 ...")
    result = _format_top20(smart_df)
    return result


# ============== 上榜天数 ==============

def add_listing_days(df):
    """计算 is_new / consecutive_days / total_days (与 reversal/vtype 一致)"""
    if df.is_empty():
        return df
    top20 = df.filter(pl.col("rank") <= 20).select(["date", "symbol"])
    history = defaultdict(set)
    trading_dates = set()
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        history[sym].add(dk)
        trading_dates.add(dk)
    sorted_dates = sorted(trading_dates)

    is_new_map = {}
    consecutive_map = {}
    total_map = {}
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        hist = history.get(sym, {dk})
        recent = [x for x in sorted_dates if x <= dk][-20:]
        total = sum(1 for x in recent if x in hist)
        consecutive = 0
        for x in reversed(recent):
            if x in hist:
                consecutive += 1
            else:
                break
        key = (sym, d)
        is_new_map[key] = total == 1
        consecutive_map[key] = consecutive
        total_map[key] = total

    keys = list(is_new_map.keys())
    listing_df = pl.DataFrame({
        "symbol": [k[0] for k in keys],
        "date": [k[1] for k in keys],
        "is_new": [is_new_map[k] for k in keys],
        "consecutive_days": [consecutive_map[k] for k in keys],
        "total_days": [total_map[k] for k in keys],
    })
    for col in ("is_new", "consecutive_days", "total_days"):
        if col in df.columns:
            df = df.drop(col)
    df = df.join(listing_df, on=["symbol", "date"], how="left")
    df = df.with_columns([
        pl.col("is_new").fill_null(False),
        pl.col("consecutive_days").fill_null(0),
        pl.col("total_days").fill_null(0),
    ])
    return df


def save_top20(topn_df, output_path=None):
    if output_path is None:
        output_path = OUTPUT_PATH
    topn_df.write_parquet(str(output_path))
    print(f"  已保存: {output_path}")
    print(f"    行数: {len(topn_df):,}")
    print(f"    日期范围: {topn_df['date'].min()} ~ {topn_df['date'].max()}")
    print(f"    日期数: {topn_df['date'].n_unique()}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        date_key = sys.argv[1].replace("-", "")
        print(f"测试 predict_smart_gated({date_key})...")
        result = predict_smart_gated(date_key, n=20)
        if result is not None:
            print(result)
        else:
            print("无输出")
