"""跨周期物种 (Cross-Period Species) — 生产级 predict/replay 模块

基于 mp_native/06, 07, 09 的纯 polars 函数构建:
  - 4 动量/突破物种 (2026-07-08 重构, 向强势突破倾斜)
  - 64 筛选 combo (Phase 6, 2022-2026 全样本 IC 筛选)
  - 日线 + 60min EOD 协同 (用户核心要求)
  - 物种得分 + 跨物种多样性 Top20

设计目标 (2026-07-08 方向性纠正):
  牛市和震荡市场稳定高收益, 向强势突破倾斜,
  在强势股启动前或最早启动期发现信号.
  (旧版反转策略与 Range V1.1 震荡市场方向重叠, 已废弃)

4 动量/突破物种:
  - SP_TREND_VOLDRY: 趋势缩量蓄势 (日线趋势上升 + 60min成交量萎缩)
  - SP_BREAKOUT_PULLBACK: 突破回撤买点 (日线突破低位 + 60min超卖)
  - SP_TREND_DIP: 趋势回撤买点 (日线趋势上升 + 60min因子超卖)
  - SP_VOL_BREAKOUT: 量能突破 (日线成交量突破 + 60min超卖)

入口函数:
  predict_cross_mp(date_key, n=20) → 单日 Top20
  replay_cross_mp(start_date, end_date, chunk_months=3) → 全量 Replay

trainhub 命令:
  th civilization cross-mp-predict [--date YYYY-MM-DD] [--n 20]
  th civilization cross-mp-replay  [--start-date 2025-01-01] [--end-date 2026-07-03]

输出:
  sandbox/experiments/cross_mp_top20.parquet
  schema: [date, symbol, name, rank, score, species_id, sub_species_id, source,
           is_new, consecutive_days, total_days, norm_score, species_score]

  注: species_id 统一为 SP_CROSS_MP (父物种 ID, 唯一标识)
      sub_species_id 记录子策略来源 (SP_TREND_VOLDRY / SP_BREAKOUT_PULLBACK / SP_TREND_DIP / SP_VOL_BREAKOUT)
      这是元物种设计, 子策略不是独立物种, 不在 species_registry 中单独注册
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
import time
import importlib.util
from pathlib import Path
from datetime import date, timedelta, time as dtime

import polars as pl

from core.path_guard import PathGuard
from engines.universe.symbol_name_map import SymbolNameMap

# ============== 动态导入 mp_native 的纯 polars 函数 ==============
_MP_NATIVE = Path("/home/falltree/zt-lab/sandbox/experiments/mp_native")

_spec6 = importlib.util.spec_from_file_location(
    "phase6_cross_period_combo", str(_MP_NATIVE / "06_cross_period_combo.py")
)
phase6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(phase6)

load_daily_cs = phase6.load_daily_cs
load_min60_eod = phase6.load_min60_eod
add_daily_quantiles = phase6.add_daily_quantiles
add_min60_quantiles = phase6.add_min60_quantiles
daily_state_mask = phase6.daily_state_mask
min60_state_mask = phase6.min60_state_mask
PILOT_FACTORS = phase6.PILOT_FACTORS  # ['rsi1', 'macd', 'k', 'vol', 'cci']

_spec7 = importlib.util.spec_from_file_location(
    "phase7_cross_period_species", str(_MP_NATIVE / "07_cross_period_species.py")
)
phase7 = importlib.util.module_from_spec(_spec7)
_spec7.loader.exec_module(phase7)

select_top20_per_species = phase7.select_top20_per_species
select_final_top20_diverse = phase7.select_final_top20_diverse

# ============== 常量 ==============
PROJECT_ROOT = Path("/home/falltree/zt-lab")
OUTPUT_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "cross_mp_top20.parquet"
SPECIES_DEF_PATH = _MP_NATIVE / "cross_species_definition.parquet"
SOURCE = "cross_mp"
SPECIES_ID = "CIV_CROSS_MP"  # 文明 ID (跨周期文明)
# 注: sub_species_id 字段记录子物种 ID (SP_TREND_VOLDRY 等)

WARMUP_DAYS = 200  # 日线 rolling 120 + 60min rolling 20 + 缓冲
LISTING_WINDOW = 20  # 上榜天数滑动窗口 (与 v4/v8 一致)


# ============== 自动进化参数加载 ==============
# 可调参数 (与 species_param_store.py 的 schema 对应)
SCORE_THRESHOLD = 1e-6  # 得分过滤阈值 (替代硬编码)
TOP_N_CROSS_MP = 20     # 每日输出股票数


def load_params() -> dict:
    """从 species_param_store 加载当前激活参数到模块全局变量

    自动进化系统 (species_optimizer) 通过修改 storage/species_params/active/cross_mp.json
    调整这些参数, 本函数在 predict/replay 入口处调用以同步最新参数.
    """
    global TOP_N_CROSS_MP, SCORE_THRESHOLD, LISTING_WINDOW

    try:
        from sandbox.experiments.species_param_store import load_active_params
        params = load_active_params("cross_mp")
        TOP_N_CROSS_MP = params.get("top_n", TOP_N_CROSS_MP)
        SCORE_THRESHOLD = params.get("score_threshold", SCORE_THRESHOLD)
        LISTING_WINDOW = params.get("listing_window", LISTING_WINDOW)
        return params
    except Exception:
        return {
            "top_n": TOP_N_CROSS_MP,
            "score_threshold": SCORE_THRESHOLD,
            "listing_window": LISTING_WINDOW,
        }


# 模块加载时同步一次参数
load_params()


# ============== 物种映射加载 ==============

def _load_species_event_map() -> pl.DataFrame:
    """加载物种→combo映射 (Phase 7, 64 行, 4 动量/突破物种)"""
    if not SPECIES_DEF_PATH.exists():
        raise FileNotFoundError(
            f"物种定义文件不存在: {SPECIES_DEF_PATH}\n"
            f"请先运行 sandbox/experiments/mp_native/07_cross_period_species.py"
        )
    return pl.read_parquet(str(SPECIES_DEF_PATH))


# ============== 数据加载 ==============

def _load_data_chunk(start_date, end_date, warmup_days=WARMUP_DAYS):
    """加载日线 CS + 60min EOD CS + 收盘价 (含 warmup), 不需要前向收益

    Returns:
        DataFrame [date, symbol, close, d_{factor}, m_{factor},
                   _trend_up, _strong_trend_up, _trend_score, ...]
    """
    daily_cs = load_daily_cs(start_date, end_date, PILOT_FACTORS, warmup_days=warmup_days)
    min60_eod = load_min60_eod(start_date, end_date, PILOT_FACTORS, warmup_days=warmup_days)

    if daily_cs.is_empty() or min60_eod.is_empty():
        return pl.DataFrame()

    df = daily_cs.join(min60_eod, on=["date", "symbol"], how="inner")

    # 额外加载 DXQR/ZLCC 因子 (用于状态信号加分, 不参与物种计算)
    _SIGNAL_FACTORS = ["qd", "sd", "jqd", "jsd", "zl1", "zl2", "zl3", "zl6", "zl12"]
    sig_daily = load_daily_cs(start_date, end_date, _SIGNAL_FACTORS, warmup_days=warmup_days)
    sig_min60 = load_min60_eod(start_date, end_date, _SIGNAL_FACTORS, warmup_days=warmup_days)
    if not sig_daily.is_empty():
        df = df.join(sig_daily, on=["date", "symbol"], how="left")
    if not sig_min60.is_empty():
        df = df.join(sig_min60, on=["date", "symbol"], how="left")

    # 加载收盘价用于多均线趋势检测 (MA135需要较长warmup)
    close_warmup_days = max(warmup_days, 300)  # MA135+3日斜率≈138交易日≈200自然日
    close_warmup_start = start_date - timedelta(days=close_warmup_days)
    raw_daily_dir = PROJECT_ROOT / "storage" / "raw" / "daily"
    files = phase6._list_parquet_files(close_warmup_start, end_date, raw_daily_dir)
    if files:
        closes = pl.read_parquet(files, columns=["symbol", "date", "close"])
        closes = closes.filter((pl.col("date") >= close_warmup_start) & (pl.col("date") <= end_date))
        df = df.join(closes, on=["date", "symbol"], how="left")

    df = df.sort(["symbol", "date"])
    # 添加多均线趋势检测列 (MA5/10/20/30/60/135 趋势得分)
    df = phase7.add_trend_columns(df)
    return df


def _add_quantiles(df: pl.DataFrame) -> pl.DataFrame:
    """为所有试点因子添加日线 + 60min rolling 分位列"""
    for factor in PILOT_FACTORS:
        df = add_daily_quantiles(df, factor)
        df = add_min60_quantiles(df, factor)
    return df


# ============== 物种应用 (核心) ==============

def _apply_species(df: pl.DataFrame, species_event_map: pl.DataFrame) -> pl.DataFrame:
    """应用物种: 生成 mask → 计算得分 → 选 Top20

    Args:
        df: 含 rolling 分位列的 DataFrame
        species_event_map: 物种 → combo 映射

    Returns:
        DataFrame [date, final_rank, species_id, symbol, species_score, norm_score]
    """
    if species_event_map.is_empty():
        return pl.DataFrame()

    # 1. 为所有 combo 生成 mask
    unique_combos = species_event_map.select([
        "event_signature", "factor_a", "factor_b", "state_a", "state_b"
    ]).unique()

    for r in unique_combos.iter_rows(named=True):
        sig = r["event_signature"]
        fa, sa = r["factor_a"], r["state_a"]
        fb, sb = r["factor_b"], r["state_b"]
        mask = daily_state_mask(fa, sa) & min60_state_mask(fb, sb)
        df = df.with_columns(mask.cast(pl.Boolean).alias(f"_mask_{sig}"))

    # 2. 计算每个物种的得分
    species_events = {}
    for r in species_event_map.iter_rows(named=True):
        sp_id = r["species_id"]
        if sp_id not in species_events:
            species_events[sp_id] = {
                "events": [], "total_weight": 0.0,
                "sum_ic": 0.0, "n_events": 0,
            }
        sig = r["event_signature"]
        mask_col = f"_mask_{sig}"
        species_events[sp_id]["events"].append({
            "signature": sig, "mask_col": mask_col,
            "weight": r["weight"], "fused_ic": r["fused_ic"],
        })
        species_events[sp_id]["total_weight"] += r["weight"]
        species_events[sp_id]["sum_ic"] += r["fused_ic"]
        species_events[sp_id]["n_events"] += 1

    all_scores = []
    for sp_id, info in species_events.items():
        avg_ic = info["sum_ic"] / info["n_events"] if info["n_events"] > 0 else 0
        ic_sign = 1.0 if avg_ic > 0 else -1.0
        total_weight = info["total_weight"]
        if total_weight <= 0:
            continue

        valid_events = [ev for ev in info["events"] if ev["mask_col"] in df.columns]
        if not valid_events:
            continue

        trigger_cols = []
        for i, ev in enumerate(valid_events):
            col_name = f"_trig_{sp_id}_{i}"
            df = df.with_columns(
                (pl.col(ev["mask_col"]).cast(pl.Float32) * float(ev["weight"])).alias(col_name)
            )
            trigger_cols.append(col_name)

        score_expr = sum(pl.col(c) for c in trigger_cols) / float(total_weight) * ic_sign

        # 多均线趋势过滤 (2026-07-08 V2, 与 07 脚本同步):
        #   require_strong_trend_up: >=67%均线向上 (强上升趋势, SP_TREND_DIP)
        #   require_trend_up: >50%均线向上 (上升趋势, 排除下跌趋势假信号)
        # 过滤方式: 乘以 boolean (False=0 → 得分归零, 被 >1e-6 过滤排除)
        sp_def = phase7.CROSS_SPECIES_DEFINITIONS.get(sp_id, {})
        if sp_def.get("require_strong_trend_up") and "_strong_trend_up" in df.columns:
            score_expr = score_expr * pl.col("_strong_trend_up").cast(pl.Float32)
        elif sp_def.get("require_trend_up") and "_trend_up" in df.columns:
            score_expr = score_expr * pl.col("_trend_up").cast(pl.Float32)

        df = df.with_columns(score_expr.cast(pl.Float32).alias(f"_score_{sp_id}"))
        df = df.drop(trigger_cols)

        # 注: 选股流程中 species_id 仍为子策略 ID (用于 select_top20_per_species 分组选股)
        #     最终在 _format_output 中统一改为 SP_CROSS_MP, 子策略 ID 移到 sub_species_id
        sp_scores = df.select([
            "date", "symbol",
            pl.col(f"_score_{sp_id}").alias("species_score"),
            pl.lit(sp_id).alias("species_id"),
        ]).filter(pl.col("species_score").abs() > SCORE_THRESHOLD)
        all_scores.append(sp_scores)

    if not all_scores:
        return pl.DataFrame()

    scores_df = pl.concat(all_scores, how="diagonal_relaxed")
    top20_df = select_top20_per_species(scores_df, top_n=TOP_N_CROSS_MP)
    if top20_df.is_empty():
        return pl.DataFrame()

    n_species = top20_df["species_id"].n_unique()
    final_top20 = select_final_top20_diverse(top20_df, n_species=n_species, top_n=TOP_N_CROSS_MP)
    return final_top20


# ============== 上榜天数计算 ==============

def _compute_listing_days(top20_df: pl.DataFrame) -> pl.DataFrame:
    """计算 is_new / consecutive_days / total_days (20日滑动窗口, 与 v4/v8 一致)

    Args:
        top20_df: [date, symbol, ...] 至少含 date 和 symbol 列

    Returns:
        添加 is_new, consecutive_days, total_days 列的 DataFrame
    """
    if top20_df.is_empty():
        return top20_df.with_columns([
            pl.lit(True).alias("is_new"),
            pl.lit(1).cast(pl.Int64).alias("consecutive_days"),
            pl.lit(1).cast(pl.Int64).alias("total_days"),
        ])

    # 所有交易日排序
    all_dates = sorted(top20_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    # 每个日期的 top20 symbol 集合
    top20_by_date = {}
    for row in top20_df.select(["date", "symbol"]).iter_rows(named=True):
        d = row["date"]
        if d not in top20_by_date:
            top20_by_date[d] = set()
        top20_by_date[d].add(row["symbol"])

    # 每个 symbol 的历史在榜日期集合
    symbol_dates = {}
    for d, syms in top20_by_date.items():
        for s in syms:
            if s not in symbol_dates:
                symbol_dates[s] = set()
            symbol_dates[s].add(d)

    # 对每个 (date, symbol) 计算
    result_rows = []
    for d in all_dates:
        cur_symbols = top20_by_date.get(d, set())
        # 滑动窗口: 当前日期及之前 20 个交易日
        d_idx = date_to_idx[d]
        window = all_dates[max(0, d_idx - LISTING_WINDOW + 1): d_idx + 1]

        for s in cur_symbols:
            s_dates = symbol_dates.get(s, set())
            total = sum(1 for wd in window if wd in s_dates)
            consecutive = 0
            for wd in reversed(window):
                if wd in s_dates:
                    consecutive += 1
                else:
                    break
            result_rows.append({
                "date": d, "symbol": s,
                "is_new": total == 1,
                "consecutive_days": consecutive,
                "total_days": total,
            })

    listing_df = pl.DataFrame(result_rows)
    return top20_df.join(listing_df, on=["date", "symbol"], how="left")


# ============== 输出格式化 ==============

def _format_output(final_top20: pl.DataFrame) -> pl.DataFrame:
    """格式化为实验页面兼容 schema

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, sub_species_id, source,
                   is_new, consecutive_days, total_days, species_score]

    注: species_id 统一为 SP_CROSS_MP (父物种 ID, 唯一标识)
        sub_species_id 记录子策略来源 (SP_TREND_VOLDRY 等)
    """
    if final_top20.is_empty():
        return pl.DataFrame()

    name_map = SymbolNameMap.get_name_map()

    result = final_top20.rename({
        "final_rank": "rank",
        "norm_score": "score",  # 用 norm_score 作为显示 score (0-1, 跨物种可比)
    }).with_columns([
        pl.col("symbol").map_elements(
            lambda s: name_map.get(s, ""), return_dtype=pl.Utf8
        ).alias("name"),
        pl.lit(SOURCE).alias("source"),
        # species_id 统一为父物种 ID, 子策略 ID 移到 sub_species_id
        pl.col("species_id").alias("sub_species_id"),
        pl.lit(SPECIES_ID).alias("species_id"),
    ])

    # 计算上榜天数
    result = _compute_listing_days(result)

    # 列顺序
    cols_order = [
        "date", "symbol", "name", "rank", "score", "species_id", "sub_species_id", "source",
        "is_new", "consecutive_days", "total_days", "species_score",
        "dxqr_zlcc_boost", "signal_type",
    ]
    cols = [c for c in cols_order if c in result.columns]
    result = result.select(cols).sort(["date", "rank"])
    return result


# ============== 单日预测 ==============

def predict_cross_mp(date_key: str, n: int = 20,
                     preloaded_df: pl.DataFrame = None,
                     preloaded_species_map: pl.DataFrame = None) -> pl.DataFrame:
    """跨周期物种单日预测

    Args:
        date_key: 8位日期字符串 (如 "20260703")
        n: 返回前N只 (默认20)
        preloaded_df: 预加载的含 rolling 分位的 DataFrame (避免重复计算)
        preloaded_species_map: 预加载的物种映射

    Returns:
        DataFrame [date, symbol, name, rank, score, species_id, source, ...]
    """
    target_dt = date(int(date_key[:4]), int(date_key[4:6]), int(date_key[6:8]))

    # 同步自动进化参数
    load_params()

    # 1. 加载物种映射
    species_map = preloaded_species_map
    if species_map is None:
        species_map = _load_species_event_map()

    # 2. 加载数据 + 计算 rolling 分位
    if preloaded_df is not None:
        df = preloaded_df
    else:
        df = _load_data_chunk(target_dt, target_dt, warmup_days=WARMUP_DAYS)
        if df.is_empty():
            print(f"  ✗ {date_key} 无数据")
            return pl.DataFrame()
        df = _add_quantiles(df)

    # 3. 应用物种 (在整个 df 上, _apply_species 内部按 date 分组选 top20)
    df = df.filter(pl.col("close") > 3)  # 排除垃圾股 (<3元)
    final_top20 = _apply_species(df, species_map)
    if final_top20.is_empty():
        print(f"  ✗ {date_key} 无 Top20 结果")
        return pl.DataFrame()

    # 3.5 DXQR/ZLCC 状态信号加分
    from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
    final_top20 = apply_dxqr_zlcc_signals(final_top20, df, target_dt, "norm_score",
                                          daily_prefix="d_", m60_prefix="m_")

    # 4. 只保留目标日期
    final_top20 = final_top20.filter(pl.col("date") == target_dt)
    if final_top20.is_empty():
        print(f"  ✗ {date_key} 在 Top20 中无记录")
        return pl.DataFrame()

    # 5. 加载历史 (从 OUTPUT_PATH) 用于 is_new/consec/total
    history_df = None
    if OUTPUT_PATH.exists():
        try:
            history_df = pl.read_parquet(str(OUTPUT_PATH))
            history_df = history_df.filter(pl.col("date") < target_dt)
        except Exception:
            history_df = None

    # 6. 合并历史 + 当日, 一起计算上榜天数, 然后过滤到当日
    if history_df is not None and not history_df.is_empty():
        # 合并历史和当前, 重新计算
        # 注: 历史数据可能没有 sub_species_id 列 (旧 schema), 用 coalesce 兼容
        history_cols = ["date", "symbol", "rank", "score", "species_id", "source"]
        if "sub_species_id" in history_df.columns:
            history_cols.append("sub_species_id")
            hist_sel = history_df.select(history_cols)
        else:
            # 旧数据没有 sub_species_id, 用 species_id 兼容 (旧 species_id 即子策略 ID)
            hist_sel = history_df.select(history_cols).with_columns(
                pl.col("species_id").alias("sub_species_id")
            )

        cur_sel = final_top20.rename({"final_rank": "rank", "norm_score": "score"}) \
            .with_columns(pl.lit(SOURCE).alias("source")) \
            .with_columns(pl.col("species_id").alias("sub_species_id")) \
            .select(["date", "symbol", "rank", "score", "species_id", "sub_species_id", "source"])

        combined = pl.concat([hist_sel, cur_sel], how="diagonal_relaxed")
        combined = _compute_listing_days(combined)
        # 过滤到当日
        result = combined.filter(pl.col("date") == target_dt)
        # 重新 join norm_score 和 species_score
        result = result.join(
            final_top20.select(["date", "symbol", "species_score", "norm_score"]),
            on=["date", "symbol"], how="left"
        )
        # 统一 species_id 为父物种 ID (历史数据可能仍是子策略 ID)
        result = result.with_columns(pl.lit(SPECIES_ID).alias("species_id"))
    else:
        result = _format_output(final_top20)

    # 格式化 (添加 name, source, 排序)
    if "name" not in result.columns:
        name_map = SymbolNameMap.get_name_map()
        result = result.with_columns(
            pl.col("symbol").map_elements(
                lambda s: name_map.get(s, ""), return_dtype=pl.Utf8
            ).alias("name")
        )
    if "source" not in result.columns:
        result = result.with_columns(pl.lit(SOURCE).alias("source"))
    if "sub_species_id" not in result.columns:
        # 兜底: 无 sub_species_id 时填充空值
        result = result.with_columns(pl.lit("").alias("sub_species_id"))

    cols_order = [
        "date", "symbol", "name", "rank", "score", "species_id", "sub_species_id", "source",
        "is_new", "consecutive_days", "total_days", "species_score",
    ]
    cols = [c for c in cols_order if c in result.columns]
    result = result.select(cols).sort("rank").head(n)
    return result


# ============== 全量 Replay ==============

def replay_cross_mp(start_date: str = "2025-01-01",
                    end_date: str = "2026-07-03",
                    chunk_months: int = 3) -> pl.DataFrame:
    """跨周期物种全量 Replay

    Args:
        start_date: 起始日期 YYYY-MM-DD
        end_date: 结束日期 YYYY-MM-DD
        chunk_months: 按月分块处理 (控制内存)

    Returns:
        全量 Top20 DataFrame, 同时写入 OUTPUT_PATH
    """
    # 同步自动进化参数
    load_params()
    print(f"  cross_mp 参数: top_n={TOP_N_CROSS_MP}, score_threshold={SCORE_THRESHOLD}, "
          f"listing_window={LISTING_WINDOW}")

    start_dt = date.fromisoformat(start_date)
    end_dt = date.fromisoformat(end_date)

    # 按月分块
    chunks = []
    cur_start = start_dt
    while cur_start <= end_dt:
        cur_year, cur_month = cur_start.year, cur_start.month
        end_month = cur_month + chunk_months - 1
        end_year = cur_year
        while end_month > 12:
            end_month -= 12
            end_year += 1
        if end_month == 12:
            cur_end = date(end_year, 12, 31)
        else:
            cur_end = date(end_year, end_month + 1, 1) - timedelta(days=1)
        if cur_end > end_dt:
            cur_end = end_dt
        chunks.append((cur_start, cur_end))
        cur_start = cur_end + timedelta(days=1)

    print(f"\n[Cross-MP Replay] {start_date} ~ {end_date}, {len(chunks)} chunks")

    species_map = _load_species_event_map()
    print(f"[物种映射] {len(species_map)} 条, {species_map['species_id'].n_unique()} 物种")

    all_top20 = []  # 收集每个 chunk 的 final_top20 (raw, 含 final_rank/species_score/norm_score)

    for i, (cs, ce) in enumerate(chunks, 1):
        t_chunk = time.time()
        print(f"\n[Chunk {i}/{len(chunks)}] {cs} ~ {ce}")

        # 1. 加载该 chunk 数据 (含 warmup)
        print(f"  加载数据 (warmup {WARMUP_DAYS}天)...")
        df = _load_data_chunk(cs, ce, warmup_days=WARMUP_DAYS)
        if df.is_empty():
            print(f"  数据为空, 跳过")
            continue
        print(f"  数据: {len(df)} 行, {df['date'].n_unique()} 交易日")

        # 2. 添加 rolling 分位
        print(f"  添加 rolling 分位...")
        df = _add_quantiles(df)

        # 3. 应用物种 (一次处理整个 chunk)
        print(f"  应用物种 + 选 Top20...")
        df = df.filter(pl.col("close") > 3)  # 排除垃圾股 (<3元)
        chunk_top20 = _apply_species(df, species_map)
        if chunk_top20.is_empty():
            print(f"  无 Top20 结果, 跳过")
            del df
            gc.collect()
            continue

        # 3.5 DXQR/ZLCC 状态信号加分
        from sandbox.experiments.dxqr_zlcc_signals import apply_dxqr_zlcc_signals
        chunk_top20 = apply_dxqr_zlcc_signals(chunk_top20, df, None, "norm_score",
                                              daily_prefix="d_", m60_prefix="m_")

        # 只保留 chunk 内的日期 (排除 warmup 期)
        chunk_top20 = chunk_top20.filter(
            (pl.col("date") >= cs) & (pl.col("date") <= ce)
        )
        print(f"  Top20: {len(chunk_top20)} 行, {chunk_top20['date'].n_unique()} 交易日, "
              f"耗时 {time.time()-t_chunk:.1f}s")

        all_top20.append(chunk_top20)

        del df
        gc.collect()

    if not all_top20:
        print("\n[Replay] 无结果")
        return pl.DataFrame()

    # 4. 合并所有 chunk 的 Top20
    final_top20 = pl.concat(all_top20, how="diagonal_relaxed").sort(["date", "final_rank"])
    print(f"\n[Replay 合并] 总行数: {len(final_top20)}, "
          f"交易日数: {final_top20['date'].n_unique()}")

    # 5. 计算上榜天数 (基于全量 Top20)
    print(f"[计算上榜天数] 滑动窗口 {LISTING_WINDOW} 日...")
    final_top20 = _compute_listing_days(final_top20)

    # 6. 格式化输出
    final_top20 = _format_output_with_listing(final_top20)
    final_top20 = final_top20.sort(["date", "rank"])

    # 7. 保存 (增量合并: 仅替换本次 replay 日期段, 保留其余历史数据)
    PathGuard.ensure_dir(OUTPUT_PATH.parent)
    from sandbox.experiments.top20_store import merge_replay_result
    final_top20 = merge_replay_result(OUTPUT_PATH, final_top20)
    final_top20.write_parquet(str(OUTPUT_PATH))
    print(f"[Replay 保存] {OUTPUT_PATH} ({len(final_top20)} 行, {final_top20['date'].n_unique()} 交易日)")

    # 8. 简要统计
    print(f"\n[统计]")
    print(f"  交易日: {final_top20['date'].n_unique()}")
    print(f"  总行数: {len(final_top20)}")
    print(f"  物种 ID: {final_top20['species_id'].n_unique()} (统一为 SP_CROSS_MP)")
    # 按 sub_species_id 显示子策略分布 (元物种内部融合 4 个子策略)
    if "sub_species_id" in final_top20.columns:
        print(f"  子策略分布:")
        sub_dist = final_top20.group_by("sub_species_id").agg(
            pl.len().alias("n"),
            pl.col("score").mean().alias("avg_score"),
        ).sort("n", descending=True)
        print(sub_dist)
    else:
        sp_dist = final_top20.group_by("species_id").agg(
            pl.len().alias("n"),
            pl.col("score").mean().alias("avg_score"),
        ).sort("n", descending=True)
        print(f"  物种分布:")
        print(sp_dist)

    # 按年统计
    final_top20_yr = final_top20.with_columns(
        pl.col("date").dt.year().alias("year")
    )
    yr_stats = final_top20_yr.group_by("year").agg(
        pl.col("date").n_unique().alias("n_days"),
        pl.len().alias("n_rows"),
    ).sort("year")
    print(f"\n  按年统计:")
    print(yr_stats)

    return final_top20


def _format_output_with_listing(final_top20: pl.DataFrame) -> pl.DataFrame:
    """格式化 (已在 _compute_listing_days 后, 含 is_new/consec/total)

    注: species_id 统一为 SP_CROSS_MP (父物种 ID), 子策略 ID 移到 sub_species_id
    """
    if final_top20.is_empty():
        return pl.DataFrame()

    name_map = SymbolNameMap.get_name_map()

    result = final_top20.rename({
        "final_rank": "rank",
        "norm_score": "score",
    }).with_columns([
        pl.col("symbol").map_elements(
            lambda s: name_map.get(s, ""), return_dtype=pl.Utf8
        ).alias("name"),
        pl.lit(SOURCE).alias("source"),
        # species_id 统一为父物种 ID, 子策略 ID 移到 sub_species_id
        pl.col("species_id").alias("sub_species_id"),
        pl.lit(SPECIES_ID).alias("species_id"),
    ])

    cols_order = [
        "date", "symbol", "name", "rank", "score", "species_id", "sub_species_id", "source",
        "is_new", "consecutive_days", "total_days", "species_score",
        "dxqr_zlcc_boost", "signal_type",
    ]
    cols = [c for c in cols_order if c in result.columns]
    return result.select(cols)


# ============== 测试入口 ==============

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "replay"], default="predict")
    parser.add_argument("--date", type=str, default=None, help="predict 模式: 8位日期")
    parser.add_argument("--start-date", type=str, default="2025-01-01")
    parser.add_argument("--end-date", type=str, default="2026-07-03")
    args = parser.parse_args()

    if args.mode == "predict":
        date_key = args.date or date.today().strftime("%Y%m%d")
        print(f"=== Cross-MP Predict {date_key} ===")
        result = predict_cross_mp(date_key, n=20)
        if not result.is_empty():
            print(f"\n行数: {len(result)}")
            print(result.select(["rank", "symbol", "name", "score", "species_id",
                                  "is_new", "consecutive_days", "total_days"]))
        else:
            print("无结果")
    else:
        print(f"=== Cross-MP Replay {args.start_date} ~ {args.end_date} ===")
        result = replay_cross_mp(args.start_date, args.end_date)
        if not result.is_empty():
            print(f"\n最新交易日 Top20:")
            latest = result.filter(
                pl.col("date") == result["date"].max()
            ).head(20)
            print(latest.select(["rank", "symbol", "name", "score", "species_id",
                                  "is_new", "consecutive_days", "total_days"]))
