"""data_loader - Streamlit数据加载器（系统代码零依赖版）

设计原则:
  - 零系统代码依赖: 不import任何core/engines/trainer模块
  - 只依赖polars + 标准库 + streamlit
  - 所有路径基于项目根目录硬编码，与storage/目录结构一致
  - 只要storage/下有标准parquet文件，页面就能正常显示
  - 系统代码修改不会影响web页面
"""
import json
import os
import time
from datetime import date, datetime, timedelta
from typing import Optional

# 模块级缓存: path -> (mtime, DataFrame) 避免重复读取大parquet文件
_PARQUET_CACHE: dict = {}
# 上榜天数补齐缓存: path -> (mtime, DataFrame) 已补齐 is_new/consecutive_days/total_days
_LISTING_CACHE: dict = {}

import polars as pl


# ===================================================================
# 路径常量 — 与storage/目录结构一致，不依赖PathGuard
# ===================================================================
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
_STORAGE = os.path.join(_PROJECT_ROOT, "storage")
_SANDBOX = os.path.join(_PROJECT_ROOT, "sandbox")

# 路径映射: 与PathGuard完全一致，但零依赖
PATHS = {
    "cs_daily": os.path.join(_STORAGE, "cs", "daily"),
    "cs_min60": os.path.join(_STORAGE, "cs", "min60"),
    "predictions": os.path.join(_STORAGE, "predictions"),
    "meta": os.path.join(_STORAGE, "meta"),
    "species": os.path.join(_STORAGE, "species"),
    "genome": os.path.join(_STORAGE, "genome"),
    "embryo": os.path.join(_STORAGE, "embryo"),
    "niche": os.path.join(_STORAGE, "niche"),
    "civilization": os.path.join(_STORAGE, "civilization"),
    "reality": os.path.join(_STORAGE, "reality"),
    "events_single": os.path.join(_STORAGE, "events", "single"),
    "events_combo": os.path.join(_STORAGE, "events", "combo"),
    "market_state": os.path.join(_STORAGE, "market_state", "daily"),
    "raw_daily": "/home/falltree/tdxraw/daily",
    "vanguard_top20": os.path.join(_SANDBOX, "experiments", "vanguard_top20.parquet"),
    "v4_top20": os.path.join(_SANDBOX, "experiments", "hunter_v4_top20.parquet"),
    "v8_top20": os.path.join(_SANDBOX, "experiments", "hunter_v8_top20.parquet"),
    "range_v11_top20": os.path.join(_SANDBOX, "experiments", "range_v11_top20.parquet"),
    "cross_mp_top20": os.path.join(_SANDBOX, "experiments", "cross_mp_top20.parquet"),
    "reversal_top20": os.path.join(_SANDBOX, "experiments", "reversal_top20.parquet"),
    "vtype_top20": os.path.join(_SANDBOX, "experiments", "vtype_top20.parquet"),
    "v21_top20": os.path.join(_SANDBOX, "experiments", "acos21_mp_top20.parquet"),
    "v2_top20": os.path.join(_SANDBOX, "experiments", "v2_top20.parquet"),
    "acos21_mp_top20": os.path.join(_SANDBOX, "experiments", "acos21_mp_top20.parquet"),
    "acos21_mp_wf_top20": os.path.join(_SANDBOX, "experiments", "acos21_mp_wf_top20.parquet"),
    "pattern_advisor": os.path.join(_STORAGE, "predictions", "pattern_advisor"),
}


def _safe_read_parquet(path: str) -> Optional[pl.DataFrame]:
    """安全读取parquet文件，任何异常返回None"""
    if not os.path.exists(path):
        return None
    try:
        return pl.read_parquet(path)
    except Exception:
        return None


def _cached_read_parquet(path: str) -> Optional[pl.DataFrame]:
    """带缓存的parquet读取 — 基于文件mtime失效, 避免重复读取大文件

    切换日期时只需读取一次parquet, 后续从内存缓存过滤
    """
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    cached = _PARQUET_CACHE.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        df = pl.read_parquet(path)
        _PARQUET_CACHE[path] = (mtime, df)
        return df
    except Exception:
        return None


# ===================================================================
# Top20 预测数据
# ===================================================================

def _ensure_listing_days(path: str, all_df: pl.DataFrame) -> pl.DataFrame:
    """为缺少上榜天数字段的 top20 数据自动补齐 is_new/consecutive_days/total_days

    设计: 固化到页面层, 所有文明选股统一根据全量 replay 数据自动计算上榜天数,
    不依赖各物种生成时是否写入. 逻辑与物种的 add_listing_days 一致:
      consecutive_days = 截至当日连续进入 top20 的天数
      total_days       = 近20个交易日总上榜天数
      is_new           = total_days == 1 (首次上榜)

    带 mtime 缓存, 避免重复计算大文件.
    """
    try:
        mtime = os.path.getmtime(path)
        cached = _LISTING_CACHE.get(path)
        if cached and cached[0] == mtime:
            listed = cached[1]
            # 列可能因外部新数据变化, 但同 mtime 视为一致
            if listed is not None and {"is_new", "consecutive_days", "total_days"}.issubset(listed.columns):
                return listed
    except Exception:
        mtime = None

    if "symbol" not in all_df.columns or "date" not in all_df.columns:
        return all_df

    # 以 rank<=20 的数据为上榜统计基础 (与物种 add_listing_days 一致)
    if "rank" in all_df.columns:
        hist_df = all_df.filter(pl.col("rank") <= 20).select(["date", "symbol"])
    else:
        hist_df = all_df.select(["date", "symbol"])
    if hist_df.is_empty():
        return all_df

    all_rows = list(hist_df.iter_rows(named=True))

    # 逐股票构建上榜日期集合
    from collections import defaultdict
    history = defaultdict(set)
    trading_dates = set()
    for r in all_rows:
        sym = r["symbol"]
        d = r["date"]
        dk = str(d).replace("-", "")[:8] if not hasattr(d, "isoformat") else d.strftime("%Y%m%d")
        history[sym].add(dk)
        trading_dates.add(dk)
    sorted_dates = sorted(trading_dates)

    is_new_map = {}
    consecutive_map = {}
    total_map = {}
    for r in all_rows:
        sym = r["symbol"]
        d = r["date"]
        dk = str(d).replace("-", "")[:8] if not hasattr(d, "isoformat") else d.strftime("%Y%m%d")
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
        is_new_map[key] = (total == 1)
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
        if col in all_df.columns:
            all_df = all_df.drop(col)
    all_df = all_df.join(listing_df, on=["symbol", "date"], how="left")
    all_df = all_df.with_columns([
        pl.col("is_new").fill_null(False),
        pl.col("consecutive_days").fill_null(0),
        pl.col("total_days").fill_null(0),
    ])

    if mtime is not None:
        _LISTING_CACHE[path] = (mtime, all_df)
    return all_df


# 交易日集合缓存: cs_daily 变更签名 -> 交易日集合 (避免每次 rerun 重扫 154 个 CS 文件)
_TRADING_DAYS_CACHE: dict = {}


def _cs_daily_signature(cs_base: str) -> tuple:
    """cs_daily 目录签名: (parquet 文件数, 最新 mtime), 用于交易日缓存失效"""
    count = 0
    max_mtime = 0.0
    for root, _dirs, files in os.walk(cs_base):
        for fn in files:
            if fn.endswith(".parquet"):
                count += 1
                try:
                    m = os.path.getmtime(os.path.join(root, fn))
                    if m > max_mtime:
                        max_mtime = m
                except OSError:
                    pass
    return count, max_mtime


def _load_trading_days() -> set[str]:
    """从CS daily数据加载所有交易日 (按目录签名缓存, 数据变更自动失效)"""
    cs_base = PATHS["cs_daily"]
    if not os.path.exists(cs_base) or not os.path.isdir(cs_base):
        return set()

    sig = _cs_daily_signature(cs_base)
    cached = _TRADING_DAYS_CACHE.get(sig)
    if cached is not None:
        return cached

    trading_days = set()
    year_dirs = sorted([d for d in os.listdir(cs_base) if d.startswith("year=")])
    # 扫描全部年份，确保历史top20数据在日历上可见
    for yd in year_dirs:
        year_path = os.path.join(cs_base, yd)
        if not os.path.isdir(year_path):
            continue
        for md in os.listdir(year_path):
            if not md.startswith("month="):
                continue
            month_path = os.path.join(year_path, md)
            if not os.path.isdir(month_path):
                continue
            for f in os.listdir(month_path):
                if f.endswith(".parquet"):
                    try:
                        df = pl.read_parquet(os.path.join(month_path, f), columns=["date"])
                        for d in df["date"].unique().to_list():
                            trading_days.add(str(d)[:10])
                    except Exception:
                        pass
    _TRADING_DAYS_CACHE.clear()
    _TRADING_DAYS_CACHE[sig] = trading_days
    return trading_days


def load_trading_days_from_cs() -> set[str]:
    """公开接口：从CS daily数据加载所有交易日"""
    return _load_trading_days()


def load_available_dates(source: str = "civilization") -> list[str]:
    """加载所有有预测数据的日期列表（降序）

    Args:
        source: "civilization" / "acos21" / "vanguard" / "v4" / "v8"，决定从哪个子目录读取
    """
    dates = set()
    pred_base = PATHS["predictions"]

    # 单文件 parquet 数据源（vanguard / v4 / v8 / range_v11 / vtype / v21 / v2），按日期过滤
    single_file_sources = {
        "vanguard": PATHS["vanguard_top20"],
        "v4": PATHS["v4_top20"],
        "v8": PATHS["v8_top20"],
        "cross_mp": PATHS["cross_mp_top20"],
        "reversal": PATHS["reversal_top20"],
        "range_v11": PATHS["range_v11_top20"],
        "vtype": PATHS["vtype_top20"],
        "v21": PATHS["v21_top20"],
        "v2": PATHS["v2_top20"],
    }
    if source in single_file_sources:
        path = single_file_sources[source]
        if os.path.exists(path):
            try:
                df = _cached_read_parquet(path)
                if df is not None:
                    for d in df["date"].unique().to_list():
                        ds = str(d)[:10]
                        if "-" in ds:
                            dates.add(ds)
            except Exception:
                pass
        return sorted(dates, reverse=True)

    # 按source确定子目录
    if source == "acos21":
        sub_dir = os.path.join(pred_base, "acos21")
    else:
        sub_dir = os.path.join(pred_base, "civilization")

    # 1. 从子目录的YYYYMMDD/top20.parquet获取
    if os.path.exists(sub_dir):
        for entry in os.listdir(sub_dir):
            entry_path = os.path.join(sub_dir, entry)
            if os.path.isdir(entry_path):
                if len(entry) == 8 and entry.isdigit():
                    top20_path = os.path.join(entry_path, "top20.parquet")
                    if os.path.isfile(top20_path):
                        dates.add(f"{entry[:4]}-{entry[4:6]}-{entry[6:8]}")

    # 2. 兼容：旧格式 storage/predictions/YYYYMMDD/top20.parquet (仅civilization)
    if source == "civilization":
        if os.path.exists(pred_base):
            for entry in os.listdir(pred_base):
                entry_path = os.path.join(pred_base, entry)
                if os.path.isdir(entry_path):
                    if len(entry) == 8 and entry.isdigit():
                        top20_path = os.path.join(entry_path, "top20.parquet")
                        if os.path.isfile(top20_path):
                            dates.add(f"{entry[:4]}-{entry[4:6]}-{entry[6:8]}")

    # 3. 从 top20_all.parquet 获取 (acos21 replay输出)
    if source == "acos21":
        top20_all_path = os.path.join(pred_base, "acos21", "top20_all.parquet")
        if not os.path.exists(top20_all_path):
            top20_all_path = os.path.join(pred_base, "top20_all.parquet")
        if os.path.exists(top20_all_path):
            try:
                df = pl.read_parquet(top20_all_path, columns=["date"])
                for d in df["date"].unique().to_list():
                    ds = str(d)[:10]
                    if "-" in ds:
                        dates.add(ds)
            except Exception:
                pass

    # 4. 从 daily_summary.parquet 获取
    if source == "acos21":
        summary_path = os.path.join(pred_base, "acos21", "daily_summary.parquet")
        if not os.path.exists(summary_path):
            summary_path = os.path.join(pred_base, "daily_summary.parquet")
        if os.path.exists(summary_path):
            try:
                df = pl.read_parquet(summary_path, columns=["date"])
                for d in df["date"].unique().to_list():
                    ds = str(d)[:10]
                    if "-" in ds:
                        dates.add(ds)
            except Exception:
                pass

    return sorted(dates, reverse=True)


# ===================================================================
# Empty Pick Markers — 当日已预测但无符合条件选股的日期
# ===================================================================
# source → marker 子目录映射 (与 trainhub._write_empty_pick_marker 一致)
_EMPTY_MARKER_SOURCE_MAP = {
    "v21":         "v21",
    "acos21_mp":   "v21",
    "reversal":    "reversal",
    "vtype":       "vtype",
    "cross_mp":    "cross_mp",
    "range_v11":   "range_v11",
    "v2":          "v2",
    "v4":          "v4",
    "v8":          "v8",
    "vanguard":    "vanguard",
    "smart_gated": "smart_gated",
}


def load_empty_pick_dates(source: str) -> set[str]:
    """加载指定 source 已标记为"已预测但无符合条件选股"的日期集合.

    Args:
        source: 数据源 key (v21/reversal/vtype/cross_mp/range_v11/v2/v4/v8/vanguard/smart_gated)

    Returns:
        日期字符串集合 (YYYY-MM-DD), 无标记文件时返回空集合
    """
    sub = _EMPTY_MARKER_SOURCE_MAP.get(source)
    if sub is None:
        return set()
    marker_dir = os.path.join(_STORAGE, "predictions", "empty_markers", sub)
    if not os.path.isdir(marker_dir):
        return set()
    dates = set()
    for fname in os.listdir(marker_dir):
        # 文件名格式: YYYY-MM-DD.json
        if fname.endswith(".json") and len(fname) == 15:
            try:
                dates.add(fname[:-5])  # 去掉 .json
            except Exception:
                pass
    return dates


def load_top20(date_str: str, source: str = "civilization") -> Optional[pl.DataFrame]:
    """加载指定日期的Top20数据

    Args:
        date_str: 日期字符串 YYYY-MM-DD
        source: "civilization" / "acos21" / "vanguard" / "v4" / "v8"
    """
    date_compact = date_str.replace("-", "")
    pred_base = PATHS["predictions"]

    df = None

    # 单文件 parquet 数据源（vanguard / v4 / v8 / range_v11 / vtype / v21 / v2），按日期过滤
    single_file_sources = {
        "vanguard": PATHS["vanguard_top20"],
        "v4": PATHS["v4_top20"],
        "v8": PATHS["v8_top20"],
        "cross_mp": PATHS["cross_mp_top20"],
        "reversal": PATHS["reversal_top20"],
        "range_v11": PATHS["range_v11_top20"],
        "vtype": PATHS["vtype_top20"],
        "v21": PATHS["v21_top20"],
        "v2": PATHS["v2_top20"],
    }
    if source in single_file_sources:
        path = single_file_sources[source]
        if os.path.exists(path):
            try:
                all_df = _cached_read_parquet(path)
                if all_df is None:
                    return None
                # 上榜天数统一自动补齐：若文件缺少 is_new/consecutive_days/total_days
                # （部分物种 replay 未写入），则根据全量 replay 数据自动计算
                if not {"is_new", "consecutive_days", "total_days"}.issubset(all_df.columns):
                    all_df = _ensure_listing_days(path, all_df)
                if "date" in all_df.columns:
                    date_col = all_df["date"]
                    if date_col.dtype == pl.Date:
                        target_d = date.fromisoformat(date_str)
                        df = all_df.filter(pl.col("date") == target_d)
                    elif date_col.dtype == pl.Datetime:
                        target_d = date.fromisoformat(date_str)
                        df = all_df.filter(pl.col("date").cast(pl.Date) == target_d)
                    else:
                        df = all_df.filter(pl.col("date").cast(pl.Utf8).str.slice(0, 10) == date_str)
                    if df.is_empty():
                        df = None
                    elif "rank" in df.columns:
                        # 只取 rank <= 20 的股票
                        df = df.filter(pl.col("rank") <= 20)
                        if df.is_empty():
                            df = None
            except Exception:
                df = None
        # 名称修正（与主流程一致）
        if df is not None and "symbol" in df.columns and "name" in df.columns:
            try:
                from engines.universe.symbol_name_map import SymbolNameMap
                name_map = SymbolNameMap.get_name_map()
                if name_map:
                    current_names = df["name"].to_list()
                    symbols = df["symbol"].to_list()
                    updated = [name_map.get(s, n) for s, n in zip(symbols, current_names)]
                    df = df.with_columns(pl.Series("name", updated))
            except Exception:
                pass
        return df

    # 按source确定子目录
    if source == "acos21":
        sub_dir = os.path.join(pred_base, "acos21")
    else:
        sub_dir = os.path.join(pred_base, "civilization")

    # 1. 子目录格式: storage/predictions/{source}/YYYYMMDD/top20.parquet
    dir_path = os.path.join(sub_dir, date_compact)
    if os.path.isdir(dir_path):
        for f in ["top20.parquet", "top20_latest.parquet"]:
            fp = os.path.join(dir_path, f)
            if os.path.exists(fp):
                df = pl.read_parquet(fp)
                break

    # 2. 兼容旧格式: storage/predictions/YYYYMMDD/top20.parquet (仅civilization)
    if df is None and source == "civilization":
        dir_path = os.path.join(pred_base, date_compact)
        if os.path.isdir(dir_path):
            for f in ["top20.parquet", "top20_latest.parquet"]:
                fp = os.path.join(dir_path, f)
                if os.path.exists(fp):
                    df = pl.read_parquet(fp)
                    break

    # 3. 精确日期文件
    if df is None:
        exact_file = os.path.join(sub_dir, f"top20_{date_compact}.parquet")
        if os.path.exists(exact_file):
            df = pl.read_parquet(exact_file)

    # 4. 带时间戳的文件（取最新的）
    if df is None and os.path.exists(sub_dir):
        candidates = []
        for f in os.listdir(sub_dir):
            if f.startswith(f"top20_{date_compact}_") and f.endswith(".parquet"):
                candidates.append(f)
        if candidates:
            latest = sorted(candidates)[-1]
            df = pl.read_parquet(os.path.join(sub_dir, latest))

    # 修正名称：用最新的SymbolNameMap替换
    if df is not None and "symbol" in df.columns and "name" in df.columns:
        try:
            from engines.universe.symbol_name_map import SymbolNameMap
            name_map = SymbolNameMap.get_name_map()
            if name_map:
                current_names = df["name"].to_list()
                symbols = df["symbol"].to_list()
                updated = [name_map.get(s, n) for s, n in zip(symbols, current_names)]
                df = df.with_columns(pl.Series("name", updated))
        except Exception:
            pass

    return df


# ===================================================================
# 跨类别共振 (Cross-Category Resonance)
# ===================================================================
# 文明类别映射 — 用于跨类别共振高亮
#   trend:     趋势/动量/突破类 (v21, cross_mp, range_v11, v2, v4, v8, vanguard)
#   reversal:  逆势/反转类 (reversal, vtype)
# 注: smart_gated 是元文明 (融合 trend 物种), 与 trend 天然高度重叠,
#     纳入共振检测会导致 trend 类视图整表高亮, 失去筛选意义, 故排除.
SOURCE_CATEGORY = {
    "v21": "trend",
    "cross_mp": "trend",
    "range_v11": "trend",
    "v2": "trend",
    "v4": "trend",
    "v8": "trend",
    "vanguard": "trend",
    "reversal": "reversal",
    "vtype": "reversal",
}

# 共振检测使用的 source → parquet 路径 (与 load_top20 single_file_sources 一致)
# smart_gated 不参与 (元文明天然与其他文明重复)
_RESONANCE_SOURCE_PATHS = {
    "v21": PATHS["v21_top20"],
    "cross_mp": PATHS["cross_mp_top20"],
    "range_v11": PATHS["range_v11_top20"],
    "v2": PATHS["v2_top20"],
    "v4": PATHS["v4_top20"],
    "v8": PATHS["v8_top20"],
    "vanguard": PATHS["vanguard_top20"],
    "reversal": PATHS["reversal_top20"],
    "vtype": PATHS["vtype_top20"],
}

# cross_mp alpha 共振伙伴 — 回测证明 cross_mp 与这 4 个 trend 文明同时选中股票
# T+5 收益 +2.6%~+4.6%, 是最强 alpha 组合核 (见 sandbox/debug/civ_resonance_backtest.py)
CROSS_MP_ALPHA_PARTNERS = ("v2", "v4", "v8", "vanguard")


def load_cross_mp_alpha_resonance(date_str: str, current_source: str) -> set[str]:
    """加载跨周期 alpha 共振 symbol 集合 — cross_mp 与 v2/v4/v8/vanguard 之间互选的股票.

    回测证明: cross_mp (跨周期元文明) 与 v2/v4/v8/vanguard 同日同时选中的股票 T+5 平均
    收益 +2.6%~+4.6% (cross_mp+v4 最高 +4.58%), 显著优于其它组合. 此函数用于前端 top20
    列表以金色高亮这类 alpha 共振股票.

    规则:
      - current_source == "cross_mp": 返回当日被 v2/v4/v8/vanguard 任一选中的 symbol 集合
      - 其它 source: 返回当日被 cross_mp 选中的 symbol 集合
        (即"在任何文明列表中, 被 cross_mp 同时选中"的股票)

    与 load_cross_category_resonance 的区别:
      - 后者按类别(trend/reversal)互跨检测, 频率稀少 (~0.3%)
      - 本函数聚焦 cross_mp 这一具体 alpha 核心的共振伙伴, alpha 信号更强

    Args:
        date_str: 日期字符串 YYYY-MM-DD
        current_source: 当前展示的 source key (如 "v21" / "cross_mp" / "v4")

    Returns:
        alpha 共振 symbol 集合 (str). 无共振或加载失败时返回空集合.
    """
    if current_source == "cross_mp":
        partners = CROSS_MP_ALPHA_PARTNERS
    else:
        partners = ("cross_mp",)

    try:
        target_d = date.fromisoformat(date_str)
    except Exception:
        return set()

    resonance: set[str] = set()
    for src in partners:
        path = _RESONANCE_SOURCE_PATHS.get(src)
        if not path or not os.path.exists(path):
            continue
        try:
            all_df = _cached_read_parquet(path)
            if all_df is None or all_df.is_empty():
                continue
            if "date" not in all_df.columns or "symbol" not in all_df.columns:
                continue
            date_col = all_df["date"]
            if date_col.dtype == pl.Date and target_d is not None:
                day_df = all_df.filter(pl.col("date") == target_d)
            elif date_col.dtype == pl.Datetime and target_d is not None:
                day_df = all_df.filter(pl.col("date").cast(pl.Date) == target_d)
            else:
                day_df = all_df.filter(
                    pl.col("date").cast(pl.Utf8).str.slice(0, 10) == date_str
                )
            if day_df.is_empty():
                continue
            if "rank" in day_df.columns:
                day_df = day_df.filter(pl.col("rank") <= 20)
            elif "score" in day_df.columns and day_df.height > 20:
                day_df = day_df.sort("score", descending=True).head(20)
            if not day_df.is_empty():
                resonance.update(day_df["symbol"].to_list())
        except Exception:
            continue
    return resonance


def load_cross_category_resonance(date_str: str, current_source: str) -> set[str]:
    """加载跨类别共振股票集合 — 在指定日期下, 被不同类别的其他文明也选中的 symbol.

    类别定义见 SOURCE_CATEGORY (trend / reversal / meta). 同类文明的选股不算共振.

    Args:
        date_str: 日期字符串 YYYY-MM-DD
        current_source: 当前展示的物种 source key (如 "v21" / "reversal" / "smart_gated")

    Returns:
        跨类别共振 symbol 集合 (str). 无共振或加载失败时返回空集合.
    """
    current_cat = SOURCE_CATEGORY.get(current_source)
    if current_cat is None:
        return set()

    try:
        target_d = date.fromisoformat(date_str)
    except Exception:
        target_d = None

    resonance: set[str] = set()
    for other_src, path in _RESONANCE_SOURCE_PATHS.items():
        if other_src == current_source:
            continue
        other_cat = SOURCE_CATEGORY.get(other_src)
        if other_cat is None or other_cat == current_cat:
            continue  # 同类文明跳过
        if not os.path.exists(path):
            continue
        try:
            all_df = _cached_read_parquet(path)
            if all_df is None or all_df.is_empty():
                continue
            if "date" not in all_df.columns or "symbol" not in all_df.columns:
                continue
            # 按日期过滤
            date_col = all_df["date"]
            if date_col.dtype == pl.Date and target_d is not None:
                day_df = all_df.filter(pl.col("date") == target_d)
            elif date_col.dtype == pl.Datetime and target_d is not None:
                day_df = all_df.filter(pl.col("date").cast(pl.Date) == target_d)
            else:
                day_df = all_df.filter(
                    pl.col("date").cast(pl.Utf8).str.slice(0, 10) == date_str
                )
            if day_df.is_empty():
                continue
            # 只取 rank <= 20 (如有 rank 列); 否则按 score 取 top20
            if "rank" in day_df.columns:
                day_df = day_df.filter(pl.col("rank") <= 20)
            elif "score" in day_df.columns and day_df.height > 20:
                day_df = day_df.sort("score", descending=True).head(20)
            if not day_df.is_empty():
                resonance.update(day_df["symbol"].to_list())
        except Exception:
            continue
    return resonance


def _rebuild_top20_from_log(date_str: str) -> Optional[pl.DataFrame]:
    """从prediction_log和CS数据重建Top20"""
    log_path = os.path.join(PATHS["civilization"], "prediction_log.parquet")
    log_df = _safe_read_parquet(log_path)
    if log_df is None or log_df.is_empty():
        return None

    try:
        row = log_df.filter(pl.col("date") == date_str)
        if row.is_empty():
            return None

        codes = row["top_n_codes"][0]
        if isinstance(codes, str):
            codes = json.loads(codes)

        if not codes:
            return None

        # 从CS数据获取名称和收盘价
        cs_base = PATHS["cs_daily"]
        if not os.path.exists(cs_base):
            return None

        codes_top20 = codes[:20]

        # 尝试多个日期获取CS数据
        parts = date_str.split("-")
        d = date(int(parts[0]), int(parts[1]), int(parts[2]))
        target_dates = [d - timedelta(days=offset) for offset in range(5)]

        cs_date = None
        used_date = None

        for td in target_dates:
            year, month = td.year, td.month
            month_dir = os.path.join(cs_base, f"year={year}", f"month={month:02d}")
            if not os.path.isdir(month_dir):
                continue
            for f in os.listdir(month_dir):
                if f.endswith(".parquet"):
                    fp = os.path.join(month_dir, f)
                    df = pl.read_parquet(fp)
                    if "date" not in df.columns:
                        continue
                    if df["date"].dtype in (pl.Date, pl.Datetime):
                        dated = df.filter(pl.col("date") == td)
                    else:
                        dated = df.filter(pl.col("date") == str(td))
                    if not dated.is_empty():
                        cs_date = dated
                        used_date = td
                        break
            if cs_date is not None:
                break

        if cs_date is None or cs_date.is_empty():
            return None

        symbol_col = "symbol" if "symbol" in cs_date.columns else "code"
        selected = cs_date.filter(pl.col(symbol_col).is_in(codes_top20))

        if selected.is_empty():
            return None

        name_map = _load_symbol_name_map()
        close_map = _load_raw_close_for_date(used_date, codes_top20)

        result_rows = []
        for i, code in enumerate(codes_top20):
            name = name_map.get(code, "")
            close = close_map.get(code)
            result_rows.append({
                "rank": i + 1,
                "symbol": code,
                "name": name,
                "score": 0.0,
                "pick_close": close,
            })

        result = pl.DataFrame(result_rows, schema={
            "rank": pl.Int64, "symbol": pl.Utf8, "name": pl.Utf8,
            "score": pl.Float64, "pick_close": pl.Float64,
        })

        # 添加元数据
        niche_sig = str(row["niche_signature"][0]) if "niche_signature" in row.columns else "unknown"
        regime = str(row["market_regime"][0]) if "market_regime" in row.columns else "unknown"
        alloc_str = row["strategy_allocation"][0] if "strategy_allocation" in row.columns else "{}"
        n_species = 0
        if isinstance(alloc_str, str):
            alloc_dict = json.loads(alloc_str)
            n_species = len(alloc_dict)

        strategy = "balanced"
        risk = "neutral"
        if isinstance(alloc_str, str):
            alloc_dict = json.loads(alloc_str)
            if alloc_dict:
                max_strategy = max(alloc_dict, key=alloc_dict.get)
                if max_strategy in ("Guardian", "SP_001", "SP_REVERSAL"):
                    strategy = "defensive"
                    risk = "risk_off"
                elif max_strategy in ("Hunter", "SP_002", "SP_HUNTER", "SP_BREAKOUT"):
                    strategy = "aggressive"
                    risk = "risk_on"
                elif max_strategy in ("Citizen", "SP_003", "SP_CITIZEN"):
                    strategy = "stable"
                    risk = "neutral"

        species_weights_str = row["species_weights"][0] if "species_weights" in row.columns else "{}"
        species_weights = json.loads(species_weights_str) if isinstance(species_weights_str, str) else {}
        species_names = {}
        sp_df = _safe_read_parquet(os.path.join(PATHS["species"], "species_registry.parquet"))
        if sp_df is not None and not sp_df.is_empty():
            for sp_row in sp_df.iter_rows(named=True):
                sid = sp_row["species_id"]
                sp_name = sp_row.get("species_name", sid)
                species_names[sid] = sp_name

        species_list = list(species_weights.keys())
        species_name_list = [species_names.get(sid, sid) for sid in species_list]
        sp_assignments = []
        for i in range(result.height):
            sp_idx = i % len(species_list) if species_list else 0
            sp_assignments.append(species_name_list[sp_idx] if species_list else "-")

        result = result.with_columns([
            pl.Series("species_name", sp_assignments),
            pl.lit(regime).alias("market_regime"),
            pl.lit(risk).alias("risk_appetite"),
            pl.lit(strategy).alias("strategy"),
            pl.lit(n_species).alias("n_species"),
            pl.lit(niche_sig).alias("niche_signature"),
        ])

        return result
    except Exception:
        return None


def _load_symbol_name_map() -> dict[str, str]:
    """加载symbol→name映射"""
    path = os.path.join(PATHS["meta"], "symbol_name_map.parquet")
    df = _safe_read_parquet(path)
    if df is not None and "symbol" in df.columns and "name" in df.columns:
        return dict(df.select("symbol", "name").iter_rows())
    return {}


def _load_raw_close_for_date(target_date, symbols: list[str]) -> dict[str, float]:
    """从raw daily数据获取指定日期的收盘价"""
    result = {}
    raw_dir = PATHS["raw_daily"]
    if not os.path.exists(raw_dir):
        return result

    date_str_dash = target_date.strftime("%Y-%m-%d")
    symbol_set = set(symbols)

    for fname in os.listdir(raw_dir):
        if not fname.endswith(".txt"):
            continue
        code_part = fname.split("#")[1].replace(".txt", "") if "#" in fname else ""
        if code_part not in symbol_set:
            continue

        fp = os.path.join(raw_dir, fname)
        try:
            with open(fp, "r", encoding="gbk") as f:
                lines = f.readlines()
            for line in lines[2:]:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 5:
                    parts = line.split(",")
                if len(parts) >= 5:
                    line_date = parts[0].replace("/", "-")
                    if line_date == date_str_dash:
                        try:
                            result[code_part] = float(parts[4])
                        except (ValueError, IndexError):
                            pass
                        break
        except Exception:
            continue

    return result


# 全市场最新收盘价缓存: dir_mtime -> dict{code:close}
_RAW_LATEST_CLOSES_CACHE: dict = {}
# 全市场指定日期收盘价缓存: (dir_mtime, date_str) -> dict{code:close}
_RAW_DATE_CLOSES_CACHE: dict = {}
# 最新收盘价 map 磁盘缓存路径 (raw_daily 最新 mtime 签名)
_LATEST_CLOSES_CACHE_DIR = os.path.join(_STORAGE, "cache", "latest_closes")
_LATEST_CLOSES_CACHE_PATH = os.path.join(_LATEST_CLOSES_CACHE_DIR, "latest_closes.parquet")


def _raw_dir_mtime() -> float:
    """raw_daily 目录最新 mtime, 用于缓存失效 (新增/更新 txt 会改变目录 mtime)"""
    raw_dir = PATHS["raw_daily"]
    try:
        entries = os.scandir(raw_dir)
    except OSError:
        return 0.0
    m = 0.0
    for e in entries:
        try:
            if e.stat().st_mtime > m:
                m = e.stat().st_mtime
        except OSError:
            pass
    entries.close()
    return m


# 最新收盘价扫描仅读取每个 txt 末尾若干字节 (最新记录在文件尾部).
# 原实现 readlines() 把每只股票整份历史(平均~110KB)读进内存, 5245 只 → 首次访问 20-30s.
_TAIL_BYTES = 16384


def _read_tail_lines(fp: str, tail_bytes: int = _TAIL_BYTES) -> list:
    """读取文本文件末尾若干字节并按行切分 (GBK, 忽略被截断的首行)"""
    size = os.path.getsize(fp)
    with open(fp, "rb") as f:
        if size > tail_bytes:
            f.seek(size - tail_bytes)
        data = f.read()
    return data.decode("gbk", errors="ignore").splitlines()


def _scan_latest_closes_map() -> dict:
    """遍历 raw_daily 全市场 txt, 解析最新有效收盘价 map (供磁盘/内存缓存)

    仅读取文件尾部 (最新记录位于末尾), 避免全量读入造成首次访问卡顿.
    """
    raw_dir = PATHS["raw_daily"]
    out = {}
    for fname in os.listdir(raw_dir):
        if not fname.endswith(".txt"):
            continue
        code_part = fname.split("#")[1].replace(".txt", "") if "#" in fname else ""
        fp = os.path.join(raw_dir, fname)
        try:
            lines = _read_tail_lines(fp)
        except Exception:
            continue
        last_line = None
        for line in reversed(lines):
            line = line.strip()
            if line and not line.startswith("#") and "/" in line:
                tmp = line.split("\t")
                if len(tmp) < 5:
                    tmp = line.split(",")
                if len(tmp) >= 6:
                    try:
                        if float(tmp[5]) == 0:
                            continue
                    except (ValueError, IndexError):
                        pass
                last_line = line
                break
        if last_line:
            parts = last_line.split("\t")
            if len(parts) < 5:
                parts = last_line.split(",")
            if len(parts) >= 5:
                try:
                    out[code_part] = float(parts[4])
                except (ValueError, IndexError):
                    pass
    return out


def load_latest_closes(symbols: list[str]) -> dict[str, float]:
    """加载最新收盘价 — 从raw daily数据获取 (内存 + 磁盘双缓存, 避免每次点击日期重新遍历全市场)"""
    result = {}
    raw_dir = PATHS["raw_daily"]
    if not os.path.exists(raw_dir):
        return result

    mtime = _raw_dir_mtime()
    cached = _RAW_LATEST_CLOSES_CACHE.get(mtime)
    if cached is None:
        cached = {}
        # 1) 磁盘缓存 (按 raw_daily 最新 mtime 签名): 重启后免重建
        disk_path = _LATEST_CLOSES_CACHE_PATH
        try:
            if os.path.exists(disk_path):
                meta = pl.read_parquet(disk_path).to_dict(as_series=False)
                if float(meta.get("mtime", [0])[0]) == mtime:
                    cached = {k: float(v) for k, v in zip(meta["symbol"], meta["close"])}
        except Exception:
            cached = {}
        # 2) 内存/磁盘缓存未命中 → 全市场扫描
        if not cached:
            cached = _scan_latest_closes_map()
            _RAW_LATEST_CLOSES_CACHE[mtime] = cached
            try:
                os.makedirs(_LATEST_CLOSES_CACHE_DIR, exist_ok=True)
                pl.DataFrame({"mtime": [mtime] * len(cached),
                              "symbol": list(cached.keys()),
                              "close": list(cached.values())}).write_parquet(
                    os.path.join(_LATEST_CLOSES_CACHE_DIR, ".latest.tmp"))
                os.replace(os.path.join(_LATEST_CLOSES_CACHE_DIR, ".latest.tmp"), disk_path)
            except Exception:
                pass
        _RAW_LATEST_CLOSES_CACHE[mtime] = cached
    symbol_set = set(symbols)
    for c in symbol_set:
        v = cached.get(c)
        if v is not None:
            result[c] = v
    return result


def load_closes_on_date(date_str: str, symbols: list[str]) -> dict[str, float]:
    """加载指定日期收盘价 — 从raw daily数据获取"""
    result = {}
    raw_dir = PATHS["raw_daily"]
    if not os.path.exists(raw_dir):
        return result

    date_str_dash = date_str.replace("/", "-")
    symbol_set = set(symbols)

    for fname in os.listdir(raw_dir):
        if not fname.endswith(".txt"):
            continue
        code_part = fname.split("#")[1].replace(".txt", "") if "#" in fname else ""
        if code_part not in symbol_set:
            continue

        fp = os.path.join(raw_dir, fname)
        try:
            with open(fp, "r", encoding="gbk") as f:
                lines = f.readlines()
            for line in lines[2:]:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 5:
                    parts = line.split(",")
                if len(parts) >= 5:
                    line_date = parts[0].replace("/", "-")
                    if line_date == date_str_dash:
                        try:
                            result[code_part] = float(parts[4])
                        except (ValueError, IndexError):
                            pass
                        break
        except Exception:
            continue

    return result


# ===================================================================
# 文明数据
# ===================================================================

def load_species_registry(source: str = "civilization") -> pl.DataFrame:
    """加载物种注册表

    Args:
        source: "civilization" → 从species/读取, "acos21" → 从predictions/acos21/读取
                 "vanguard" → 返回内置 Vanguard 物种信息
                 "v4" / "v8" → 返回内置实验物种信息
    """
    if source == "vanguard":
        # Vanguard 单物种 — 返回最小注册表
        return pl.DataFrame({
            "species_id": ["SP_VANGUARD"],
            "species_name": ["先锋排名动量"],
            "strategy_type": ["SP_VANGUARD"],
            "semantic_label": ["momentum"],
            "semantic_description": ["因子广度+预测排名+领先事件，提前1-3天捕获v2/v2.1将选中的股票"],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "v4":
        return pl.DataFrame({
            "species_id": ["SP_HUNTER_V4"],
            "species_name": ["V4 事件过滤"],
            "strategy_type": ["SP_HUNTER_V4"],
            "semantic_label": ["breakout"],
            "semantic_description": ["Hunter因子+事件过滤增强版"],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "v8":
        return pl.DataFrame({
            "species_id": ["SP_HUNTER_V8"],
            "species_name": ["V8 突破前夜"],
            "strategy_type": ["SP_HUNTER_V8"],
            "semantic_label": ["breakout"],
            "semantic_description": ["突破前夜信号检测"],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "cross_mp":
        # P9 跨周期文明 — 元文明 CIV_CROSS_MP, 内部融合 4 个子物种
        # 注: species_id 统一为 CIV_CROSS_MP (文明唯一标识), sub_species_id 记录子物种来源
        _sub_zh = {
            "SP_TREND_VOLDRY": "趋势缩量蓄势",
            "SP_BREAKOUT_PULLBACK": "突破回撤买点",
            "SP_TREND_DIP": "趋势回撤买点",
            "SP_VOL_BREAKOUT": "量能突破",
        }
        _sub_desc = {
            "SP_TREND_VOLDRY": "日线趋势上升/强势 + 60min成交量萎缩 → 蓄势待发",
            "SP_BREAKOUT_PULLBACK": "日线突破低位 + 60min超卖/下行 → 突破后回撤入场",
            "SP_TREND_DIP": "日线趋势上升 + 60min因子超卖 → 上升趋势中的回撤买点",
            "SP_VOL_BREAKOUT": "日线成交量突破/上升 + 60min超卖/下行 → 量价配合突破",
        }
        return pl.DataFrame({
            "species_id": ["CIV_CROSS_MP"] * 4,
            "sub_species_id": list(_sub_zh.keys()),
            "species_name": ["跨周期 (元文明)"] * 4,
            "sub_species_name": list(_sub_zh.values()),
            "strategy_type": list(_sub_zh.keys()),
            "semantic_label": ["momentum", "breakout", "momentum", "breakout"],
            "semantic_description": list(_sub_desc.values()),
            "genome_ids": [""] * 4,
            "active": [True] * 4,
        })
    if source == "reversal":
        # 逆势物种 V6d — 单物种, 熊市/震荡中的超跌反弹专家 (35-43号研究证明 reversal 是熊市最优物种)
        return pl.DataFrame({
            "species_id": ["SP_REVERSAL"],
            "species_name": ["逆势物种 V6d"],
            "strategy_type": ["SP_REVERSAL"],
            "semantic_label": ["reversal"],
            "semantic_description": ["V6d (生产版本): V5g (V4-l+SMX生命线+大角度惩罚) + 33因子强共振OR硬过滤 (mdi_el/rsi1_eh/jzd_tdn) + 加权. 跨期 top20 +0.85%, big_dn 3.2%; 7月 +5.08%, big_dn 1.2%. V6e 分层选股已回退 (Tier2 稀释优势). 35-43号反向工程研究证明: CS 因子无法预测启动前/启动当日延续性, reversal V6d 是熊市最优物种."],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "acos21":
        # ACOS 2.1物种注册表
        df = _safe_read_parquet(os.path.join(PATHS["predictions"], "acos21", "species_registry.parquet"))
        if df is not None and not df.is_empty():
            return df
        df = _safe_read_parquet(os.path.join(PATHS["predictions"], "species_registry.parquet"))
        if df is not None and not df.is_empty():
            return df
    # 旧文明系统物种注册表
    df = _safe_read_parquet(os.path.join(PATHS["species"], "species_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_genome_registry() -> pl.DataFrame:
    """加载基因组注册表"""
    df = _safe_read_parquet(os.path.join(PATHS["genome"], "genome_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_embryo_pool() -> pl.DataFrame:
    """加载胚胎池"""
    df = _safe_read_parquet(os.path.join(PATHS["embryo"], "embryo_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_niche_registry() -> pl.DataFrame:
    """加载生态位注册表"""
    df = _safe_read_parquet(os.path.join(PATHS["niche"], "niche_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_production_species() -> pl.DataFrame:
    """加载验证通过的物种"""
    df = _safe_read_parquet(os.path.join(PATHS["reality"], "production_species.parquet"))
    return df if df is not None else pl.DataFrame()


def load_reality_slice_library() -> pl.DataFrame:
    """加载Reality Slice Library"""
    df = _safe_read_parquet(os.path.join(PATHS["reality"], "slices", "reality_library.parquet"))
    return df if df is not None else pl.DataFrame()


def load_allocation_history() -> pl.DataFrame:
    """加载分配历史"""
    df = _safe_read_parquet(os.path.join(PATHS["civilization"], "allocation_history.parquet"))
    return df if df is not None else pl.DataFrame()


def load_prediction_log() -> pl.DataFrame:
    """加载预测日志"""
    df = _safe_read_parquet(os.path.join(PATHS["civilization"], "prediction_log.parquet"))
    return df if df is not None else pl.DataFrame()


def load_daily_summary(source: str = "acos21") -> pl.DataFrame:
    """加载每日汇总数据

    Args:
        source: "acos21" → 从predictions/acos21/读取, "civilization" → 从predictions/读取
                 "vanguard" / "v4" / "v8" → 返回空 DataFrame（无汇总数据）
    """
    if source in ("vanguard", "v4", "v8", "cross_mp", "reversal"):
        return pl.DataFrame()
    if source == "acos21":
        df = _safe_read_parquet(os.path.join(PATHS["predictions"], "acos21", "daily_summary.parquet"))
        if df is not None and not df.is_empty():
            return df
    df = _safe_read_parquet(os.path.join(PATHS["predictions"], "daily_summary.parquet"))
    return df if df is not None else pl.DataFrame()


def load_system_state() -> dict:
    """加载系统状态"""
    path = os.path.join(PATHS["meta"], "system_state.json")
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _check_top20_exists_for_date(selected_date: str) -> bool:
    """检查指定日期是否有V2/V2.1/Vanguard的top20数据"""
    date_compact = selected_date.replace("-", "")
    pred_base = PATHS["predictions"]

    # 检查ACOS 2.1 top20_all.parquet中是否有该日期
    acos21_path = os.path.join(pred_base, "acos21", "top20_all.parquet")
    if os.path.exists(acos21_path):
        try:
            df = pl.scan_parquet(acos21_path)
            date_col = df.collect_schema().get("date")
            if date_col is not None:
                if date_col.is_date() or date_col.is_datetime():
                    from datetime import date as dt_date
                    y, m, d = int(date_compact[:4]), int(date_compact[4:6]), int(date_compact[6:8])
                    result = df.filter(pl.col("date") == dt_date(y, m, d)).collect()
                else:
                    result = df.filter(pl.col("date") == date_compact).collect()
                if len(result) > 0:
                    return True
        except Exception:
            pass

    # 检查V2 civilization目录下是否有该日期的top20
    civ_dir = os.path.join(pred_base, "civilization", date_compact)
    if os.path.isdir(civ_dir):
        top20_path = os.path.join(civ_dir, "top20.parquet")
        if os.path.isfile(top20_path):
            return True

    # 检查Vanguard/V4/V8实验数据中是否有该日期
    from datetime import date as dt_date
    y, m, d = int(date_compact[:4]), int(date_compact[4:6]), int(date_compact[6:8])
    target_date = dt_date(y, m, d)
    for exp_path in [PATHS["vanguard_top20"], PATHS["v4_top20"], PATHS["v8_top20"], PATHS["cross_mp_top20"], PATHS["reversal_top20"]]:
        if os.path.exists(exp_path):
            try:
                df = pl.scan_parquet(exp_path)
                date_col = df.collect_schema().get("date")
                if date_col is not None:
                    if date_col.is_date() or date_col.is_datetime():
                        result = df.filter(pl.col("date") == target_date).collect()
                    else:
                        result = df.filter(pl.col("date") == selected_date).collect()
                    if len(result) > 0:
                        return True
            except Exception:
                pass

    return False


def load_pullback_signals(selected_date: str) -> Optional[pl.DataFrame]:
    """加载指定日期的回调买点监控信号

    信号来源（原版恢复 2026-07-06）：
      1. 轨迹事件评分：JQD零轴穿越、QD底背离、价格底背离等事件打分，score>=5触发
      2. QD<30回调买点：QD下降到30以下即触发

    选股源（6 个物种，过去 45 个交易日窗口）：
      ACOS v2 / v2.1 / V4 / V8 / Vanguard / P9 跨周期

    数据来源：sandbox/debug/sp_pullback_backtest_v2.parquet（由 sp_pullback_research.py 生成）
    自动更新：当检测到 top20 数据比买点数据新时，自动触发重新生成。

    Args:
        selected_date: 日期字符串 YYYY-MM-DD（买点信号触发日）

    返回列: symbol, name, list_date, buy_close, list_close, pullback_pct,
            days_after_list, source, signal_name, signal_wr, score,
            latest_close, change_pct

    特殊返回值:
        "NO_TOP20_DATA" - 当日尚无 top20 数据，需等待数据更新
    """
    # 先检查当日是否有 top20 数据（6 个源任一有即可）
    if not _check_top20_exists_for_date(selected_date):
        return "NO_TOP20_DATA"

    backtest_path = os.path.join(_PROJECT_ROOT, "sandbox", "debug", "sp_pullback_backtest_v2.parquet")

    # 检查是否需要更新买点数据（top20 比买点数据新时自动触发）
    _check_and_refresh_pullback_data(backtest_path)

    if not os.path.exists(backtest_path):
        return None

    try:
        df = pl.read_parquet(backtest_path)
    except Exception:
        return None

    if df.is_empty() or "symbol" not in df.columns:
        return None

    # 筛选买点日期 = selected_date
    if "buy_date" not in df.columns:
        return None

    df = df.with_columns(
        pl.col("buy_date").cast(pl.Utf8).alias("buy_date_str")
    )
    df = df.filter(pl.col("buy_date_str").str.slice(0, 10) == selected_date)

    if df.is_empty():
        return None

    # 加载股票名称
    name_map = _load_symbol_name_map()

    # 加载最新收盘价
    symbols = df["symbol"].unique().to_list()
    latest_closes = load_latest_closes(symbols)

    # 去重：同一股票只保留 signal_wr 最高的一条（先排序确保确定性）
    sort_col = "signal_wr" if "signal_wr" in df.columns else "pullback_pct"
    df = df.sort(["symbol", sort_col], descending=[False, True]).unique(subset=["symbol"], keep="first")

    # 添加名称和最新收盘价
    df = df.with_columns([
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name"),
        pl.col("symbol").map_elements(lambda s: latest_closes.get(s), return_dtype=pl.Float64).alias("latest_close"),
    ])

    # 计算涨跌（基于买点收盘价）
    if "buy_close" in df.columns and "latest_close" in df.columns:
        df = df.with_columns(
            ((pl.col("latest_close") - pl.col("buy_close")) / (pl.col("buy_close") + 1e-8) * 100).alias("change_pct")
        )

    # 选择输出列
    output_cols = ["symbol", "name", "list_date", "buy_close", "list_close", "pullback_pct",
                   "days_after_list", "source", "signal_name", "signal_wr", "score",
                   "latest_close", "change_pct"]
    avail_cols = [c for c in output_cols if c in df.columns]
    result = df.select(avail_cols)

    # 稳定排序：回调幅度降序 + signal_wr 降序 + symbol 升序
    result = result.sort(["pullback_pct", "signal_wr", "symbol"], descending=[True, True, False])

    return result


def _check_and_refresh_pullback_data(backtest_path: str) -> None:
    """检查买点数据是否需要更新，如果 top20 数据更新了则自动重新生成

    逻辑：比较 backtest 文件的修改时间和最新 top20 数据的修改时间
    如果 top20 数据比 backtest 新，则后台运行 sp_pullback_research.py 重新生成
    """
    import subprocess

    # 获取最新 top20 目录/文件的修改时间
    pred_base = PATHS["predictions"]
    latest_top20_mtime = 0

    # 检查 civilization / acos21 目录下的 top20 文件
    for sub_dir_name in ["acos21", "civilization"]:
        sub_dir = os.path.join(pred_base, sub_dir_name)
        if not os.path.exists(sub_dir):
            continue
        for entry in os.listdir(sub_dir):
            if len(entry) == 8 and entry.isdigit():
                top20_path = os.path.join(sub_dir, entry, "top20.parquet")
                if os.path.isfile(top20_path):
                    mtime = os.path.getmtime(top20_path)
                    if mtime > latest_top20_mtime:
                        latest_top20_mtime = mtime
            # acos21 的 top20_all.parquet
            if entry == "top20_all.parquet":
                top20_path = os.path.join(sub_dir, entry)
                if os.path.isfile(top20_path):
                    mtime = os.path.getmtime(top20_path)
                    if mtime > latest_top20_mtime:
                        latest_top20_mtime = mtime

    # 检查实验数据（Vanguard / V4 / V8 / P9 / 逆势）的修改时间
    for exp_key in ["vanguard_top20", "v4_top20", "v8_top20", "cross_mp_top20", "reversal_top20"]:
        exp_path = PATHS[exp_key]
        if os.path.exists(exp_path):
            mtime = os.path.getmtime(exp_path)
            if mtime > latest_top20_mtime:
                latest_top20_mtime = mtime

    # 获取 backtest 文件的修改时间
    if not os.path.exists(backtest_path):
        # 文件不存在，需要生成
        _trigger_pullback_refresh()
        return

    backtest_mtime = os.path.getmtime(backtest_path)

    # 如果 top20 数据比 backtest 新，触发更新
    if latest_top20_mtime > backtest_mtime:
        _trigger_pullback_refresh()


def _trigger_pullback_refresh() -> None:
    """后台触发买点数据重新生成（sp_pullback_research.py）"""
    import subprocess
    script_path = os.path.join(_PROJECT_ROOT, "sandbox", "debug", "sp_pullback_research.py")
    if not os.path.exists(script_path):
        return

    # 检查是否已经在运行（lock 文件防并发）
    lock_path = os.path.join(_PROJECT_ROOT, "sandbox", "debug", ".pullback_refresh.lock")
    if os.path.exists(lock_path):
        # 检查 lock 文件是否超过 30 分钟（防止死锁）
        lock_age = time.time() - os.path.getmtime(lock_path)
        if lock_age < 1800:
            return  # 仍在运行中（30 分钟内）
        # 超过 30 分钟，lock 过期，删除继续

    try:
        # 创建 lock 文件
        with open(lock_path, "w") as f:
            f.write(str(os.getpid()))

        # 后台运行
        subprocess.Popen(
            ["python3", script_path],
            cwd=_PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        pass

def load_sell_signals(selected_date: str) -> Optional[pl.DataFrame]:
    """加载指定日期的卖出守卫信号

    信号来源：SP_SELLGUARD卖出守卫物种
      SP_SELL_ACCEL: 加速度衰减（QD升+JQD/SD/JSD降）
      SP_SELL_VOLUME: 量价背离（价格涨+量缩+趋势结构弱）
      SP_SELL_DIVERGE: 多因子共振（3+因子同时背离）

    数据来源：storage/predictions/sellguard/sell_signals.parquet（由sp_sellguard.py生成）

    Args:
        selected_date: 日期字符串 YYYY-MM-DD

    返回列: symbol, name, sell_date, sell_close, list_date, list_close,
            gain_pct, days_after_list, source, species_id, species_name,
            signal_detail, n_events, latest_close, change_pct
    """
    sell_path = os.path.join(_PROJECT_ROOT, "storage", "predictions", "sellguard", "sell_signals.parquet")

    if not os.path.exists(sell_path):
        return None

    try:
        df = pl.read_parquet(sell_path)
    except Exception:
        return None

    if df.is_empty() or "symbol" not in df.columns:
        return None

    # 筛选卖出日期=selected_date
    if "sell_date" not in df.columns:
        return None

    df = df.with_columns(
        pl.col("sell_date").cast(pl.Utf8).alias("sell_date_str")
    )
    df = df.filter(pl.col("sell_date_str").str.slice(0, 10) == selected_date)

    if df.is_empty():
        return None

    # 只保留最近22个交易日内上榜的股票
    if "days_after_list" in df.columns:
        df = df.filter(pl.col("days_after_list") <= 22)

    if df.is_empty():
        return None

    # 加载股票名称
    name_map = _load_symbol_name_map()

    # 加载最新收盘价
    symbols = df["symbol"].unique().to_list()
    latest_closes = load_latest_closes(symbols)

    # 去重：同一股票只保留n_events最多的记录（多物种触发时保留最强信号）
    if "n_events" in df.columns:
        df = df.sort(["symbol", "n_events", "gain_pct"], descending=[False, True, False])
        df = df.unique(subset=["symbol"], keep="first")

    # 添加名称和最新收盘价
    if "name" not in df.columns or df["name"].null_count() == len(df):
        df = df.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
        )

    df = df.with_columns(
        pl.col("symbol").map_elements(lambda s: latest_closes.get(s), return_dtype=pl.Float64).alias("latest_close"),
    )

    # 计算涨跌（基于卖出日收盘价）
    if "sell_close" in df.columns and "latest_close" in df.columns:
        df = df.with_columns(
            ((pl.col("latest_close") - pl.col("sell_close")) / pl.col("sell_close") * 100).alias("change_pct")
        )

    # 选择输出列（物种版）
    output_cols = ["symbol", "name", "sell_date", "sell_close", "list_date", "list_close",
                   "gain_pct", "days_after_list", "source",
                   "species_id", "species_name", "signal_detail", "n_events",
                   "latest_close", "change_pct"]
    avail_cols = [c for c in output_cols if c in df.columns]
    result = df.select(avail_cols)

    # 排序：n_events降序 + gain_pct降序 + symbol升序（确保顺序固定）
    sort_cols = []
    sort_desc = []
    if "n_events" in result.columns:
        sort_cols.append("n_events"); sort_desc.append(True)
    if "gain_pct" in result.columns:
        sort_cols.append("gain_pct"); sort_desc.append(True)
    if "symbol" in result.columns:
        sort_cols.append("symbol"); sort_desc.append(False)
    if sort_cols:
        result = result.sort(sort_cols, descending=sort_desc)

    return result


# ===================================================================
# Pattern Advisor 个股形态分析
# ===================================================================

_PATTERN_DAILY_PATH = os.path.join(_STORAGE, "predictions", "pattern_advisor", "pattern_advisor_daily.parquet")
_PATTERN_BT_PATH = os.path.join(_SANDBOX, "experiments", "pattern_advisor_backtest.parquet")
_DIRECTION_PRED_ROOT = os.path.join(_STORAGE, "predictions", "direction_pred")


def load_direction_pred(date_str: str) -> Optional[pl.DataFrame]:
    """加载指定日期的预计算方向预测 (LightGBM 426特征模型, 2026-01~09 批量预计算)

    Args:
        date_str: 日期 YYYY-MM-DD

    Returns:
        [symbol, up, flat, down, dir, dir_p] 或 None (该日无预计算/文件缺失)
    """
    fname = date_str.replace("-", "") + ".parquet"
    path = os.path.join(_DIRECTION_PRED_ROOT, fname)
    df = _cached_read_parquet(path)
    if df is None or df.is_empty():
        return None
    keep = [c for c in ("symbol", "up", "flat", "down", "dir", "dir_p") if c in df.columns]
    return df.select(keep)


def _finalize_pattern_day(df: pl.DataFrame, symbols: Optional[list[str]] = None) -> Optional[pl.DataFrame]:
    """统一输出列整理: 过滤 + 名称补齐 + 预计算方向预测join + 选择列"""
    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))
    if df.is_empty():
        return None

    # 名称补齐 (回测重放无 name 列)
    if "name" not in df.columns or df["name"].null_count() == len(df):
        name_map = _load_symbol_name_map()
        df = df.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
        )

    # 预计算方向预测 join (LightGBM 426特征; 文件缺失/无覆盖则该日无该列)
    try:
        d0 = df["date"].first()
        if d0 is not None:
            dstr = str(d0)[:10] if isinstance(d0, str) else d0.strftime("%Y-%m-%d")
            dp = load_direction_pred(dstr)
            if dp is not None and not dp.is_empty():
                df = df.join(dp, on="symbol", how="left")
    except Exception:
        pass

    out_cols = ["date", "symbol", "name", "pattern", "sub_pattern", "action",
                "confidence", "score", "evidence", "regime", "ind_q", "con_q", "board_mult",
                "ind_trend_score", "ind_trend_dir", "con_trend_score", "con_trend_dir",
                "close", "daily_ret", "ret_5d", "ret_10d", "bench_5d", "bench_10d",
                "up", "flat", "down", "dir", "dir_p"]
    avail = [c for c in out_cols if c in df.columns]
    return df.select(avail)


def load_pattern_dates() -> list:
    """返回 pattern_advisor 可用分析日期 (每日预测 + 全量回测历史), 倒序 YYYY-MM-DD

    日历模块用: 2022~ 全量回测重放覆盖历史交易日, 最新交易日取每日预测.
    """
    all_dates = set()
    for path in (_PATTERN_DAILY_PATH, _PATTERN_BT_PATH):
        df = _cached_read_parquet(path)
        if df is None or df.is_empty() or "date" not in df.columns:
            continue
        if df["date"].dtype == pl.Date:
            all_dates.update(df["date"].dt.strftime("%Y-%m-%d").unique().to_list())
        else:
            all_dates.update(df["date"].cast(pl.Utf8).str.slice(0, 10).unique().to_list())
    return sorted(all_dates, reverse=True)


def load_pattern_analysis(date_str: str, symbols: Optional[list[str]] = None) -> Optional[pl.DataFrame]:
    """加载指定日期的个股形态分析结果 (四档建议)

    数据来源:
      - 最新交易日: storage/predictions/pattern_advisor/pattern_advisor_daily.parquet (每日预测)
      - 历史交易日: sandbox/experiments/pattern_advisor_backtest.parquet (全量回测重放 2022~)

    Args:
        date_str: 日期 YYYY-MM-DD
        symbols: 可选股票代码过滤

    返回列: date, symbol, name, pattern, sub_pattern, action, confidence,
            evidence, regime, ind_q, con_q, board_mult, ind_trend_score,
            close, daily_ret, (历史日另含 ret_5d/ret_10d/bench_5d/bench_10d)
    """
    df = _cached_read_parquet(_PATTERN_DAILY_PATH)
    if df is not None and not df.is_empty() and "date" in df.columns:
        if df["date"].dtype == pl.Date:
            df = df.with_columns(pl.col("date").dt.strftime("%Y-%m-%d").alias("date"))
        else:
            df = df.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
        df = df.filter(pl.col("date") == date_str)
        if not df.is_empty():
            return _finalize_pattern_day(df, symbols)

    # 历史交易日回退: 回测重放数据 (无 name, 补名称; 含 T+5/T+10 真实后视收益)
    df = _cached_read_parquet(_PATTERN_BT_PATH)
    if df is None or df.is_empty() or "date" not in df.columns:
        return None
    if df["date"].dtype == pl.Date:
        df = df.with_columns(pl.col("date").dt.strftime("%Y-%m-%d").alias("date"))
    else:
        df = df.with_columns(pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"))
    df = df.filter(pl.col("date") == date_str)
    if df.is_empty():
        return None
    return _finalize_pattern_day(df, symbols)


def load_pattern_backtest() -> Optional[pl.DataFrame]:
    """加载形态×action×regime 回测样本 (pattern_advisor_backtest.parquet)"""
    df = _cached_read_parquet(_PATTERN_BT_PATH)
    if df is None or df.is_empty():
        return None
    return df


def search_stock(keyword: str) -> Optional[pl.DataFrame]:
    """搜索股票：根据代码或名称关键词，查找该股票在 ACOS V2、ACOS 2.1、Vanguard、V4、V8 的上榜记录

    Args:
        keyword: 股票代码或名称关键词（至少1个字符）

    Returns:
        包含以下列的DataFrame:
        - symbol: 股票代码
        - name: 股票名称
        - date: 上榜日期
        - source: 来源（V2 / 2.1 / Vanguard / V4 / V8）
        - detail: 详情（物种名/信号名等）
        - close: 收盘价（如有）
        如果无结果返回None
    """
    if not keyword or not keyword.strip():
        return None
    keyword = keyword.strip()

    name_map = _load_symbol_name_map()
    results = []

    # 1. 搜索ACOS V2 top20
    civ_base = os.path.join(PATHS["predictions"], "civilization")
    if os.path.exists(civ_base):
        for entry in os.listdir(civ_base):
            if len(entry) == 8 and entry.isdigit():
                top20_path = os.path.join(civ_base, entry, "top20.parquet")
                if not os.path.isfile(top20_path):
                    continue
                try:
                    df = pl.read_parquet(top20_path)
                    if "symbol" not in df.columns:
                        continue
                    # 筛选匹配的股票
                    mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                    if "name" in df.columns:
                        mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                    matched = df.filter(mask)
                    if matched.is_empty():
                        continue
                    ds = f"{entry[:4]}-{entry[4:6]}-{entry[6:8]}"
                    for row in matched.iter_rows(named=True):
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": ds,
                            "source": "V2",
                            "detail": row.get("species_name", "强势突破"),
                            "close": row.get("pick_close"),
                        })
                except Exception:
                    continue

    # 2. 搜索ACOS 2.1 top20_all
    acos21_path = os.path.join(PATHS["predictions"], "acos21", "top20_all.parquet")
    if not os.path.exists(acos21_path):
        acos21_path = os.path.join(PATHS["predictions"], "top20_all.parquet")
    if os.path.exists(acos21_path):
        try:
            df = pl.read_parquet(acos21_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        sp_name = row.get("species_name", "")
                        if not sp_name and "contributing_species" in matched.columns:
                            sp_name = str(row.get("contributing_species", ""))
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "2.1",
                            "detail": sp_name or "多物种",
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    # 3. 搜索 Vanguard top20（单文件 parquet）
    vanguard_path = PATHS["vanguard_top20"]
    if os.path.exists(vanguard_path):
        try:
            df = pl.read_parquet(vanguard_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "Vanguard",
                            "detail": "先锋排名动量",
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    # 4. 搜索 V4/V8 实验数据
    exp_dir = os.path.join(_PROJECT_ROOT, "sandbox", "experiments")
    for ver in ["v4", "v8"]:
        exp_path = os.path.join(exp_dir, f"hunter_{ver}_top20.parquet")
        if os.path.exists(exp_path):
            try:
                df = pl.read_parquet(exp_path)
                if "symbol" in df.columns:
                    mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                    if "name" in df.columns:
                        mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                    matched = df.filter(mask)
                    if not matched.is_empty():
                        # 只取每天 top20
                        if "rank" in matched.columns:
                            matched = matched.filter(pl.col("rank") <= 20)
                        for row in matched.iter_rows(named=True):
                            raw_date = str(row.get("date", ""))[:10]
                            results.append({
                                "symbol": row.get("symbol", ""),
                                "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                                "date": raw_date,
                                "source": ver.upper(),
                                "detail": row.get("species_name", f"Hunter-{ver.upper()}"),
                                "close": row.get("pick_close"),
                            })
            except Exception:
                pass

    # 5. 搜索 P9 跨周期物种 top20
    cross_mp_path = PATHS.get("cross_mp_top20")
    if cross_mp_path and os.path.exists(cross_mp_path):
        try:
            df = pl.read_parquet(cross_mp_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    if "rank" in matched.columns:
                        matched = matched.filter(pl.col("rank") <= 20)
                    # 子物种中文名映射 (2026-07-08 重构: 4 动量/突破子物种)
                    # 注: cross_mp 是元文明, species_id 统一为 CIV_CROSS_MP
                    #     sub_species_id 记录子物种来源 (兼容旧数据: 旧 schema species_id 即子物种 ID)
                    _sub_sp_zh = {
                        "SP_TREND_VOLDRY": "趋势缩量蓄势",
                        "SP_BREAKOUT_PULLBACK": "突破回撤买点",
                        "SP_TREND_DIP": "趋势回撤买点",
                        "SP_VOL_BREAKOUT": "量能突破",
                    }
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        # 优先从 sub_species_id 读取子策略, 旧数据回退到 species_id
                        sub_sp = row.get("sub_species_id") or row.get("species_id", "")
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "P9",
                            "detail": _sub_sp_zh.get(sub_sp, sub_sp or "跨周期"),
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    # 6. 搜索逆势物种 top20
    reversal_path = PATHS.get("reversal_top20")
    if reversal_path and os.path.exists(reversal_path):
        try:
            df = pl.read_parquet(reversal_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    if "rank" in matched.columns:
                        matched = matched.filter(pl.col("rank") <= 20)
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "逆势",
                            "detail": "逆势物种 V6d",
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    if not results:
        return None

    result_df = pl.DataFrame(results, schema={
        "symbol": pl.Utf8, "name": pl.Utf8, "date": pl.Utf8,
        "source": pl.Utf8, "detail": pl.Utf8, "close": pl.Float64,
    })

    # 按日期降序排列
    result_df = result_df.sort("date", descending=True)
    return result_df


def load_backtest_results() -> pl.DataFrame:
    """加载回测结果"""
    df = _safe_read_parquet(os.path.join(PATHS["reality"], "species_backtest_results.parquet"))
    return df if df is not None else pl.DataFrame()


def load_combo_events() -> pl.DataFrame:
    """加载组合事件注册表"""
    df = _safe_read_parquet(os.path.join(PATHS["events_combo"], "combo_events.parquet"))
    return df if df is not None else pl.DataFrame()


def load_single_events_summary() -> pl.DataFrame:
    """加载单事件摘要统计"""
    events_dir = PATHS["events_single"]
    if not os.path.exists(events_dir):
        return pl.DataFrame()

    try:
        all_dirs = []
        for year_dir in sorted(os.listdir(events_dir)):
            year_path = os.path.join(events_dir, year_dir)
            if not os.path.isdir(year_path) or not year_dir.startswith("year="):
                continue
            for month_dir in sorted(os.listdir(year_path)):
                month_path = os.path.join(year_path, month_dir)
                if not os.path.isdir(month_path) or not month_dir.startswith("month="):
                    continue
                data_file = os.path.join(month_path, "data.parquet")
                if os.path.exists(data_file):
                    all_dirs.append(data_file)

        if not all_dirs:
            return pl.DataFrame()

        recent_dirs = all_dirs[-2:]
        dfs = []
        for data_file in recent_dirs:
            try:
                df = pl.read_parquet(data_file)
                dfs.append(df)
            except Exception:
                pass

        if not dfs:
            return pl.DataFrame()

        all_events = pl.concat(dfs)

        if all(c in all_events.columns for c in ["factor_id", "transition_id"]):
            summary = (
                all_events.with_columns(
                    (pl.col("factor_id") + "_" + pl.col("transition_id")).alias("event_name")
                )
                .group_by("event_name")
                .agg([
                    pl.len().alias("count"),
                    pl.col("factor_id").first().alias("factor_id"),
                    pl.col("transition_id").first().alias("transition_id"),
                ])
                .sort("count", descending=True)
            )
            return summary
        return all_events
    except Exception:
        return pl.DataFrame()
