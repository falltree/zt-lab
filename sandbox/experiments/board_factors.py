"""board_factors — 板块/指数 33因子趋势分析与趋势评分

用途: 当市场 regime 信号不可靠 (sideways/unknown, 指数无明确方向) 时,
  用行业/概念板块自身 33 因子的趋势强度来指导选股 (自下而上替代自上而下);
  16 个市场指数的 33 因子趋势同样可独立判断.

数据:
  - tdxraw/industry/*.txt   (128 行业, GBK, OHLCV, 2021-12 ~)
  - tdxraw/concept/*.txt    (270 概念, GBK, OHLCV, 2015-01 ~)
  - storage/factors/index_daily (16 指数 33 因子, 2015-01 ~)
  - storage/raw/index_daily     (16 指数 OHLCV, 2015-01 ~)

趋势评分 (0~1): 由板块/指数自身因子信号加权求和, 方向 = up/dn/side.
  ZLCC 筹码因子为个股专属 (基于买卖盘口资金流), 板块/指数层不参与评分.

纯函数, 只依赖 polars.
"""
import polars as pl
from datetime import date, datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path("/home/falltree/zt-lab")
INDEX_FACTOR_DIR = PROJECT_ROOT / "storage" / "factors" / "index_daily"
INDEX_RAW_DIR = PROJECT_ROOT / "storage" / "raw" / "index_daily"
TDX_INDUSTRY_DIR = Path("/home/falltree/tdxraw/industry")
TDX_CONCEPT_DIR = Path("/home/falltree/tdxraw/concept")
# 板块/指数 33因子趋势评分 磁盘持久缓存 (计算开销大, 避免每次点击日期重算)
# 缓存文件带源数据 mtime 签名, 源数据变化自动失效重建
TREND_SCORE_CACHE_DIR = PROJECT_ROOT / "storage" / "cache" / "board_trend"

# 板块 OHLCV 解析缓存 (tdx txt 静态文件, 不变)
_BOARD_OHLCV_CACHE = {}     # key: kind -> pl.DataFrame(board_code, date, open, high, low, close, volume, amount)
_BOARD_FACTOR_CACHE = {}    # key: kind -> pl.DataFrame(board_code, date, +33因子)
_INDEX_FACTOR_CACHE = {}    # key: "all" -> 指数 33 因子 long
_TREND_SCORE_CACHE = {}     # key: kind -> 板块全历史趋势评分 long

# 趋势评分信号权重 (总和 1.05, 最终 clip 0~1)
TREND_WEIGHTS = {
    "ma_align_up": 0.20,   # close>ma20>ma60 均线多头
    "adx_gt25":    0.15,   # ADX>25 趋势确认
    "pdi_gt_mdi":  0.10,   # PDI>MDI 多方主导
    "macd_bull":   0.10,   # dif>dea MACD 多头
    "dif_rising":  0.10,   # dif 较5日前走强
    "rsi_mid":     0.10,   # 50<rsi2<75 强势区未超买
    "kdj_bull":    0.05,   # k>d KDJ 金叉态
    "cci_pos":     0.05,   # cci>0 价格高于统计中枢
    "bb_pos":      0.05,   # 收盘位于布林带中上轨
    "ret5_pos":    0.05,   # 5日动量为正
    "ret20_pos":   0.05,   # 20日动量为正
    "vol_expand":  0.05,   # 放量 (vol>mavol5)
}

SCORE_THRESH_UP = 0.55   # >= 且多头排列 → 趋势向上
SCORE_THRESH_DN = 0.40   # <= 且空头排列 → 趋势向下


def _list_files(base_dir: Path) -> list:
    if not base_dir.exists():
        return []
    return sorted(str(p) for p in base_dir.glob("**/*.parquet"))


# ===================================================================
# 0. 磁盘持久缓存 (源数据 mtime 签名, 源数据变化自动失效重建)
# ===================================================================
import hashlib


def _dir_mtime_sig(paths) -> str:
    """源目录/文件集合的 (文件名, mtime) 签名, 任一变化则签名改变"""
    parts = []
    if isinstance(paths, (list, tuple)):
        items = paths
    else:
        items = [paths]
    for p in items:
        p = Path(p)
        if p.is_dir():
            files = sorted(p.glob("*.txt")) + sorted(p.glob("**/*.parquet"))
        else:
            files = [p]
        for f in files:
            try:
                parts.append(f"{f.name}:{int(f.stat().st_mtime)}")
            except OSError:
                pass
    return hashlib.md5("|".join(parts).encode()).hexdigest()


def _disk_cached(name: str, sig: str) -> pl.DataFrame:
    """读取磁盘缓存 long 表, 回退空表"""
    path = TREND_SCORE_CACHE_DIR / f"{name}_{sig}.parquet"
    try:
        if path.exists():
            return pl.read_parquet(path)
    except Exception:
        pass
    return pl.DataFrame()


def _disk_store(name: str, sig: str, df: pl.DataFrame) -> None:
    """写磁盘缓存 (原子: 先写临时再 rename)"""
    TREND_SCORE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TREND_SCORE_CACHE_DIR / f".{name}_{sig}.tmp"
    final = TREND_SCORE_CACHE_DIR / f"{name}_{sig}.parquet"
    try:
        df.write_parquet(tmp)
        tmp.replace(final)
    except Exception:
        pass


def _latest_disk_cache(name: str) -> pl.DataFrame:
    """回退读取该 name 最近一次成功落盘缓存 (忽略签名).

    用于: 数据更新中途源文件不完整导致全量重算失败时, 退回最近一次成功结果,
    保证 Web 常驻进程任何时候返回非空表, 避免 valid columns: [] 崩溃.
    """
    try:
        files = sorted(
            TREND_SCORE_CACHE_DIR.glob(f"{name}_*.parquet"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        for f in files:
            try:
                df = pl.read_parquet(f)
                if not df.is_empty():
                    return df
            except Exception:
                continue
    except Exception:
        pass
    return pl.DataFrame()


def _cleanup_caches(max_files: int = 400):
    """清理过期缓存: 保留最新 max_files 个, 删除旧文件 (防止磁盘膨胀)"""
    try:
        files = sorted(TREND_SCORE_CACHE_DIR.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files[max_files:]:
            f.unlink(missing_ok=True)
    except Exception:
        pass


def _recompute_trend(kind: str, sig: str):
    """重建某 kind 板块趋势评分并作为默认真实源: 返回 refresh 标记"""
    fac = compute_board_factors(kind)
    if fac.is_empty():
        return None
    fac = _add_trend_signals(fac)
    out = _compute_score(fac, "board_code")
    _disk_store(f"board_{kind}", sig, out)
    return out


def _recompute_index_trend(sig: str):
    fac = compute_index_factors()
    if fac.is_empty():
        return None
    names = None
    raw_files = _list_files(INDEX_RAW_DIR)
    if raw_files:
        names = pl.scan_parquet(raw_files).select(["index_code", "index_name"]).unique().collect()
    fac = _add_trend_signals(fac)
    out = _compute_score(fac, "index_code")
    if names is not None and not names.is_empty():
        out = out.join(names, on="index_code", how="left")
    _disk_store("index", sig, out)
    return out


# ===================================================================
# 1. 板块日线 OHLCV + 33 因子
# ===================================================================

def _parse_board_daily_txt(path: Path) -> list:
    """解析板块日线 txt (GBK): 返回 [(date, open, high, low, close, volume, amount)]"""
    rows = []
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        for i, line in enumerate(f):
            if i < 2:
                continue  # 跳过 代码名称周期复权 + 表头 两行
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            try:
                d = datetime.strptime(parts[0].strip(), "%Y/%m/%d").date()
                o, h, lo, c = (float(x) for x in parts[1:5])
                v = float(parts[5]) if parts[5] else 0.0
                a = float(parts[6]) if len(parts) > 6 and parts[6] else 0.0
                rows.append((d, o, h, lo, c, v, a))
            except Exception:
                continue
    return rows


def load_board_ohlcv(kind: str, dmin=None, dmax=None) -> pl.DataFrame:
    """板块日线 OHLCV long (board_code, date, open, high, low, close, volume, amount)

    kind: 'industry'(128) | 'concept'(270)
    """
    if kind in _BOARD_OHLCV_CACHE:
        df = _BOARD_OHLCV_CACHE[kind]
    else:
        ddir = TDX_INDUSTRY_DIR if kind == "industry" else TDX_CONCEPT_DIR
        series = {}
        for tf in sorted(ddir.glob("*.txt")):
            code = tf.stem.replace("SH#", "").replace("BJ#", "").strip()
            if not code.isdigit():
                continue
            rows = _parse_board_daily_txt(tf)
            if rows:
                series[code] = rows
        if not series:
            df = pl.DataFrame(schema={"board_code": pl.Utf8, "date": pl.Date,
                                      "open": pl.Float64, "high": pl.Float64,
                                      "low": pl.Float64, "close": pl.Float64,
                                      "volume": pl.Float64, "amount": pl.Float64})
        else:
            all_rows = []
            for code, rows in series.items():
                for r in rows:
                    all_rows.append((code,) + r)
            df = pl.DataFrame(all_rows, schema=["board_code", "date", "open", "high",
                                                "low", "close", "volume", "amount"],
                              orient="row").sort(["board_code", "date"])
        _BOARD_OHLCV_CACHE[kind] = df
    if dmin is not None or dmax is not None:
        df = df.filter(
            ((pl.col("date") >= dmin) if dmin is not None else pl.lit(True))
            & ((pl.col("date") <= dmax) if dmax is not None else pl.lit(True)))
    return df


def compute_board_factors(kind: str, dmax=None) -> pl.DataFrame:
    """板块 33 因子 (与 CS 同口径: 通达信公式, 在板块自身序列上逐板块计算)

    Returns: (board_code, date, +33因子)
    因子: pdi/mdi/adx, qd/sd/zd, zl1/zl2/zl3/zl6/zl12, rsi1/2/3, k/d/j,
          cci, adtm, vol/mavol5/mavol35, mb/ub/lb/bb/band_width, dif/dea/macd,
          辅助: ma5/ma20/ma60
    """
    cache_key = (kind, dmax)
    if cache_key in _BOARD_FACTOR_CACHE:
        return _BOARD_FACTOR_CACHE[cache_key]
    df = load_board_ohlcv(kind, None, dmax)
    if df.is_empty():
        return pl.DataFrame()
    out = _compute_factor_set(df).select(
        ["board_code", "date", "close",
         "pdi", "mdi", "adx", "qd", "sd", "zd",
         "zl1", "zl2", "zl3", "zl6", "zl12",
         "rsi1", "rsi2", "rsi3", "k", "d", "j",
         "cci", "adtm", "vol", "mavol5", "mavol35",
         "mb", "ub", "lb", "bb", "band_width",
         "dif", "dea", "macd", "ma5", "ma20", "ma60"])
    _BOARD_FACTOR_CACHE[cache_key] = out
    return out


def _compute_factor_set(df: pl.DataFrame) -> pl.DataFrame:
    """33 因子向量化计算 (逐板块 rolling, 无泄漏)

    SMA 递归 Y=(X+(N-1)Y')/N 用 ewm_mean(alpha=1/N, adjust=False) 等价实现;
    EMA 用 ewm_mean(alpha=2/(N+1), adjust=False).
    """
    g = pl.col("board_code")
    df = df.sort(["board_code", "date"])

    # --- 基础: 均线 + 动量 ---
    df = df.with_columns([
        pl.col("close").rolling_mean(5, min_periods=1).over(g).alias("ma5"),
        pl.col("close").rolling_mean(20, min_periods=1).over(g).alias("ma20"),
        pl.col("close").rolling_mean(60, min_periods=1).over(g).alias("ma60"),
        (pl.col("close") / pl.col("close").shift(1).over(g) - 1.0).alias("_ret1"),
    ])

    # --- DMI (pdi/mdi/adx): TR=MAX(H-L,|H-refC|,|L-refC|), +DM/-DM, 14日求和 ---
    df = df.with_columns([
        pl.max_horizontal([pl.col("high") - pl.col("low"),
                           (pl.col("high") - pl.col("close").shift(1).over(g)).abs(),
                           (pl.col("low") - pl.col("close").shift(1).over(g)).abs()]).alias("tr"),
        (pl.col("high") - pl.col("high").shift(1).over(g)).alias("hd"),
        (pl.col("low").shift(1).over(g) - pl.col("low")).alias("ld"),
    ])
    df = df.with_columns([
        pl.when((pl.col("hd") > 0) & (pl.col("hd") > pl.col("ld"))).then(pl.col("hd")).otherwise(0.0).alias("dm_plus"),
        pl.when((pl.col("ld") > 0) & (pl.col("ld") > pl.col("hd"))).then(pl.col("ld")).otherwise(0.0).alias("dm_minus"),
    ])
    df = df.with_columns([
        pl.col("tr").rolling_sum(14, min_periods=1).over(g).alias("tr_sum"),
        pl.col("dm_plus").rolling_sum(14, min_periods=1).over(g).alias("dm_plus_sum"),
        pl.col("dm_minus").rolling_sum(14, min_periods=1).over(g).alias("dm_minus_sum"),
    ])
    df = df.with_columns([
        (100.0 * pl.col("dm_plus_sum") / pl.col("tr_sum").clip(1e-9)).alias("pdi"),
        (100.0 * pl.col("dm_minus_sum") / pl.col("tr_sum").clip(1e-9)).alias("mdi"),
        (100.0 * (pl.col("dm_plus_sum") - pl.col("dm_minus_sum")).abs()
         / (pl.col("dm_plus_sum") + pl.col("dm_minus_sum")).clip(1e-9)).alias("dx"),
    ])
    df = df.with_columns(pl.col("dx").rolling_mean(6, min_periods=1).over(g).alias("adx"))

    # --- RSI (SMA递归) ---
    delta = pl.col("close") - pl.col("close").shift(1).over(g)
    df = df.with_columns([
        pl.when(delta > 0).then(delta).otherwise(0.0).alias("_up"),
        delta.abs().alias("_absd"),
    ])
    for n, k in ((6, "rsi1"), (12, "rsi2"), (24, "rsi3")):
        up_sma = pl.col("_up").ewm_mean(alpha=1.0 / n, adjust=False).over(g)
        abs_sma = pl.col("_absd").ewm_mean(alpha=1.0 / n, adjust=False).over(g)
        df = df.with_columns((100.0 * up_sma / abs_sma.clip(1e-9)).alias(k))

    # --- MACD ---
    df = df.with_columns([
        pl.col("close").ewm_mean(alpha=2.0 / 13, adjust=False).over(g).alias("ema12"),
        pl.col("close").ewm_mean(alpha=2.0 / 27, adjust=False).over(g).alias("ema26"),
    ])
    df = df.with_columns((pl.col("ema12") - pl.col("ema26")).alias("dif"))
    df = df.with_columns(
        pl.col("dif").ewm_mean(alpha=2.0 / 10, adjust=False).over(g).alias("dea"))
    df = df.with_columns((2.0 * (pl.col("dif") - pl.col("dea"))).alias("macd"))

    # --- KDJ ---
    df = df.with_columns([
        pl.col("low").rolling_min(9, min_periods=1).over(g).alias("llv9"),
        pl.col("high").rolling_max(9, min_periods=1).over(g).alias("hhv9"),
    ])
    df = df.with_columns(
        (100.0 * (pl.col("close") - pl.col("llv9")) / (pl.col("hhv9") - pl.col("llv9")).clip(1e-9)).alias("rsv"))
    df = df.with_columns([
        pl.col("rsv").ewm_mean(alpha=1.0 / 3, adjust=False).over(g).alias("k"),
    ])
    df = df.with_columns([
        pl.col("k").ewm_mean(alpha=1.0 / 3, adjust=False).over(g).alias("d"),
    ])
    df = df.with_columns((3.0 * pl.col("k") - 2.0 * pl.col("d")).alias("j"))

    # --- CCI ---
    df = df.with_columns(((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0).alias("typ"))
    df = df.with_columns([
        pl.col("typ").rolling_mean(14, min_periods=1).over(g).alias("typ_ma"),
        pl.col("typ").rolling_std(14, min_periods=1).over(g).alias("typ_std"),
    ])
    df = df.with_columns(
        (1000.0 * (pl.col("typ") - pl.col("typ_ma")) / (15.0 * pl.col("typ_std").clip(1e-9))).alias("cci"))

    # --- ADTM ---
    df = df.with_columns(pl.col("open").shift(1).over(g).alias("ref_open"))
    df = df.with_columns([
        pl.when((pl.col("high") - pl.col("open")) > (pl.col("open") - pl.col("ref_open"))).then(
            pl.col("high") - pl.col("open")).otherwise(0.0).alias("dtm"),
        pl.when((pl.col("open") - pl.col("low")) > (pl.col("ref_open") - pl.col("open"))).then(
            pl.col("open") - pl.col("low")).otherwise(0.0).alias("dbm"),
    ])
    df = df.with_columns([
        pl.col("dtm").rolling_sum(23, min_periods=1).over(g).alias("stm"),
        pl.col("dbm").rolling_sum(23, min_periods=1).over(g).alias("sbm"),
    ])
    df = df.with_columns(
        pl.when(pl.col("stm") > pl.col("sbm")).then((pl.col("stm") - pl.col("sbm")) / pl.col("stm").clip(1e-9))
        .when(pl.col("stm") < pl.col("sbm")).then((pl.col("stm") - pl.col("sbm")) / pl.col("sbm").clip(1e-9))
        .otherwise(0.0).alias("adtm"))

    # --- VOL ---
    df = df.with_columns([
        pl.col("volume").alias("vol"),
        pl.col("volume").rolling_mean(5, min_periods=1).over(g).alias("mavol5"),
        pl.col("volume").rolling_mean(35, min_periods=1).over(g).alias("mavol35"),
    ])

    # --- BOLL ---
    df = df.with_columns([
        pl.col("close").rolling_mean(20, min_periods=1).over(g).alias("mb"),
        pl.col("close").rolling_std(20, min_periods=1).over(g).alias("_std"),
    ])
    df = df.with_columns([
        (pl.col("mb") + 2.0 * pl.col("_std")).alias("ub"),
        (pl.col("mb") - 2.0 * pl.col("_std")).alias("lb"),
    ])
    df = df.with_columns([
        ((pl.col("close") - pl.col("lb")) / (pl.col("ub") - pl.col("lb")).clip(1e-9)).alias("bb"),
        (100.0 * (pl.col("ub") - pl.col("lb")) / pl.col("mb").clip(1e-9)).alias("band_width"),
    ])

    # --- DXQR (qd/sd/zd): SMA(3) 递归 ---
    df = df.with_columns([
        pl.when(pl.col("_ret1") > 0).then(pl.col("_ret1")).otherwise(0.0).alias("_up3"),
        pl.when(pl.col("_ret1") <= 0).then((-pl.col("_ret1")).abs()).otherwise(0.0).alias("_dn3"),
    ])
    df = df.with_columns([
        pl.col("_up3").ewm_mean(alpha=1.0 / 3, adjust=False).over(g).alias("up_sma"),
        pl.col("_dn3").ewm_mean(alpha=1.0 / 3, adjust=False).over(g).alias("dn_sma"),
    ])
    df = df.with_columns(
        (100.0 * pl.col("up_sma") / (pl.col("up_sma") + pl.col("dn_sma")).clip(1e-9)).alias("qd"))
    df = df.with_columns([
        pl.col("low").rolling_min(27, min_periods=1).over(g).alias("llv27"),
        pl.col("high").rolling_max(27, min_periods=1).over(g).alias("hhv27"),
    ])
    df = df.with_columns(
        (100.0 * (pl.col("close") - pl.col("llv27")) / (pl.col("hhv27") - pl.col("llv27")).clip(1e-9)).alias("var26"))
    df = df.with_columns(pl.col("var26").ewm_mean(alpha=1.0 / 3, adjust=False).over(g).alias("sd"))
    df = df.with_columns(pl.col("sd").ewm_mean(alpha=1.0 / 3, adjust=False).over(g).alias("zd"))

    # --- ZLCC (主力筹码: 资金流累计, 板块层弱化但保留 33 因子完整) ---
    df = df.with_columns([
        ((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0).alias("_jj"),
        pl.when(pl.col("high") == pl.col("low")).then(4.0).otherwise(pl.col("high") - pl.col("low")).alias("_spread"),
    ])
    df = df.with_columns([
        (pl.col("amount") / pl.col("_spread")).alias("_qj0"),
        pl.min_horizontal(["open", "close"]).alias("_min_oc"),
        pl.max_horizontal(["open", "close"]).alias("_max_oc"),
    ])
    df = df.with_columns(
        ((pl.col("_qj0") * (pl.col("_min_oc") - pl.col("low"))
          + pl.col("_qj0") * (pl.col("_jj") - pl.col("_min_oc"))
          - pl.col("_qj0") * (pl.col("_max_oc") - pl.col("_jj"))
          - pl.col("_qj0") * (pl.col("high") - pl.col("_max_oc"))) / 10000.0).alias("_dt"))
    for n, k in ((22, "zl1"), (44, "zl2"), (66, "zl3"), (135, "zl6"), (250, "zl12")):
        df = df.with_columns(pl.col("_dt").rolling_sum(n, min_periods=1).over(g).alias(k))

    return df


def compute_index_factors() -> pl.DataFrame:
    """16 指数 33 因子 + 辅助动量 (直接读已算好的 factors/index_daily + raw 补动量)"""
    if _INDEX_FACTOR_CACHE:
        return _INDEX_FACTOR_CACHE["all"]
    files = _list_files(INDEX_FACTOR_DIR)
    if not files:
        return pl.DataFrame()
    fac = pl.scan_parquet(files).select(
        ["date", "index_code", "pdi", "mdi", "adx", "qd", "sd", "zd",
         "zl1", "zl2", "zl3", "zl6", "zl12", "rsi1", "rsi2", "rsi3",
         "k", "d", "j", "cci", "adtm", "vol", "mavol5", "mavol35",
         "mb", "ub", "lb", "bb", "band_width", "dif", "dea", "macd"]
    ).collect().sort(["index_code", "date"])
    # raw 补 ma20/ma60/ret5/ret20
    raw_files = _list_files(INDEX_RAW_DIR)
    raw = pl.scan_parquet(raw_files).select(["date", "index_code", "close"]).collect() \
        if raw_files else pl.DataFrame()
    if raw.is_empty():
        fac = fac.with_columns([
            pl.lit(None, pl.Float64).alias("ma20"),
            pl.lit(None, pl.Float64).alias("ma60"),
            pl.lit(None, pl.Float64).alias("ret5"),
            pl.lit(None, pl.Float64).alias("ret20"),
        ])
    else:
        raw = raw.sort(["index_code", "date"]).with_columns([
            pl.col("close").rolling_mean(20).over("index_code").alias("ma20"),
            pl.col("close").rolling_mean(60).over("index_code").alias("ma60"),
            (pl.col("close") / pl.col("close").shift(5).over("index_code") - 1.0).alias("ret5"),
            (pl.col("close") / pl.col("close").shift(20).over("index_code") - 1.0).alias("ret20"),
        ]).select(["date", "index_code", "close", "ma20", "ma60", "ret5", "ret20"])
        fac = fac.join(raw, on=["date", "index_code"], how="left")
    _INDEX_FACTOR_CACHE["all"] = fac
    return fac


# ===================================================================
# 2. 趋势评分 (板块/指数通用)
# ===================================================================

def _add_trend_signals(df: pl.DataFrame) -> pl.DataFrame:
    """为因子表加布尔信号列 + ret5/ret20 (若缺)"""
    if "ret5" not in df.columns:
        df = df.with_columns((pl.col("close") / pl.col("close").shift(5) - 1.0).alias("ret5"))
    if "ret20" not in df.columns:
        df = df.with_columns((pl.col("close") / pl.col("close").shift(20) - 1.0).alias("ret20"))
    return df.with_columns([
        ((pl.col("close") > pl.col("ma20")) & (pl.col("ma20") > pl.col("ma60"))).alias("_ma_align_up"),
        ((pl.col("close") < pl.col("ma20")) & (pl.col("ma20") < pl.col("ma60"))).alias("_ma_align_dn"),
        (pl.col("adx") > 25).alias("_adx_gt25"),
        (pl.col("pdi") > pl.col("mdi")).alias("_pdi_gt_mdi"),
        (pl.col("dif") > pl.col("dea")).alias("_macd_bull"),
        (pl.col("dif") > pl.col("dif").shift(5)).alias("_dif_rising"),
        ((pl.col("rsi2") > 50) & (pl.col("rsi2") < 75)).alias("_rsi_mid"),
        (pl.col("k") > pl.col("d")).alias("_kdj_bull"),
        (pl.col("cci") > 0).alias("_cci_pos"),
        (pl.col("bb") > 0.5).alias("_bb_pos"),
        (pl.col("ret5") > 0).alias("_ret5_pos"),
        (pl.col("ret20") > 0).alias("_ret20_pos"),
        (pl.col("vol") > pl.col("mavol5")).alias("_vol_expand"),
    ])


def _compute_score(df: pl.DataFrame, code_col: str) -> pl.DataFrame:
    """由信号列加权得 trend_score (0~1) + trend_dir (up/dn/side)

    df 需已含 _add_trend_signals 的布尔列, 按 code_col 分组处理 (shift 用).
    """
    sig_cols = list(TREND_WEIGHTS.keys())
    # 布尔 → 0/1, 缺失视为 0
    expr_score = sum(
        (pl.col(f"_{c}").fill_null(False).cast(pl.Float64) * w)
        for c, w in TREND_WEIGHTS.items()
    ).alias("_score_raw")
    out = df.with_columns(expr_score).with_columns(
        pl.col("_score_raw").clip(0.0, 1.0).alias("trend_score")
    ).with_columns(
        pl.when((pl.col("_ma_align_up").fill_null(False)) & (pl.col("trend_score") >= SCORE_THRESH_UP))
        .then(pl.lit("up"))
        .when((pl.col("_ma_align_dn").fill_null(False)) & (pl.col("trend_score") <= SCORE_THRESH_DN))
        .then(pl.lit("dn"))
        .otherwise(pl.lit("side")).alias("trend_dir")
    )
    # 信号依据摘要 (命中的信号名列表)
    hit = pl.concat_list([pl.when(pl.col(f"_{c}").fill_null(False)).then(pl.lit(c)).otherwise(pl.lit(None, pl.Utf8))
                          for c in sig_cols]).list.drop_nulls().list.join(",")
    out = out.with_columns(hit.alias("trend_evidence"))
    return out.select([code_col, "date", "close", "trend_score", "trend_dir", "trend_evidence"])


def board_trend_score(kind: str, target_date=None, warmup_days: int = 160) -> pl.DataFrame:
    """板块每日趋势评分 long (board_code, date, trend_score, trend_dir, trend_evidence)

    target_date: 若给, 只返回该日 (评分按全历史计算, 无前视).

    每日数据更新兼容 (根治"Web 常驻进程吃旧缓存/拿到空表"):
      每次调用都以源文件 (行业/概念 txt) 的 mtime 签名校验数据是否更新;
      签名变了 → 自动重算并重新落盘, 保证 Web 每次都能看到最新日期;
      重算失败 (更新中途源文件不完整) → 回退最近一次成功落盘缓存, 保证非空不崩.
    """
    ddir = TDX_INDUSTRY_DIR if kind == "industry" else TDX_CONCEPT_DIR
    try:
        files = sorted(ddir.glob("*.txt"))
    except OSError:
        files = []
    sig = _dir_mtime_sig(files) if files else _dir_mtime_sig(ddir)

    cached = _TREND_SCORE_CACHE.get(kind)
    if cached is not None and cached[1] == sig:
        out = cached[0]
    else:
        out = _disk_cached(f"board_{kind}", sig)
        if out.is_empty():
            out = _recompute_trend(kind, sig)
            if out is None or out.is_empty():
                out = _latest_disk_cache(f"board_{kind}")
        out = pl.DataFrame() if out is None else out
        _TREND_SCORE_CACHE[kind] = (out, sig)
        _cleanup_caches()
    if out is None or out.is_empty():
        return pl.DataFrame()
    if target_date is not None:
        out = out.filter(pl.col("date") == target_date)
    return out


def index_trend_score(target_date=None) -> pl.DataFrame:
    """16 指数每日趋势评分 long (index_code, index_name, date, trend_score, trend_dir, trend_evidence)"""
    sig = _dir_mtime_sig([INDEX_FACTOR_DIR, INDEX_RAW_DIR])
    cached = _TREND_SCORE_CACHE.get("all")
    if cached is not None and cached[1] == sig:
        out = cached[0]
    else:
        out = _disk_cached("index", sig)
        if out.is_empty():
            out = _recompute_index_trend(sig)
            if out is None or out.is_empty():
                out = _latest_disk_cache("index")
        out = pl.DataFrame() if out is None else out
        _TREND_SCORE_CACHE["all"] = (out, sig)
        _cleanup_caches()
    if out is None or out.is_empty():
        return pl.DataFrame()
    if target_date is not None:
        out = out.filter(pl.col("date") == target_date)
    return out


# ===================================================================
# 3. regime 可靠性 + 板块趋势选股
# ===================================================================

def market_regime_reliability(target_date) -> dict:
    """regime 信号可靠性判断

    可靠: bull/bear/panic (指数有明确方向)
    不可靠: sideways (指数无趋势) / unknown → 此时启用板块趋势选股
    """
    from sandbox.experiments.board_context import compute_index_regime
    if isinstance(target_date, str):
        target_date = date.fromisoformat(target_date)
    reg = compute_index_regime(target_date, target_date)
    regime = reg["regime"].first() if not reg.is_empty() else "unknown"
    reliable = regime in ("bull", "bear", "panic")
    return {"regime": regime, "reliable": reliable,
            "reason": ("指数方向明确" if reliable else "指数无明确趋势(震荡/未知), 启用板块趋势选股")}


def top_trend_boards(kind: str, target_date, top_n: int = 15) -> pl.DataFrame:
    """某日趋势最强的板块 (up 优先, 按 trend_score 降序)"""
    sc = board_trend_score(kind, target_date)
    if sc.is_empty():
        return pl.DataFrame()
    from sandbox.experiments.board_context import load_members
    members = load_members(kind)
    if not members.is_empty():
        m = members.select(["board_code", "board_name"]).unique()
        sc = sc.join(m, on="board_code", how="left")
    sc = sc.sort(["trend_dir", "trend_score"], descending=True)
    return sc.head(top_n)


# ===================================================================
# 4. 辅助: 板块趋势与个股联动 (为 pattern_advisor 提供板块趋势列)
# ===================================================================

def add_board_trend_to(df: pl.DataFrame) -> pl.DataFrame:
    """为个股 df(symbol, date) 附加所属板块趋势列:
      ind_trend_score / ind_trend_dir / con_trend_score / con_trend_dir

    取个股所属板块中 trend_score 最高者 (与 board_context 同口径).
    用于 regime 不可靠时的自下而上选股.
    """
    if df.is_empty():
        return df
    dmin, dmax = df["date"].min(), df["date"].max()
    res = df.with_columns(pl.col("symbol").str.split("#").list.last().str.slice(0, 6).alias("_s"))
    for kind, pref in (("industry", "ind"), ("concept", "con")):
        members = None
        try:
            from sandbox.experiments.board_context import load_members
            members = load_members(kind)
        except Exception:
            members = None
        if members is None or members.is_empty():
            continue
        sc = board_trend_score(kind)
        if sc.is_empty():
            continue
        sc = sc.filter((pl.col("date") >= dmin) & (pl.col("date") <= dmax))
        m = members.select(["board_code", "symbol"]).unique()
        joined = sc.join(m, on="board_code", how="inner") \
                   .sort(["symbol", "date", "trend_score"], descending=[False, False, True]) \
                   .group_by(["symbol", "date"], maintain_order=True).agg(
                       pl.first("trend_score").alias(f"{pref}_trend_score"),
                       pl.first("trend_dir").alias(f"{pref}_trend_dir"))
        res = res.join(joined, left_on=["_s", "date"], right_on=["symbol", "date"], how="left")
    return res.drop("_s")


def maybe():
    """占位避免误 import 副作用"""
