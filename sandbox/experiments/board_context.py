"""board_context — 板块上下文: 指数驱动 regime + 行业/概念板块势能

三层市场视角整合 (pattern_advisor 增强):
  1. 大盘层: 用上证指数/沪深300 均线+动量计算 regime (panic/bear/bull/sideways)
  2. 板块层: 通过 industry_members/concept_members 反查个股所属板块,
            关联 facts 相对强度, 得板块势能分位
  3. 个股层: 原有 12 形态 (pattern_advisor 判定)

板块势能作为置信度加权乘数 (不改 action):
  - 强势板块 → 买入/持股置信度上调
  - 弱势板块 → 置信度下调

数据:
  - storage/raw/index_daily        (index_code/index_name/OHLC)
  - storage/market/industry_facts  (date, industry_code, ret_5d/20d, relative_strength)
  - storage/market/concept_facts   (date, concept_code, ret_5d/20d, heat_score)
  - storage/metadata/industry_members / concept_members (date, *_code, code)

纯函数, 只依赖 polars.
"""
import hashlib
import json
import polars as pl
from datetime import date, datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path("/home/falltree/zt-lab")
INDEX_RAW_DIR = PROJECT_ROOT / "storage" / "raw" / "index_daily"
INDUSTRY_FACTS_DIR = PROJECT_ROOT / "storage" / "market" / "industry_facts"
CONCEPT_FACTS_DIR = PROJECT_ROOT / "storage" / "market" / "concept_facts"
INDUSTRY_MEMBERS_DIR = PROJECT_ROOT / "storage" / "metadata" / "industry_members"
CONCEPT_MEMBERS_DIR = PROJECT_ROOT / "storage" / "metadata" / "concept_members"
TDX_BK_DIR = Path("/home/falltree/tdxraw/bk")
# 通达信板块成分快照 (板块代码,板块名,股票代码,股票名)
TDX_INDUSTRY_TXT = TDX_BK_DIR / "行业板块.txt"
TDX_CONCEPT_TXT = TDX_BK_DIR / "概念板块.txt"

# 每日板块决策报告磁盘持久缓存 (计算开销大, 避免每次点击日期重算)
REPORT_CACHE_DIR = PROJECT_ROOT / "storage" / "cache" / "board_report"

# 指数驱动 regime 用上证指数 (999999), 备选沪深300 (000300)
TOP_INDEX = "999999"
FALLBACK_INDEX = "000300"

# 板块日线解析缓存 (tdx txt 静态文件, 不变), 避免每次调用重新解析
_BOARD_CLOSE_CACHE = {}   # key: kind -> pl.DataFrame(board_code, date, close)
_BOARD_DATE_CACHE = {}    # key: (kind, dmax) -> board_strength_upto 结果


def _list_files(base_dir: Path) -> list:
    if not base_dir.exists():
        return []
    return sorted(str(p) for p in base_dir.glob("**/*.parquet"))


def norm_symbols(series) -> list:
    """把 symbol 归一为 6 位代码 (兼容 SH#6位 / 6位 / 8位后缀)"""
    out = set()
    for s in series:
        s = str(s)
        core = s.split("#")[-1][:6]
        if core.isdigit():
            out.add(core.zfill(6))
    return sorted(out)


def _dir_mtime_sig(paths) -> str:
    """源目录集合的 (文件名, mtime) 签名, 任一变化则签名改变"""
    parts = []
    for base in paths:
        base = Path(base)
        files = sorted(base.glob("*.txt")) + sorted(base.glob("**/*.parquet"))
        for f in files:
            try:
                parts.append(f"{f.name}:{int(f.stat().st_mtime)}")
            except OSError:
                pass
    return hashlib.md5("|".join(parts).encode()).hexdigest()


def _report_cache_payload(report: dict) -> dict:
    """把报告 dict 的 polars 表序列化为可 JSON 的 payload (只留页面所需列)"""
    def _tbl(t):
        if t is None or t.is_empty():
            return None
        cols = [c for c in ("board_code", "board_name", "strength", "q",
                            "buy_n", "sell_n", "hold_n", "wait_n", "total_n") if c in t.columns]
        return t.select(cols).to_dicts()
    return {
        "regime": report.get("regime"),
        "index_close": report.get("index_close"),
        "index_ret5": report.get("index_ret5"),
        "industry": _tbl(report.get("industry")),
        "concept": _tbl(report.get("concept")),
    }


def _report_from_payload(p: dict) -> dict:
    cols = ["board_code", "board_name", "strength", "q", "buy_n", "sell_n", "hold_n", "wait_n", "total_n"]
    def _df(rows):
        if not rows:
            return pl.DataFrame(schema={c: (pl.Float64 if c in ("strength", "q") else pl.Int64)
                                        if c in ("buy_n", "sell_n", "hold_n", "wait_n", "total_n") else
                                        pl.Float64 for c in cols})
        return pl.DataFrame(rows, schema={c: (pl.Float64 if c in ("strength", "q") else pl.Utf8)
                                          if c in ("board_code", "board_name") else
                                          pl.Float64 if c in ("strength", "q") else pl.Int64
                                          for c in cols})
    return {
        "regime": p.get("regime"),
        "index_close": p.get("index_close"),
        "index_ret5": p.get("index_ret5"),
        "industry": _df(p.get("industry")),
        "concept": _df(p.get("concept")),
    }


def _report_cache_path(date_str: str) -> Path:
    sig = _dir_mtime_sig([INDUSTRY_FACTS_DIR, CONCEPT_FACTS_DIR,
                          INDUSTRY_MEMBERS_DIR, CONCEPT_MEMBERS_DIR,
                          TDX_INDUSTRY_TXT, TDX_CONCEPT_TXT, INDEX_RAW_DIR,
                          Path("/home/falltree/tdxraw/industry"),
                          Path("/home/falltree/tdxraw/concept")])
    return REPORT_CACHE_DIR / f"{date_str}_{sig}.json"


def _report_cache_load(date_str: str) -> dict:
    path = _report_cache_path(date_str)
    try:
        if path.exists():
            return _report_from_payload(json.loads(path.read_text("utf-8")))
    except Exception:
        pass
    return None


def _report_cache_store(date_str: str, report: dict) -> None:
    REPORT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _report_cache_path(date_str)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(_report_cache_payload(report), ensure_ascii=False), "utf-8")
        tmp.replace(path)
    except Exception:
        pass


# ===================================================================
# 1. 指数驱动 regime
# ===================================================================

def load_index_series(start: date, end: date) -> pl.DataFrame:
    files = _list_files(INDEX_RAW_DIR)
    if not files:
        return pl.DataFrame()
    lf = pl.scan_parquet(files).select(["date", "index_code", "close"])
    df = lf.filter((pl.col("date") >= start) & (pl.col("date") <= end)).collect()
    return df.sort(["index_code", "date"]) if not df.is_empty() else pl.DataFrame()


def compute_index_regime(start: date, end: date) -> pl.DataFrame:
    """用上证指数 MA20/MA60 + ret5 计算每日 regime (无前视)

    panic: ret5<-3%; bear: ma20<ma60 & ret5<-1%; bull: ma20>ma60 & ret5>0; 其他 sideways.
    Returns: (date, regime)
    """
    ws = start - timedelta(days=60 * 2)  # 留足 MA60 warmup
    idx = load_index_series(ws, end)
    if idx.is_empty():
        return pl.DataFrame()
    sh = idx.filter(pl.col("index_code") == TOP_INDEX)
    if sh.is_empty():
        sh = idx.filter(pl.col("index_code") == FALLBACK_INDEX)
    if sh.is_empty():
        return pl.DataFrame()
    sh = sh.sort("date").with_columns([
        pl.col("close").rolling_mean(20).alias("ma20"),
        pl.col("close").rolling_mean(60).alias("ma60"),
        (pl.col("close") / pl.col("close").shift(5) - 1.0).alias("ret5"),
    ])
    regime = (
        pl.when(pl.col("ret5") < -0.03).then(pl.lit("panic"))
        .when((pl.col("ma20") > pl.col("ma60")) & (pl.col("ret5") > 0)).then(pl.lit("bull"))
        .when((pl.col("ma20") < pl.col("ma60")) & (pl.col("ret5") < -0.01)).then(pl.lit("bear"))
        .otherwise(pl.lit("sideways"))
    )
    out = sh.with_columns(regime.alias("regime")).select(["date", "regime"])
    if out.is_empty():
        return out
    return out.filter((pl.col("date") >= start) & (pl.col("date") <= end))


# ===================================================================
# 2. 板块势能 (行业 + 概念)
# ===================================================================

def load_members(kind: str) -> pl.DataFrame:
    """成分映射 long: (date, symbol, board_code, board_name)

    优先使用通达信板块成分快照 (tdxraw/bk/行业板块.txt / 概念板块.txt,
    当前全量快照), 备选 metadata members (仅覆盖一小段时间).
    tdx 快照无日期, 返回时补一个远早日期(无前视前提: 成分静态近似的边界日期,
    实际 join 时按股票-板块匹配, 不限成分日期).
    """
    tdx = _load_tdx_members(kind)
    if tdx is not None:
        return tdx
    # 备选: metadata members
    base = INDUSTRY_MEMBERS_DIR if kind == "industry" else CONCEPT_MEMBERS_DIR
    files = _list_files(base)
    if not files:
        return pl.DataFrame()
    code_col = "industry_code" if kind == "industry" else "concept_code"
    name_col = "industry_name" if kind == "industry" else "concept_name"
    dfs = []
    for f in files:
        try:
            d = pl.read_parquet(f)
            if not all(c in d.columns for c in ["date", code_col, name_col, "code"]):
                continue
            dfs.append(d.select(["date", code_col, name_col, "code"]))
        except Exception:
            continue
    if not dfs:
        return pl.DataFrame()
    df = pl.concat(dfs, how="diagonal_relaxed")
    return df.rename({code_col: "board_code", name_col: "board_name", "code": "symbol"}).with_columns(
        pl.col("symbol").str.zfill(6).alias("symbol")
    )


def _load_tdx_members(kind: str):
    """解析通达信板块成分 txt (板块代码,板块名,股票代码,股票名), GBK 编码.

    Returns: (date=NaT 固定, symbol, board_code, board_name)
    静态快照 → date 用一个不会命中回测过滤的占位值 (None), 并在 join 时忽略日期.
    """
    path = TDX_INDUSTRY_TXT if kind == "industry" else TDX_CONCEPT_TXT
    if not path.exists():
        return None
    rows = []
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) >= 3:
                code = parts[0].replace("SH", "").replace("BJ", "").strip()
                name = parts[1].strip()
                sym = parts[2].strip()
                if code.isdigit() and sym.isdigit():
                    rows.append((code, name, sym.zfill(6)))
    if not rows:
        return None
    df = pl.DataFrame(rows, schema=["board_code", "board_name", "symbol"],
                      orient="row").with_columns(
        pl.col("board_code").str.zfill(6).alias("board_code")
    )
    # 静态快照: date 置为占位 1970-01-01, join 时单独特殊处理(不看日期)
    return df


def load_facts(kind: str) -> pl.DataFrame:
    """板块势能事实: (date, board_code, strength)

    逐文件 read + select 兼容早期异构 schema (含额外列如 ret_1d).
    """
    base = INDUSTRY_FACTS_DIR if kind == "industry" else CONCEPT_FACTS_DIR
    files = _list_files(base)
    if not files:
        return pl.DataFrame()
    code_col = "industry_code" if kind == "industry" else "concept_code"
    strength_col = "relative_strength" if kind == "industry" else "heat_score"
    dfs = []
    for f in files:
        try:
            d = pl.read_parquet(f)
            if code_col not in d.columns or strength_col not in d.columns or "date" not in d.columns:
                continue
            dfs.append(d.select(["date", code_col, strength_col]))
        except Exception:
            continue
    if not dfs:
        return pl.DataFrame()
    df = pl.concat(dfs, how="diagonal_relaxed")
    df = df.rename({code_col: "board_code", strength_col: "strength"})
    return df.drop_nulls(["board_code", "strength"])


def board_strength_upto(kind: str, dmax, radius: int = 25) -> pl.DataFrame:
    """合并板块势能: 历史 market facts (到 2026-06) + tdxraw 板块日线实时强度

    facts 历史序列到约 2026-06-10, 之后 (实时分析) 需用 tdxraw 板块日线自算补齐.
    返回 (date, board_code, strength), 覆盖到 dmax (含 recent 空窗).

    kind: 'industry'(128) | 'concept'(板块日线)
    radius: recent 板块日线回溯交易日数, 用于算 ret_5d/20d
    """
    cache_key = (kind, dmax)
    if cache_key in _BOARD_DATE_CACHE:
        return _BOARD_DATE_CACHE[cache_key]
    facts = load_facts(kind)
    fact_last = facts["date"].max() if not facts.is_empty() else None
    # 截止实际最大的已知日: 若 dmax 超出 facts 则用 tdx 补齐
    need_recent = fact_last is None or dmax > fact_last
    if not need_recent:
        res = facts.filter(pl.col("date") <= dmax)
        _BOARD_DATE_CACHE[cache_key] = res
        return res

    # 板块日线目录 + 代码前缀
    if kind == "industry":
        ddir = Path("/home/falltree/tdxraw/industry")
        prefix_to_strip = "SH#"
    else:
        ddir = Path("/home/falltree/tdxraw/concept")
        prefix_to_strip = "SH#"
    if not ddir.exists():
        return facts if not facts.is_empty() else pl.DataFrame(
            schema={"date": pl.Date, "board_code": pl.Utf8, "strength": pl.Float64})

    # 市场对 recent 板块强度: 全部板块某日 ret 均值为基准 (大盘强度=0)
    board_close = _get_board_close(kind, ddir, prefix_to_strip, facts)
    if board_close is None:
        return facts if not facts.is_empty() else pl.DataFrame(
            schema={"date": pl.Date, "board_code": pl.Utf8, "strength": pl.Float64})

    # 只聚焦 recent 窗口 (dmax 前 radius 交易日), 减少计算
    recent = _recent_dates(board_close, dmax, radius)
    if not recent:
        return facts if not facts.is_empty() else pl.DataFrame(
            schema={"date": pl.Date, "board_code": pl.Utf8, "strength": pl.Float64})
    rmin, rmax2 = recent[0], recent[-1]
    win = board_close.filter((pl.col("date") >= rmin) & (pl.col("date") <= rmax2))
    # recent 全市场基准: 目标日各板块 ret_5d 与全体板块均值的差
    win = win.with_columns([
        (pl.col("close") / pl.col("close").shift(5).over("board_code") - 1.0).cast(pl.Float64).alias("ret5"),
    ])
    # 相对强度 = ret5 - 当日全板块均值
    base = win.with_columns(
        pl.col("ret5").mean().over("date").alias("mkt_ret5")
    ).with_columns(
        (pl.col("ret5") - pl.col("mkt_ret5")).alias("strength")
    ).select(["date", "board_code", "strength"]).drop_nulls(["strength"])

    # 合并历史 facts 与 recent base (recent 覆盖 facts 空窗日期)
    if facts.is_empty():
        _BOARD_DATE_CACHE[cache_key] = base
        return base
    fact_missing = facts.filter(pl.col("date") <= dmax)
    res = pl.concat([fact_missing, base], how="diagonal_relaxed").filter(pl.col("date") <= dmax)
    _BOARD_DATE_CACHE[cache_key] = res
    return res


def _get_board_close(kind: str, ddir: Path, prefix_to_strip: str, facts: pl.DataFrame):
    """解析并缓存板块日线 long (board_code, date, close), 按 kind 缓存"""
    if kind in _BOARD_CLOSE_CACHE:
        return _BOARD_CLOSE_CACHE[kind]
    bc_set = set(facts["board_code"].unique().to_list()) if not facts.is_empty() else set()
    series_list = []
    for tf in sorted(ddir.glob("*.txt")):
        code = tf.stem  # 如 SH#881002
        code = code.replace(prefix_to_strip, "").strip()
        if not code.isdigit():
            continue
        # 只保留 facts 里也存在的板块做横向对比 (对齐分位口径)
        if bc_set and code not in bc_set:
            continue
        try:
            rows = _parse_board_daily(tf)
        except Exception:
            continue
        if rows:
            series_list.append((code, rows))
    all_rows = []
    for code, rows in series_list:
        for d, close in rows:
            all_rows.append((code, d, close))
    if not all_rows:
        return None
    board_close = pl.DataFrame(all_rows, schema=["board_code", "date", "close"],
                               orient="row").with_columns(pl.col("date").cast(pl.Date)).sort(["board_code", "date"])
    _BOARD_CLOSE_CACHE[kind] = board_close
    return board_close


def _parse_board_daily(tf) -> list:
    """解析板块日线 txt (GBK): 返回 [(date, close)] 列表"""
    rows = []
    with open(tf, "r", encoding="gbk", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 5:
                continue
            d = parts[0].strip()
            try:
                close = float(parts[4])
                date_obj = datetime.strptime(d, "%Y/%m/%d").date()
                rows.append((date_obj, close))
            except Exception:
                continue
    return rows


def _recent_dates(board_close, dmax, radius):
    """取 <= dmax 的最近 radius 个交易日 (从任一板块序列取, 一致的交易日历)"""
    ds = board_close.filter(pl.col("date") <= dmax)["date"].unique().sort(descending=True)
    take = ds.head(radius).sort()
    return take.to_list()


def _strength_for(df: pl.DataFrame, kind: str) -> pl.DataFrame:
    """为 df(symbol, date) 计算该板块类型下每只股票每天的势能强度 +
    当日全市场板块强度分位.

    Returns: df + (ind_strength, ind_q) or (con_strength, con_q)
    取个股所属板块中 strength 最高者 (强势成员板块).
    """
    members = load_members(kind)
    if members.is_empty():
        return df
    dmin, dmax = df["date"].min(), df["date"].max()
    facts = board_strength_upto(kind, dmax)
    if facts.is_empty():
        return df
    facts = facts.filter((pl.col("date") >= dmin) & (pl.col("date") <= dmax))
    if facts.is_empty():
        return df

    # 板块某日各板块的分位 (0~1)
    board_q = facts.with_columns(
        (pl.col("strength").rank(method="average").over("date")
         / pl.col("strength").count().over("date")).alias("board_q")
    ).select(["date", "board_code", "strength", "board_q"])

    # 成分: 若是 tdx 静态(无 date 列) → 用 symbol 映射, 跨日期与 facts 横扩 join
    has_date = "date" in members.columns and members["date"].n_unique() > 1
    if has_date:
        members = members.filter((pl.col("date") >= dmin) & (pl.col("date") <= dmax))
        joined = members.join(board_q, on=["date", "board_code"], how="inner")
    else:
        # 静态成分: symbol→board 映射 × facts 全序列
        joined = board_q.join(members.drop("date", strict=False)
                              if "date" in members.columns else members,
                              on="board_code", how="inner")

    # 每 (symbol, date) 取所属板块中 strength 最高的一条
    joined = joined.sort(["symbol", "date", "strength"], descending=[False, False, True])
    per = joined.group_by(["symbol", "date"], maintain_order=True).agg(
        pl.first("strength").alias("bstr"),
        pl.first("board_q").alias("bq"),
    ).with_columns(
        pl.col("symbol").str.zfill(6).alias("symbol")
    )
    pref = "ind" if kind == "industry" else "con"
    res = df.with_columns([
        pl.col("symbol").str.split("#").list.last().str.slice(0, 6).alias("_s")
    ])
    res = res.join(per, left_on=["_s", "date"], right_on=["symbol", "date"], how="left")
    res = res.with_columns([
        pl.col("bstr").alias(f"{pref}_strength"),
        pl.col("bq").alias(f"{pref}_q"),
    ]).drop(["_s", "bstr", "bq"])
    return res


def add_board_context(df: pl.DataFrame) -> pl.DataFrame:
    """为个股 df(symbol,date,...) 附加三层上下文列:
      - regime: 指数驱动 (覆盖已有)
      - ind_strength / ind_q: 行业势能强度 + 分位
      - con_strength / con_q: 概念势能强度 + 分位
    """
    if df.is_empty():
        return df
    dmin, dmax = df["date"].min(), df["date"].max()
    reg = compute_index_regime(dmin, dmax)
    res = df
    if not reg.is_empty():
        res = res.drop("regime", strict=False).join(reg, on="date", how="left")
    res = _strength_for(res, "industry")
    res = _strength_for(res, "concept")
    return res


def compute_board_mult(df: pl.DataFrame) -> pl.DataFrame:
    """板块势能置信度乘数 (0.85~1.15)

    - 行业强势 (ind_q 高) + 概念强势 (con_q 高) → 上调
    - 板块弱势 → 下调
    用于 pattern_advisor 置信度加权 (不改 action).
    """
    def _mult(col_q):
        return pl.when(col_q.is_null()).then(pl.lit(1.0)).otherwise(
            1.0 + (col_q - 0.5) * 0.3
        )
    # 行业×概念 乘积后统一 clip, 避免单因子 0.85~1.15 相乘后溢出范围
    res = df.with_columns(
        (_mult(pl.col("ind_q")) * _mult(pl.col("con_q"))).alias("_bm_raw")
    )
    res = res.with_columns(
        pl.col("_bm_raw").clip(0.85, 1.15).alias("board_mult")
    ).drop("_bm_raw")
    return res


def maybe():
    """占位避免误 import 副作用"""


# ===================================================================
# 3. 每日板块决策报告 (市场 → 板块 两重视角)
# ===================================================================

def _board_report(kind: str, target_date, advice_df=None) -> pl.DataFrame:
    """某板块类型 (industry/concept) 的每日报告

    返回: (board_code, board_name, strength, q, buy_n, sell_n, hold_n, wait_n, total_n)
      strength: 板块相对强度 (ret5 - 全市场均值)
      q: 当日全板块分位 0~1 (高=强势)
      buy_n/sell_n/...: 板块内上榜股的建议数量 (来自 advice_df)
    """
    members = load_members(kind)
    if members.is_empty():
        return pl.DataFrame()
    m = members.select(["board_code", "board_name", "symbol"]).unique()
    facts = board_strength_upto(kind, target_date)
    if facts.is_empty():
        return pl.DataFrame()
    f = facts.filter(pl.col("date") == target_date)
    if f.is_empty():
        last_date = facts.filter(pl.col("date") <= target_date)["date"].max()
        f = facts.filter(pl.col("date") == last_date) if last_date is not None else pl.DataFrame()
    if f.is_empty():
        return pl.DataFrame()
    total = f.height
    f = f.with_columns((pl.col("strength").rank(method="average") / total).alias("q"))
    tbl = f.join(m, on="board_code", how="inner") \
           .select(["board_code", "board_name", "strength", "q"]) \
           .unique(subset=["board_code", "board_name"])
    if advice_df is not None and not advice_df.is_empty() and "action" in advice_df.columns:
        adv = advice_df.select(["symbol", "action"]).with_columns(
            pl.col("symbol").cast(pl.Utf8).str.zfill(6).alias("symbol"))
        ag = adv.join(m, on="symbol", how="inner").group_by(["board_code", "board_name"]).agg([
            (pl.col("action") == "buy").sum().alias("buy_n"),
            (pl.col("action") == "sell").sum().alias("sell_n"),
            (pl.col("action") == "hold").sum().alias("hold_n"),
            (pl.col("action") == "wait").sum().alias("wait_n"),
            pl.len().alias("total_n"),
        ])
        tbl = tbl.join(ag, on=["board_code", "board_name"], how="left")
    else:
        tbl = tbl.with_columns([
            pl.lit(0).alias(c) for c in ("buy_n", "sell_n", "hold_n", "wait_n", "total_n")
        ])
    return tbl.fill_null(0).sort("strength", descending=True)


def board_daily_report(target_date, advice_df=None) -> dict:
    """市场 + 板块 每日决策报告 (三层视角的大盘层+板块层)

    Args:
        target_date: date 或 "YYYY-MM-DD"
        advice_df: 可选当日个股建议 DataFrame (symbol, action, ...)

    Returns:
        dict:
          regime: 指数驱动市场状态 (panic/bear/sideways/bull)
          index_close: 上证指数收盘
          index_ret5: 上证指数近5日涨跌幅
          industry: _board_report("industry", ...)  128 行业
          concept:  _board_report("concept", ...)   板块日线概念
    """
    if isinstance(target_date, str):
        target_date = date.fromisoformat(target_date)
    ds = target_date.isoformat()
    # 磁盘持久缓存: 同日期 + 同源数据签名 → 直接复用, 避免每次点击重算
    cached = _report_cache_load(ds)
    if cached is not None:
        # 缓存只含快照口径的板块表, 不含当日行动计数 → 有 advice_df 时需补计数
        if advice_df is None or advice_df.is_empty() or "action" not in advice_df.columns:
            return cached
        _fill_report_action_counts(cached, advice_df)
        return cached

    reg = compute_index_regime(target_date, target_date)
    regime = reg["regime"].first() if not reg.is_empty() else "unknown"
    idx_close, idx_ret5 = None, None
    idx = load_index_series(target_date - timedelta(days=12), target_date)
    if not idx.is_empty():
        sh = idx.filter(pl.col("index_code") == TOP_INDEX)
        if sh.is_empty():
            sh = idx.filter(pl.col("index_code") == FALLBACK_INDEX)
        sh = sh.sort("date")
        if not sh.is_empty():
            closes = sh["close"].to_list()
            idx_close = closes[-1]
            if len(closes) >= 6:
                idx_ret5 = closes[-1] / closes[-6] - 1.0
    report = {
        "regime": regime,
        "index_close": idx_close,
        "index_ret5": idx_ret5,
        "industry": _board_report("industry", target_date, advice_df),
        "concept": _board_report("concept", target_date, advice_df),
    }
    _report_cache_store(ds, report)
    return report


def _fill_report_action_counts(report: dict, advice_df: pl.DataFrame) -> None:
    """缓存命中时, 用当日 advice_df 回填各板块买卖计数 (缓存不含当日行动分布)"""
    for kind in ("industry", "concept"):
        tb = report.get(kind)
        if tb is None or tb.is_empty() or "action" not in advice_df.columns:
            continue
        members = load_members(kind)
        if members.is_empty():
            continue
        m = members.select(["board_code", "board_name", "symbol"]).unique()
        adv = advice_df.select(["symbol", "action"]).with_columns(
            pl.col("symbol").cast(pl.Utf8).str.zfill(6).alias("symbol"))
        ag = adv.join(m, on="symbol", how="inner").group_by(["board_code", "board_name"]).agg([
            (pl.col("action") == "buy").sum().alias("buy_n"),
            (pl.col("action") == "sell").sum().alias("sell_n"),
            (pl.col("action") == "hold").sum().alias("hold_n"),
            (pl.col("action") == "wait").sum().alias("wait_n"),
            pl.len().alias("total_n"),
        ])
        for c in ("buy_n", "sell_n", "hold_n", "wait_n", "total_n"):
            if c not in tb.columns:
                tb = tb.with_columns(pl.lit(0).alias(c))
        report[kind] = tb.join(ag, on=["board_code", "board_name"], how="left").fill_null(0)