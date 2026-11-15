"""信号库 — 从 sp_sellguard.py / sp_pullback_research.py 抽取的复用背离/事件表达式

设计目的:
  pattern_advisor (形态分析) 与未来的信号类模块共用一套经过验证的因子事件表达式,
  避免从过程式脚本复制粘贴漂移.

来源:
  - sp_sellguard.py: L1 因子-价格背离事件 ×13 + L2 multi_div (3/5)
  - sp_pullback_research.py: 回调买点事件 (QD<30 等, 预留)

用法:
  from sandbox.experiments.signal_library import add_divergence_events
  df = add_divergence_events(df)   # 新增 div_* / multi_div_* 布尔列

规则:
  - 所有函数为纯函数, 只依赖 polars 表达式, 无副作用
  - 所需 prev1/prev2 列由本模块内部补齐 (shift over symbol)
  - 表达式仅引用存在的列 (与 sp_sellguard 相同的防御式写法)
"""
import polars as pl

# ============== 事件表达式定义 (复用 sp_sellguard L1) ==============
# 每个事件: (列名, 是否可独立触发卖出, 描述)
DIVERGENCE_EVENTS = [
    ("div_qd_jqd", "QD升+JQD降 = 驱动力加速度衰减 (qd>40)"),
    ("div_qd_sd", "QD升+SD降 = 驱动力升但速度降 (qd>40)"),
    ("div_qd_jsd", "QD升+JSD降 = 速度加速度衰减 (qd>40)"),
    ("div_price_vol", "价格涨但量缩 = 量价背离"),
    ("div_price_pdi", "价格涨但PDI角度减小 = 上升动能减弱"),
    ("div_price_adx", "价格涨但ADX降 = 趋势强度减弱 (adx>20)"),
    ("div_price_dif", "价格涨但DIF降 = MACD顶背离 (dif>0)"),
    ("div_price_rsi", "价格涨但RSI降 = RSI顶背离 (rsi1>50)"),
    ("div_price_cci", "价格涨但CCI降 = CCI顶背离 (cci>0)"),
    ("div_price_k", "价格涨但K降 = KDJ顶背离 (k>50)"),
    ("div_price_jsd", "价格涨但JSD降 = 速度加速度背离 (jsd>0)"),
    ("div_vol_structure", "量<量MA5<量MA35 = 量能结构弱势"),
    ("div_band_squeeze", "band_width降+bb>0.7 = 高位波动率压缩"),
]

# 需要 prev 偏移的列
_SHIFT_COLS = [
    "close", "qd", "jqd", "sd", "jsd", "vol", "pdi", "adx",
    "dif", "rsi1", "cci", "k", "band_width",
]


def add_shift_prev(df: pl.DataFrame, prefix: str = "", close_col: str = "close") -> pl.DataFrame:
    """为所需列补 prev1/prev2 (shift over symbol)

    prefix: 因子列前缀 (如 pattern_advisor 的 "d_"), close 列名单独指定.
    """
    exprs = []
    for col in _SHIFT_COLS:
        name = prefix + col
        if name not in df.columns:
            continue
        exprs.append(pl.col(name).shift(1).over("symbol").alias(f"{name}_prev1"))
        if col == "pdi":
            exprs.append(pl.col(name).shift(2).over("symbol").alias(f"{name}_prev2"))
    # close 单独处理 (可能无前缀)
    if close_col != "" and close_col in df.columns and (close_col + "_prev1") not in df.columns:
        exprs.append(pl.col(close_col).shift(1).over("symbol").alias(f"{close_col}_prev1"))
    return df.with_columns(exprs)


def _p(col: str, prefix: str = "") -> str:
    """带前缀的列名"""
    return prefix + col


def add_divergence_events(df: pl.DataFrame, prefix: str = "", close_col: str = "close") -> pl.DataFrame:
    """为 df 添加全部 L1 背离事件列 + multi_div_3 / multi_div_5

    Args:
        df: 需包含 close/qd/jqd/sd/jsd/vol/pdi/adx/dif/rsi1/cci/k/band_width/bb
            (CS 因子列), 并按 (symbol, date) 排序.
        prefix: 因子列前缀 (pattern_advisor 使用 "d_"; sp_sellguard 风格无前缀传 "")
        close_col: 价格列名 (默认 close)

    Returns:
        df + 布尔列 div_* + multi_div_3 + multi_div_5
    """
    df = add_shift_prev(df, prefix=prefix, close_col=close_col)

    c = close_col
    cp = f"{c}_prev1"

    sell_exprs = []

    # 1. div_qd_jqd: 价格涨+QD升+JQD降+qd>40
    if all(x in df.columns for x in [c, cp, _p("qd", prefix), _p("qd", prefix) + "_prev1", _p("jqd", prefix), _p("jqd", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("qd", prefix)) > pl.col(_p("qd", prefix) + "_prev1")) &
             (pl.col(_p("jqd", prefix)) < pl.col(_p("jqd", prefix) + "_prev1")) &
             (pl.col(_p("qd", prefix)) > 40)).alias("div_qd_jqd")
        )
    # 2. div_qd_sd
    if all(x in df.columns for x in [c, cp, _p("qd", prefix), _p("qd", prefix) + "_prev1", _p("sd", prefix), _p("sd", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("qd", prefix)) > pl.col(_p("qd", prefix) + "_prev1")) &
             (pl.col(_p("sd", prefix)) < pl.col(_p("sd", prefix) + "_prev1")) &
             (pl.col(_p("qd", prefix)) > 40)).alias("div_qd_sd")
        )
    # 3. div_qd_jsd
    if all(x in df.columns for x in [c, cp, _p("qd", prefix), _p("qd", prefix) + "_prev1", _p("jsd", prefix), _p("jsd", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("qd", prefix)) > pl.col(_p("qd", prefix) + "_prev1")) &
             (pl.col(_p("jsd", prefix)) < pl.col(_p("jsd", prefix) + "_prev1")) &
             (pl.col(_p("qd", prefix)) > 40)).alias("div_qd_jsd")
        )
    # 4. div_price_vol
    if all(x in df.columns for x in [c, cp, _p("vol", prefix), _p("vol", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("vol", prefix)) < pl.col(_p("vol", prefix) + "_prev1"))).alias("div_price_vol")
        )
    # 5. div_price_pdi (需要 pdi_prev2)
    if all(x in df.columns for x in [c, cp, _p("pdi", prefix), _p("pdi", prefix) + "_prev1", _p("pdi", prefix) + "_prev2"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("pdi", prefix)) > pl.col(_p("pdi", prefix) + "_prev1")) &
             ((pl.col(_p("pdi", prefix)) - pl.col(_p("pdi", prefix) + "_prev1")) <
              (pl.col(_p("pdi", prefix) + "_prev1") - pl.col(_p("pdi", prefix) + "_prev2")))
             ).alias("div_price_pdi")
        )
    # 6. div_price_adx
    if all(x in df.columns for x in [c, cp, _p("adx", prefix), _p("adx", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("adx", prefix)) < pl.col(_p("adx", prefix) + "_prev1")) &
             (pl.col(_p("adx", prefix)) > 20)).alias("div_price_adx")
        )
    # 7. div_price_dif
    if all(x in df.columns for x in [c, cp, _p("dif", prefix), _p("dif", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("dif", prefix)) < pl.col(_p("dif", prefix) + "_prev1")) &
             (pl.col(_p("dif", prefix)) > 0)).alias("div_price_dif")
        )
    # 8. div_price_rsi
    if all(x in df.columns for x in [c, cp, _p("rsi1", prefix), _p("rsi1", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("rsi1", prefix)) < pl.col(_p("rsi1", prefix) + "_prev1")) &
             (pl.col(_p("rsi1", prefix)) > 50)).alias("div_price_rsi")
        )
    # 9. div_price_cci
    if all(x in df.columns for x in [c, cp, _p("cci", prefix), _p("cci", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("cci", prefix)) < pl.col(_p("cci", prefix) + "_prev1")) &
             (pl.col(_p("cci", prefix)) > 0)).alias("div_price_cci")
        )
    # 10. div_price_k
    if all(x in df.columns for x in [c, cp, _p("k", prefix), _p("k", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("k", prefix)) < pl.col(_p("k", prefix) + "_prev1")) &
             (pl.col(_p("k", prefix)) > 50)).alias("div_price_k")
        )
    # 11. div_price_jsd
    if all(x in df.columns for x in [c, cp, _p("jsd", prefix), _p("jsd", prefix) + "_prev1"]):
        sell_exprs.append(
            ((pl.col(c) > pl.col(cp)) &
             (pl.col(_p("jsd", prefix)) < pl.col(_p("jsd", prefix) + "_prev1")) &
             (pl.col(_p("jsd", prefix)) > 0)).alias("div_price_jsd")
        )
    # 12. div_vol_structure
    if all(x in df.columns for x in [_p("vol", prefix), _p("mavol5", prefix), _p("mavol35", prefix)]):
        sell_exprs.append(
            ((pl.col(_p("vol", prefix)) < pl.col(_p("mavol5", prefix))) &
             (pl.col(_p("mavol5", prefix)) < pl.col(_p("mavol35", prefix)))).alias("div_vol_structure")
        )
    # 13. div_band_squeeze
    if all(x in df.columns for x in [_p("band_width", prefix), _p("band_width", prefix) + "_prev1", _p("bb", prefix)]):
        sell_exprs.append(
            ((pl.col(_p("band_width", prefix)) < pl.col(_p("band_width", prefix) + "_prev1")) &
             (pl.col(_p("bb", prefix)) > 0.7)).alias("div_band_squeeze")
        )

    if not sell_exprs:
        return df

    df = df.with_columns(sell_exprs)

    # L2: multi_div_3 / multi_div_5
    l1_cols = [c for c in df.columns if c.startswith("div_") and df[c].dtype == pl.Boolean]
    if len(l1_cols) >= 3:
        df = df.with_columns(
            (sum(pl.col(c).cast(pl.Int32) for c in l1_cols) >= 3).alias("multi_div_3")
        )
    if len(l1_cols) >= 5:
        df = df.with_columns(
            (sum(pl.col(c).cast(pl.Int32) for c in l1_cols) >= 5).alias("multi_div_5")
        )
    return df


def get_divergence_cols(df: pl.DataFrame) -> list:
    """返回 df 中全部 div_* 布尔列名 (供计数/展示)"""
    return [c for c in df.columns if c.startswith("div_") and df[c].dtype == pl.Boolean]
