"""06_形态分析 — 市场/板块/个股 三级决策面板

专业股票分析风格:
  Tab1 🎯 买入候选 — 强势板块买入候选 (默认显示页, 含所属行业/概念/形态/置信度)
  Tab2 📊 市场概览 — 指数驱动 regime + 上证指数 + 四档建议计数
  Tab3 🏭 板块热点 — 行业/概念 强势 vs 弱势 双榜
  Tab4 🧬 因子趋势 — 板块/指数 33因子趋势评分 (regime 不可靠时自下而上选股)
  Tab5 📋 上榜明细 — 当日全部上榜股形态明细
  Tab6 🔍 个股分析 — 输入代码 → 完整状态与建议
  Tab7 📈 回测规则 — 决策树门控规则 + 形态验证 + 环境热力

数据来源:
  - storage/predictions/pattern_advisor/pattern_advisor_daily.parquet  (th pattern-advisor predict)
  - sandbox/experiments/pattern_advisor_backtest.parquet              (th pattern-advisor backtest)
  - sandbox.experiments.board_context (指数 regime + 行业/概念板块势能)
"""
import sys
import os
# 确保 dashboard 与项目根都在 sys.path (components / sandbox.experiments)
_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.dirname(_here),
           os.path.dirname(os.path.dirname(_here)),
           os.path.dirname(os.path.dirname(os.path.dirname(_here)))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st
import polars as pl
import pandas as pd
import json
import calendar as _pycal
from datetime import date

from components.data_loader import load_pattern_analysis, load_pattern_backtest, load_pattern_dates
from core.path_guard import PathGuard
from components.theme import apply_dark_theme
from sandbox.experiments.board_context import board_daily_report, load_members
from sandbox.experiments.board_factors import board_trend_score, index_trend_score, market_regime_reliability
from sandbox.experiments.pattern_advisor import analyze_symbol, analyze_symbol_features
# LightGBM 三分类方向预测 (个股未来10日 涨/横/跌) — 替代历史先验 _pattern_future
from sandbox.experiments.direction_model import predict_direction as _dir_predict
from sandbox.experiments.direction_model import available as _dir_available
# 横排拖拽排序组件 (下拉框内: 拖动任意列 + 组件内保存/关闭按钮)
from components.col_sort_component import col_sort as _col_sort

st.set_page_config(page_title="形态分析", page_icon="🧭", layout="wide")
apply_dark_theme()

# ============ 股票列表表格样式 (与文明选股一致, 字体加大) ============
st.markdown("""
<style>
.stock-card { background: #1e293b; border-radius: 12px; padding: 14px 16px; box-shadow: 0 8px 20px rgba(15,23,42,0.5); overflow-x: auto; }
/* 自动列宽: 每列按内容展开, 超宽横向滚动, 数字不再竖排 */
.stock-table { width: max-content; min-width: 100%; border-collapse: collapse; table-layout: auto; }
.stock-table thead th { background: #334155; color: #cbd5e1; font-size: 15px; font-weight: 600; letter-spacing: 0.5px; padding: 10px 8px; text-align: center; border-bottom: none; white-space: nowrap; }
.stock-table tbody td { color: #e2e8f0; font-size: 17px; padding: 10px 8px; border-bottom: 1px solid #334155; text-align: center; white-space: nowrap; }
.stock-table tbody tr:hover { background: #334155; }
.stock-table .code-cell { color: #60a5fa; font-size: 19px; font-weight: 600; }
.stock-table .name-cell { font-weight: 600; font-size: 17px; color: #f1f5f9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 110px; }
.stock-table .board-cell { color: #93c5fd; font-size: 15px; line-height: 1.4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 160px; }
.stock-table .close-cell { color: #e2e8f0; font-size: 19px; font-weight: 500; }
.stock-table .change-up { color: #ef4444; font-weight: 600; font-size: 18px; }
.stock-table .change-down { color: #10b981; font-weight: 600; font-size: 18px; }
.stock-table .change-flat { color: #94a3b8; font-size: 18px; }
.stock-table .metric-cell { color: #e2e8f0; font-size: 16px; }
.stock-table .act-buy { color: #ef4444; font-weight: 700; font-size: 16px; }
.stock-table .act-hold { color: #60a5fa; font-weight: 700; font-size: 16px; }
.stock-table .act-sell { color: #10b981; font-weight: 700; font-size: 16px; }
.stock-table .act-wait { color: #94a3b8; font-weight: 600; font-size: 16px; }
.stock-table .conf-cell { color: #c084fc; font-weight: 700; font-size: 17px; }
.stock-table .tag-cell { font-size: 15px; color: #f59e0b; font-weight: 600; }
.stock-table .evd-cell { font-size: 14px; color: #94a3b8; text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 360px; }

/* 侧边栏日历按钮 — 有数据(green) / 选中(blue) / 翻页(gray), 与文明选股 Home 页一致 */
[data-testid="stSidebar"] .stButton button {
    border: none !important; border-radius: 6px !important; font-size: 14px !important;
    font-weight: 500 !important; min-height: 32px !important; padding: 4px 2px !important;
    line-height: 1.2 !important; box-shadow: none !important; transition: all 0.15s !important;
}
[data-testid="stSidebar"] .stButton button:not([kind="primary"]):not([aria-label="◀"]):not([aria-label="▶"]) {
    background: linear-gradient(135deg, #059669, #10b981) !important; color: white !important; font-weight: 700 !important;
}
[data-testid="stSidebar"] .stButton button:not([kind="primary"]):not([aria-label="◀"]):not([aria-label="▶"]):hover {
    background: linear-gradient(135deg, #047857, #059669) !important; box-shadow: 0 3px 8px rgba(16,185,129,0.4) !important;
}
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: linear-gradient(135deg, #3b82f6, #2563eb) !important; color: white !important;
    font-weight: 700 !important; box-shadow: 0 3px 8px rgba(59,130,246,0.5) !important;
}
[data-testid="stSidebar"] .stButton button[aria-label="◀"],
[data-testid="stSidebar"] .stButton button[aria-label="▶"] {
    background: #334155 !important; color: #94a3b8 !important; min-height: 34px !important; font-size: 16px !important;
}
</style>
""", unsafe_allow_html=True)

# ============ 配色: A股红涨绿跌 ============
ACTION_COLORS = {
    "buy": "#ef4444",   # 买入-红
    "hold": "#60a5fa",  # 持股-蓝
    "sell": "#10b981",  # 卖出-绿
    "wait": "#94a3b8",  # 等待-灰
}
ACTION_LABELS = {"buy": "买入", "hold": "持股", "sell": "卖出", "wait": "等待"}
# 买入候选列定义 (key → 表头); 字典顺序 = 默认列序
BUY_COL_META = {
    "code": "代码",
    "name": "名称",
    "close_day": "当日收盘",
    "close_latest": "最新收盘",
    "chg": "盈亏",
    "industry": "所属行业",
    "concept": "所属概念",
    "ind_q": "行业势能",
    "con_q": "概念势能",
    "ind_trend": "行业趋势",
    "dir": "方向",
    "dir_p": "概率",
    "t10": "T+10",
    "excess": "超额",
    "tag": "提示",
    "evidence": "依据",
    "pattern": "主形态",
    "conf": "置信度",
}
PATTERN_ZH = {
    "PT_TREND_UP": "上升趋势", "PT_TREND_DN": "下降趋势", "PT_RANGE": "横盘震荡",
    "PT_V_REVERSAL": "V型反转", "PT_CONTRARIAN": "逆势抗跌", "PT_OVERSOLD_BOUNCE": "超跌反弹",
    "PT_RANGE_LAUNCH": "震荡启动", "PT_VOL_BREAKOUT": "放量突破", "PT_VOL_DIVERGE": "量价背离",
    "PT_SHRINK_PULLBACK": "缩量回调", "PT_OVERBOUGHT": "超买", "PT_OVERSOLD": "超卖",
}
REGIME_INFO = {
    "bull": ("🐂 牛市", "#ef4444"),
    "sideways": ("➖ 横盘震荡", "#60a5fa"),
    "bear": ("🐻 熊市", "#10b981"),
    "panic": ("💥 恐慌下跌", "#f59e0b"),
    "unknown": ("❔ 状态未知", "#94a3b8"),
}
REGIME_NOTE = {
    "bull": "指数走强（MA20>MA60 且 5日上涨）· 环境利于持股，强势板块中的突破/启动形态可积极买入。",
    "sideways": "指数横盘（无明确趋势）· 结构性行情，只买强势板块中的超跌/启动个股，回避弱势板块。",
    "bear": "指数走弱（MA20<MA60 且 5日下跌）· 风险偏好低，超买/背离强势股触发卖出，上升趋势股建议退出观望。",
    "panic": "指数急跌（5日跌幅>3%）· 恐慌抛售，卖出信号失效，观察超跌反弹机会，不追卖不抢反弹。",
    "unknown": "市场状态暂无法判断。",
}

# ============ 缓存 ============
@st.cache_data(ttl=1800, show_spinner=False)
def _cached_report(date_str: str, advice) -> dict:
    """市场+板块每日报告 (dict 可被 cache_data 序列化)"""
    return board_daily_report(date_str, advice)


@st.cache_data(ttl=3600, show_spinner=False)
def _symbol_boards() -> tuple:
    """全市场 symbol → (行业名列表, 概念名列表) 静态映射"""
    def _names(kind: str) -> dict:
        m = load_members(kind)
        if m.is_empty() or "board_name" not in m.columns:
            return {}
        d = {}
        for r in m.select(["symbol", "board_name"]).iter_rows(named=True):
            d.setdefault(r["symbol"], []).append(r["board_name"])
        return {k: sorted(set(v)) for k, v in d.items()}
    return _names("industry"), _names("concept")


@st.cache_data(ttl=3600, show_spinner=False)
def _board_trend(kind: str, date_str: str) -> pl.DataFrame:
    """板块 33因子趋势评分 (缓存)"""
    d = pl.date(*[int(x) for x in date_str.split("-")])
    sc = board_trend_score(kind, d)
    # 防御: 源数据/缓存缺失时返回带固定 schema 的空表 (预期列齐全), 避免上层 filter/sort 报
    # ColumnNotFoundError: valid columns: [] (Web 常驻进程可能在数据未补齐时算出空结果, 重建后即恢复)
    _empty_rt = pl.DataFrame(
        schema={
            "board_code": pl.Utf8, "date": pl.Date, "close": pl.Float64,
            "trend_score": pl.Float64, "trend_dir": pl.Utf8,
            "trend_evidence": pl.Utf8, "board_name": pl.Utf8,
        })
    if sc is None or sc.is_empty() or "trend_dir" not in sc.columns:
        return _empty_rt
    m = load_members(kind)
    if not m.is_empty():
        names = m.select(["board_code", "board_name"]).unique()
        sc = sc.join(names, on="board_code", how="left")
    return sc.sort(["trend_dir", "trend_score"], descending=True)


@st.cache_data(ttl=3600, show_spinner=False)
def _index_trend(date_str: str) -> pl.DataFrame:
    """16 指数 33因子趋势评分 (缓存)"""
    d = pl.date(*[int(x) for x in date_str.split("-")])
    return index_trend_score(d).sort(["trend_dir", "trend_score"], descending=True)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_latest_closes(symbols_tuple: tuple) -> dict:
    """最新收盘价 (raw daily txt) — 与文明选股页面一致"""
    from components.data_loader import load_latest_closes
    return load_latest_closes(list(symbols_tuple))


@st.cache_data(ttl=60, show_spinner=False)
def _cached_bt_validation():
    """回测规则Tab: 全量回测的形态×建议/×regime 聚合 (与所选日期无关, 只算一次)"""
    bt = load_pattern_backtest()
    if bt is None or bt.is_empty():
        return None, None
    if "ret_5d" not in bt.columns or "bench_5d" not in bt.columns:
        return None, None
    valid = bt.filter(pl.col("ret_5d").is_not_null()).with_columns(
        (pl.col("ret_5d") - pl.col("bench_5d")).alias("excess_5d")
    )
    g = valid.group_by(["pattern", "action"]).agg([
        pl.len().alias("n"),
        pl.col("ret_5d").mean().round(4).alias("mean_t5"),
        (pl.col("ret_5d") > 0).mean().round(4).alias("win_t5"),
        pl.col("excess_5d").mean().round(4).alias("excess_t5"),
    ]).sort("n", descending=True)

    def _passed(r):
        a = r["action"]
        if a == "buy":
            return r["excess_t5"] > 0 and r["mean_t5"] > 0 and r["n"] >= 100
        if a == "sell":
            return r["mean_t5"] < 0 and r["win_t5"] < 0.5
        if a == "hold":
            return r["excess_t5"] > 0
        return r["excess_t5"] <= 0

    g = g.with_columns(
        pl.struct(["action", "mean_t5", "win_t5", "excess_t5", "n"])
        .map_elements(lambda r: _passed(r), return_dtype=pl.Boolean)
        .alias("passed")
    )
    view_g = g.to_pandas()
    view_g["通过"] = view_g["passed"].map({True: "✅", False: "❌"})
    view_g = view_g.rename(columns={
        "pattern": "形态", "action": "建议", "n": "样本数",
        "mean_t5": "T+5均收益", "win_t5": "胜率", "excess_t5": "超额T+5",
    })
    view_g = view_g.drop(columns=["passed"])

    pivot = None
    if "regime" in bt.columns:
        g2 = valid.group_by(["pattern", "regime"]).agg([
            pl.len().alias("n"),
            pl.col("ret_10d").mean().round(4).alias("t10"),
        ]).filter(pl.col("n") >= 100)
        g2 = g2.with_columns((pl.col("t10") * 100).round(2).alias("t10_pct"))
        pivot = g2.pivot(values="t10_pct", index="pattern", on="regime",
                         aggregate_function="first").sort("pattern").to_pandas()
    return view_g, pivot


def _board_str(symbol, name_map, limit=2):
    names = name_map.get(str(symbol).zfill(6), [])
    return "、".join(names[:limit]) if names else "-"


# ============ 买入候选列自定义: 拖拽排列表头 + 保存 (跨刷新持久化) ============
_COL_ORDER_FILE = str(PathGuard.get_meta_path("buy_col_order.json"))


def _load_col_order() -> list:
    """磁盘持久化的列顺序 (刷新保持); 文件缺失/损坏 → 空列表 (用默认)"""
    try:
        if os.path.exists(_COL_ORDER_FILE):
            with open(_COL_ORDER_FILE, "r", encoding="utf-8") as f:
                v = json.load(f)
            if isinstance(v, list):
                return [str(k) for k in v]
    except Exception:
        pass
    return []


def _save_col_order(order: list) -> bool:
    """保存列顺序到磁盘 (刷新不丢), 返回是否成功 (失败不静默, 打日志以便定位)"""
    try:
        from pathlib import Path as _Path
        import os as _os
        # 关键: ensure_dir 需 Path 对象 (传 str 会触发 str.mkdir → AttributeError, 即历史"假保存"根因)
        PathGuard.ensure_dir(_Path(_COL_ORDER_FILE).parent)
        _os.makedirs(_os.path.dirname(_COL_ORDER_FILE), exist_ok=True)  # 兜底
        with open(_COL_ORDER_FILE, "w", encoding="utf-8") as f:
            json.dump(order, f, ensure_ascii=False)
        ok = os.path.exists(_COL_ORDER_FILE) and os.path.getsize(_COL_ORDER_FILE) > 2
        print(f"[col_sort] _save_col_order 写入: {_COL_ORDER_FILE} "
              f"n={len(order)} ok={ok} first={order[:3]}", flush=True)
        return ok
    except Exception as ex:
        print(f"[col_sort] _save_col_order 失败: {ex!r} path={_COL_ORDER_FILE}", flush=True)
        return False


def _reset_buy_cols():
    """恢复买入候选列默认顺序 (并清除持久化, 刷新不再回旧顺序)"""
    st.session_state["pa_col_order"] = list(BUY_COL_META.keys())
    try:
        if os.path.exists(_COL_ORDER_FILE):
            os.remove(_COL_ORDER_FILE)
    except Exception:
        pass


# ============ 数据加载 ============
st.title("🧭 个股形态分析与交易建议")

dates = load_pattern_dates()
pa_date = st.session_state.get("pa_date", "")
if not pa_date and dates:
    pa_date = dates[0]
    st.session_state["pa_date"] = pa_date

# 侧边栏: 交易日历 (点击历史交易日查看当日分析) + 快速选择
selected_date = None
if dates:
    avail_set = set(dates)
    with st.sidebar:
        st.markdown("### 📅 交易日历")
        st.caption(f"点击有数据的交易日查看当日分析（共 {len(dates)} 个交易日，{dates[-1]} ~ {dates[0]}）")
        if "cal_ym" not in st.session_state:
            latest = dates[0]
            st.session_state["cal_ym"] = (int(latest[:4]), int(latest[5:7]))
        cal_y, cal_m = st.session_state["cal_ym"]
        month_days = [d for d in dates if d.startswith(f"{cal_y:04d}-{cal_m:02d}")]

        h1, h2, h3 = st.columns([1, 2.4, 1])
        with h1:
            if st.button("◀", key="cal_prev", use_container_width=True):
                ny, nm = (cal_y, cal_m - 1) if cal_m > 1 else (cal_y - 1, 12)
                if (ny, nm) >= (2022, 1):
                    st.session_state["cal_ym"] = (ny, nm)
                    st.rerun()
        with h2:
            st.markdown(
                f"<div style='text-align:center;font-weight:700'>{cal_y}年{cal_m}月</div>",
                unsafe_allow_html=True)
        with h3:
            if st.button("▶", key="cal_next", use_container_width=True):
                ny, nm = (cal_y, cal_m + 1) if cal_m < 12 else (cal_y + 1, 1)
                today = date.today()
                if (ny, nm) <= (today.year, today.month):
                    st.session_state["cal_ym"] = (ny, nm)
                    st.rerun()
        if len(month_days) <= 3:
            st.caption(f"本月仅 {len(month_days)} 个有数据交易日 → 点 **◀** 翻看历史月份（历史日含 T+10 复盘）")
        else:
            st.caption(f"本月 {len(month_days)} 个交易日有数据")

        # 星期表头 (周一~周日)
        wcols = st.columns(7)
        for i, wd in enumerate(["一", "二", "三", "四", "五", "六", "日"]):
            wcols[i].markdown(
                f"<div style='text-align:center;color:#94a3b8;font-size:0.72rem'>{wd}</div>",
                unsafe_allow_html=True)
        # 日格子: 有数据的交易日可点击
        for week in _pycal.Calendar(firstweekday=0).monthdatescalendar(cal_y, cal_m):
            cols = st.columns(7)
            for i, d in enumerate(week):
                if d.month != cal_m:
                    continue
                ds = d.isoformat()
                if ds in avail_set:
                    sel = (ds == pa_date)
                    if cols[i].button(str(d.day), key=f"cal_day_{ds}",
                                      type="primary" if sel else "secondary",
                                      use_container_width=True):
                        st.session_state["pa_date"] = ds
                        st.rerun()
                else:
                    cols[i].markdown(
                        f"<div style='text-align:center;color:#334155;font-size:0.8rem'>{d.day}</div>",
                        unsafe_allow_html=True)

        st.markdown("---")
        sel_idx = dates.index(pa_date) if pa_date in dates else 0
        selected_date = st.selectbox("分析日期 (快速选择)", dates, index=sel_idx)
else:
    st.info("暂无形态分析数据，请先运行: `th pattern-advisor predict` 生成当日分析")
    st.stop()

if selected_date != pa_date:
    st.session_state["pa_date"] = selected_date
    # 日历同步到所选日期所在月 (下拉选择跨月时, 日历跟着跳)
    st.session_state["cal_ym"] = (int(selected_date[:4]), int(selected_date[5:7]))
    st.rerun()

@st.cache_data(ttl=1800, show_spinner=False)
def _cached_pat_analysis(date_str: str):
    """按日期缓存当日形态分析 DataFrame (避免每次 rerun 重复做名称补齐+方向预测join)"""
    return load_pattern_analysis(date_str)

df = _cached_pat_analysis(selected_date)
if df is None or df.is_empty():
    st.warning(f"{selected_date} 无形态数据")
    st.stop()

is_history = "ret_10d" in df.columns  # 回测重放的历史日含 T+5/T+10 后视收益

# 最新收盘价 (与文明选股列表一致: 当日收盘 + 最新收盘 + 涨跌)
latest_closes = _cached_latest_closes(tuple(df["symbol"].unique().to_list()))

report = _cached_report(selected_date, df)
regime = report.get("regime", "-")
reg_label, reg_color = REGIME_INFO.get(regime, ("-", "#94a3b8"))
idx_close = report.get("index_close")
idx_ret5 = report.get("index_ret5")
action_counts = df.group_by("action").len().to_pandas().set_index("action")["len"].to_dict()
ind_bt = report.get("industry", pl.DataFrame())
con_bt = report.get("concept", pl.DataFrame())

# 板块归属映射 (买入候选/个股分析用)
ind_names, con_names = _symbol_boards()

# ============================================================
# 工具函数
# ============================================================
def _board_view(bt, n=12, asc=False):
    t = bt.tail(n).reverse() if asc else bt.head(n)
    return t.select([
        pl.col("board_name").alias("板块"),
        (pl.col("q") * 100).round(0).cast(pl.Int32).alias("强度"),
        pl.col("buy_n").alias("买"),
        pl.col("sell_n").alias("卖"),
        pl.col("hold_n").alias("持"),
        pl.col("wait_n").alias("等"),
        pl.col("total_n").alias("上榜"),
    ]).to_pandas()


def _action_badge(action):
    color = ACTION_COLORS.get(action, "#94a3b8")
    label = ACTION_LABELS.get(action, action)
    return f"<span style='color:{color};font-weight:700'>{label}</span>"


def _pct_cell(v):
    """百分比 → (css类, 文本), A股红涨绿跌"""
    if v is None:
        return "change-flat", "-"
    if v > 0:
        return "change-up", f"+{v:.2%}"
    if v < 0:
        return "change-down", f"{v:.2%}"
    return "change-flat", "0.00%"


def _num(v, nd=2, suffix=""):
    return f"{v:.{nd}f}{suffix}" if v is not None else "-"


def _pattern_future(pattern, regime, ind_q=None):
    """从全量回测聚合「形态×regime」对未来10日走势方向的预测

    以「相对当日全市场中位」的超额收益 (ret_10d - bench_10d) 判定未来走势方向,
    clip ±3% 为阈值 (10个交易日内相对大盘跑赢/跑输3%为显著):
      - 涨(跑赢): excess > +3%
      - 横(跟随): excess ∈ [-3%, +3%]
      - 跌(跑输): excess < -3%

    Returns:
        dict: {n, regime, up, flat, down, dir, dir_p} 或 None (样本不足)
      up/flat/down: 三分类占比(0~1); dir: 主方向 up/down/flat; dir_p: 主方向概率
    """
    try:
        bt = load_pattern_backtest()
    except Exception:
        return None
    if bt is None or bt.is_empty():
        return None
    sub = bt.filter(pl.col("pattern") == pattern)
    if sub.is_empty():
        return None
    # 优先按当前 regime 过滤; 样本不足回退全 regime
    sub_r = sub.filter(pl.col("regime") == regime) if regime in set(sub["regime"].unique().to_list()) else sub
    # 板块强弱细分 (可选)
    if ind_q is not None and "ind_q" in sub_r.columns:
        sub_q = sub_r.filter(pl.col("ind_q").is_not_null())
        if sub_q.height >= 200:
            sub_r = sub_q
    sub_r = sub_r.filter(pl.col("ret_10d").is_not_null())
    if sub_r.is_empty():
        return None
    n = sub_r.height
    if "bench_10d" in sub_r.columns:
        exc = sub_r["ret_10d"] - sub_r["bench_10d"]
    else:  # 无基准时用绝对收益近似
        exc = sub_r["ret_10d"]
    up = float((exc > 0.03).mean())
    down = float((exc < -0.03).mean())
    flat = 1.0 - up - down
    if up >= down and up >= flat:
        dir, dir_p = "up", up
    elif down >= up and down >= flat:
        dir, dir_p = "down", down
    else:
        dir, dir_p = "flat", flat
    return {"n": n, "regime": regime, "up": up, "flat": flat, "down": down,
            "dir": dir, "dir_p": dir_p}


def _model_future(r):
    """LightGBM 三分类模型预测个股未来10日走势方向（优先）；模型不可用返回 None。

    输入 analyze_symbol 的单行 dict（含全量特征列, 426维）→ _dir_predict。
    输出结构同 _pattern_future: {up, flat, down, dir, dir_p}；n 置 1。
    """
    if not _dir_available():
        return None
    out = _dir_predict(r)
    if out is None:
        return None
    out["n"] = 1  # 模型预测不依赖样本量
    return out


def _model_future_fv(sym, selected_date):
    """用单股单日完整特征向量做 LGB 预测 (优先)；失败回退 _pattern_future。

    特征向量由 pattern_advisor.analyze_symbol_features 计算 (与训练同源 add_pattern_features)。
    """
    if not _dir_available():
        return None
    try:
        fv = analyze_symbol_features(str(sym).zfill(6), selected_date)
    except Exception:
        return None
    if not fv:
        return None
    return _model_future(fv)


def _sector_outlook(symbol, ind_names, con_names, date_str):
    """板块短期前瞻: 个股所属行业/概念的 趋势分 + 方向 + 势能 → 未来 T+10 方向预测

    依据 (2022-2026 全量回测验证):
      - 行业 33因子趋势分 ≥0.4 → 板块内个股 T+10 +1.2%; 0.2~0.4 → +0.09%; <0.2 → -0.68%
      - 行业势能分位: 强势(≥0.5) 买入超额显著更高; 弱势(<0.5) 拖累
      - 概念趋势分单调有效 (极强 con_q 无追高惩罚)
    """
    from sandbox.experiments.board_context import board_strength_upto, load_members
    from datetime import date as _date
    sym6 = str(symbol).zfill(6)
    d = _date(*[int(x) for x in date_str.split("-")])
    rows = []
    for kind, pref, names_map in (("industry", "行业", ind_names), ("concept", "概念", con_names)):
        board_names = names_map.get(sym6, [])
        if not board_names:
            continue
        sc = _board_trend(kind, date_str)
        if sc.is_empty():
            continue
        sub = sc.filter(pl.col("board_name").is_in(board_names))
        # 板块势能分位 (当日)
        st = board_strength_upto(kind, d)
        m = load_members(kind)
        if not st.is_empty() and not m.is_empty():
            st = st.filter(pl.col("date") == d)
            st = st.join(m.select(["board_code", "board_name"]).unique(), on="board_code", how="left")
        for rr in sub.iter_rows(named=True):
            bname = rr.get("board_name")
            q = None
            if not st.is_empty():
                srow = st.filter(pl.col("board_name") == bname)
                if not srow.is_empty():
                    q = srow["strength"].first()
            rows.append({
                "层级": pref,
                "板块": bname,
                "趋势分": rr.get("trend_score"),
                "方向": rr.get("trend_dir"),
                "势能": q,
            })
    return rows


def _t10_tactics(r, fstate, ind_ts, ind_q):
    """个股 T+10 交易策略: 综合形态action + 历史未来走势方向 + 行业趋势门控 + 高位降权

    Returns:
        dict: {level, advice, detail}
      level: buy/hold/trim/wait  (明确操作档)
    """
    action = r.get("action", "wait")
    pat = r.get("pattern", "NONE")
    pat_zh = PATTERN_ZH.get(pat, pat)
    daily_ret = r.get("daily_ret")
    high = daily_ret is not None and daily_ret >= 0.06  # 当日≥6% 追高警戒

    # 未来走势方向 (LightGBM 模型优先, 回退历史先验): up/flat/down + 主方向
    hist_dir = fstate["dir"] if (fstate and fstate.get("dir")) else None
    dir_label = {"up": "偏涨", "down": "偏跌", "flat": "横盘跟随"}.get(hist_dir, "待定")

    # 行业趋势门控 (regime 不可靠时使用)
    trend_ok = ind_ts is None or ind_ts >= 0.4

    # 组装依据
    parts = [f"形态={pat_zh}"]
    if hist_dir:
        parts.append(f"历史该形态未来10日{dir_label}")
    if ind_ts is not None:
        parts.append(f"行业趋势分 {ind_ts:.2f}" + ("✅" if trend_ok else "⚠️<0.4"))
    if ind_q is not None:
        parts.append(f"行业势能 {ind_q:.2f}" + ("✅" if ind_q >= 0.5 else "⚠️<0.5"))
    if high:
        parts.append("当日≥6% 追高⚠️")

    # 历史主方向预判: 显著偏跌时不支持买入/持有
    bearish = hist_dir == "down"

    # 决策树 (与生产门控一致)
    if action == "buy":
        if high:
            level, advice = "buy", "可轻仓买入（追高警戒：当日涨幅大，仅限 超跌反弹/恐慌市逆势 形态，仓位减半）"
        elif bearish:
            level, advice = "wait", "形态为买入，但历史该形态未来10日偏跌，建议观望"
        elif trend_ok and (ind_q is None or ind_q >= 0.5):
            level, advice = "buy", "建议买入（形态买入信号 + 历史未来偏涨 + 行业趋势/势能支持）"
        else:
            level, advice = "wait", "形态为买入但行业趋势/势能偏弱，观望（回测：弱板块买入超额转负）"
    elif action == "hold":
        if not trend_ok:
            level, advice = "wait", "持股信号但行业趋势分<0.4，建议减仓观望"
        elif bearish:
            level, advice = "trim", "可部分减仓（历史该形态未来10日偏跌）"
        else:
            level, advice = "hold", "建议持有（形态持有信号 + 行业趋势支持）"
    elif action == "sell":
        level, advice = "trim", "建议减仓/卖出（卖出形态，仅在弱势市真正有效；强势市可持有观察）"
    else:
        level, advice = "wait", "观望（等待更明确信号）"

    return {"level": level, "advice": advice, "detail": "；".join(parts)}


# ============================================================
# Tab[1] 市场概览
# ============================================================
tabs = st.tabs(["🎯 买入候选", "📊 市场概览", "🏭 板块热点", "🧬 因子趋势", "📋 上榜明细", "🔍 个股分析", "📈 回测规则"])

# 注: 买入候选为默认页 (index 0); 各内容块按 index 对应写入
with tabs[1]:
    st.markdown("### 今日市场")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        st.markdown(
            f"<div style='background:{reg_color}22;border:1px solid {reg_color};"
            f"border-radius:10px;padding:14px;text-align:center'>"
            f"<div style='color:#94a3b8;font-size:0.8rem'>市场状态</div>"
            f"<div style='color:{reg_color};font-size:1.4rem;font-weight:800'>{reg_label}</div></div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.metric("上证指数", f"{idx_close:,.2f}" if idx_close else "-",
                  f"{idx_ret5 * 100:+.2f}% / 5日" if idx_ret5 is not None else None)
    with m3:
        st.metric("买入", action_counts.get("buy", 0))
    with m4:
        st.metric("持股", action_counts.get("hold", 0))
    with m5:
        st.metric("卖出", action_counts.get("sell", 0))
    with m6:
        st.metric("等待", action_counts.get("wait", 0))

    st.markdown(f"**市场研判**：{REGIME_NOTE.get(regime, '')}")

    # regime 可靠性: 无明确方向时启用板块 33因子趋势选股
    rel = market_regime_reliability(selected_date)
    if not rel.get("reliable", True):
        up_inds = _board_trend("industry", selected_date).filter(pl.col("trend_dir") == "up")
        if not up_inds.is_empty():
            names = "、".join(up_inds["board_name"].fill_null("").head(10).to_list())
            st.warning(f"⚠️ **指数无明确方向**（{rel.get('reason','')}）→ 改用**行业/概念 33因子趋势**自下而上选股。"
                       f"今日 33因子趋势向上的行业：**{names}** — 这些行业中的买入/持股信号优先考虑（见 🧬 因子趋势）。")
        else:
            st.warning(f"⚠️ **指数无明确方向**（{rel.get('reason','')}）→ 改用行业/概念 33因子趋势自下而上选股（见 🧬 因子趋势）。")

    # 当日建议分布
    st.markdown("### 四档建议分布")
    import plotly.express as px
    ac = df.group_by("action").len().sort("len", descending=True)
    fig = px.bar(
        ac.to_pandas(), x="action", y="len", color="action",
        color_discrete_map=ACTION_COLORS, template="plotly_dark",
        labels={"action": "建议", "len": "股票数"},
    )
    fig.update_layout(height=280, paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
                      font=dict(color="#e2e8f0"), xaxis_title="", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    # 强势/弱势板块结论 (快速结论行)
    strong_boards = ind_bt.filter(pl.col("q") > 0.7)
    weak_boards = ind_bt.filter(pl.col("q") < 0.3)
    if not strong_boards.is_empty():
        sb_names = "、".join(strong_boards["board_name"].head(8).to_list())
        st.success(f"**今日强势行业**：{sb_names} — 其中的超跌/启动/突破形态个股可优先考虑买入（见 买入候选）。")
    if not weak_boards.is_empty():
        wb_names = "、".join(weak_boards["board_name"].head(8).to_list())
        st.warning(f"**今日弱势行业**：{wb_names} — 回避这些行业的买入信号；若行情转弱(bear)，其中的强势股是卖出对象。")

# ============================================================
# Tab[2] 板块热点 (潜力板块 + 过热警示)
# ============================================================
with tabs[2]:
    st.markdown("### 行业板块")
    st.caption("**强势行业 = 势能 ≥0.5**（潜力区0.5~0.9 启动/次强 + 过热>0.9 动量延续），均可作为买入准入；**弱势行业 <0.5 回避**。2026年1-8月回测：过热行业(q>0.9)动量延续 T+10 +3.13%（动量市强者恒强），弱势行业组合贡献最低。")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("#### 🟢 潜力行业 · 适合买入（势能 0.5~0.9）")
        pot_ind = ind_bt.filter((pl.col("q") >= 0.5) & (pl.col("q") <= 0.9))
        st.dataframe(_board_view(pot_ind) if not pot_ind.is_empty() else pl.DataFrame().to_pandas(),
                     hide_index=True, use_container_width=True)
    with s2:
        st.markdown("#### 🟠 过热行业 · 谨慎追高（势能 > 0.9）")
        hot_ind = ind_bt.filter(pl.col("q") > 0.9)
        st.dataframe(_board_view(hot_ind) if not hot_ind.is_empty() else pl.DataFrame().to_pandas(),
                     hide_index=True, use_container_width=True)
        st.markdown("#### 🔴 弱势行业 · 建议回避（势能 < 0.5）")
        weak_ind = ind_bt.filter(pl.col("q") < 0.5)
        st.dataframe(_board_view(weak_ind.tail(12)) if not weak_ind.is_empty() else pl.DataFrame().to_pandas(),
                     hide_index=True, use_container_width=True)

    st.markdown("### 概念板块")
    st.caption("概念板块数量多(269个)、不易过热，势能越高越好（回测无追高惩罚），故直接按强度排序。")
    c1b, c2b = st.columns(2)
    with c1b:
        st.markdown("#### 🟢 强势概念 · 适合买入（强度 top12）")
        st.dataframe(_board_view(con_bt) if not con_bt.is_empty() else pl.DataFrame().to_pandas(),
                     hide_index=True, use_container_width=True)
    with c2b:
        st.markdown("#### 🔴 弱势概念 · 建议回避（强度 bottom12）")
        st.dataframe(_board_view(con_bt, asc=True) if not con_bt.is_empty() else pl.DataFrame().to_pandas(),
                     hide_index=True, use_container_width=True)
    st.caption("强度=板块相对强弱分位(0~100)；买/卖/持/等=该板块内上榜股的建议数量；上榜=该板块内上榜股总数。")

# ============================================================
# Tab[3] 因子趋势 (板块/指数 33因子趋势评分)
# ============================================================
with tabs[3]:
    st.markdown("### 🧬 行业/概念/指数 33因子趋势分析")
    st.caption("当指数无明确方向（regime=sideways/unknown）时，用板块自身 33因子（DMI/MACD/RSI/KDJ/BOLL/CCI/DXQR/量能等）判断行业与概念趋势，自下而上选股。"
               "2022-2026 回测：行业趋势分 **≥0.4** 的个股 T+10 平均 **+1.2%**，**≤0.2** 的为 **-0.7%** → 优先趋势分≥0.4 板块中的个股。")
    rel = market_regime_reliability(selected_date)
    if rel.get("reliable", True):
        st.info(f"当前市场 {rel.get('regime')}（方向明确）→ 板块趋势仅作参考，不改变主逻辑。")
    else:
        st.warning(f"当前 **{rel.get('regime')}**（指数无方向）→ **板块 33因子趋势为主选股依据**：只选趋势分≥0.4 的行业/概念中的个股。")

    idx_tr = _index_trend(selected_date)
    if not idx_tr.is_empty():
        st.markdown("#### 📈 16 个市场指数 · 33因子趋势")
        st.dataframe(
            idx_tr.drop("trend_evidence").select([
                pl.col("index_name").alias("指数"),
                (pl.col("trend_score") * 100).round(0).cast(pl.Int32).alias("趋势分"),
                pl.col("trend_dir").alias("方向"),
            ]).to_pandas(),
            hide_index=True, use_container_width=True)

    for kind, title, good_note in (
        ("industry", "行业板块 · 33因子趋势", "≥0.4 可买入 / ≤0.2 回避（T+10 -0.7%）"),
        ("concept", "概念板块 · 33因子趋势", "≥0.4 可买入 / ≤0.2 回避（T+10 -0.9%）"),
    ):
        sc = _board_trend(kind, selected_date)
        if sc.is_empty():
            continue
        st.markdown(f"#### {title}")
        st.caption(good_note)
        c1, c2 = st.columns(2)
        view_cols = [
            pl.col("board_name").fill_null("").alias("板块"),
            (pl.col("trend_score") * 100).round(0).cast(pl.Int32).alias("趋势分"),
            pl.col("trend_dir").alias("方向"),
        ]
        with c1:
            st.markdown("🟢 **趋势向上**（top10）")
            up = sc.filter(pl.col("trend_dir") == "up").head(10)
            st.dataframe(up.select(view_cols).to_pandas(), hide_index=True, use_container_width=True)
        with c2:
            st.markdown("🔴 **趋势向下**（top10）")
            dn = sc.filter(pl.col("trend_dir") == "dn").head(10)
            st.dataframe(dn.select(view_cols).to_pandas(), hide_index=True, use_container_width=True)

# ============================================================
# 买入候选 (默认页) — 潜在行业准入 + 概念加分 + 不追高标注
# ============================================================
with tabs[0]:
    st.markdown("### 🎯 今日买入候选（强势行业 ∩ 买入形态）")
    if is_history:
        st.caption("📜 **历史交易日**（回测重放数据）：T+10 / 超额列为该候选实际后视结果，可用于复盘验证；最新交易日的候选无此列。")
    st.caption("准入：所属行业势能 ≥0.5（强势行业：潜力区0.5~0.9 + 过热>0.9，排除弱势<0.5）；排序：行业势能×0.6+概念势能×0.4；当日涨幅≥6% → ⚠️谨慎追高降权；市场近5日走弱 → 买入候选降权。")
    # 市场动量门控 (回测: 市场5日涨买入组合T10+2.00%, 5日跌买入-0.09%; 恐慌超跌<-6%有超跌反弹机会)
    mkt_gate = idx_ret5 is not None and idx_ret5 < 0
    mkt_panic = idx_ret5 is not None and idx_ret5 < -0.06
    if mkt_gate:
        if mkt_panic:
            st.warning(f"⚠️ **市场恐慌超跌**（上证近5日 {idx_ret5:+.1%}）：情绪极端，超跌反弹机会临近，买入候选仅保留超跌反弹形态，其余谨慎。")
        else:
            st.warning(f"⚠️ **市场近5日走弱**（上证 {idx_ret5:+.1%}）：回测显示此环境买入组合 T+10 平均为负，建议观望或降仓，候选已降权。")
    buy_d = df.filter(pl.col("action") == "buy")
    pot_buy = buy_d.filter(
        pl.col("ind_q").cast(pl.Float64, strict=False) >= 0.5
    ) if buy_d.height else buy_d

    if pot_buy.height:
        pot_buy = pot_buy.with_columns(
            (pl.col("ind_q").cast(pl.Float64, strict=False) * 0.6
             + pl.col("con_q").cast(pl.Float64, strict=False) * 0.4).alias("_board_score")
        )
        # 高位(当日>=6%)统一谨慎追高降权 (2026动量市回测: 高位无延续特例)
        pot_buy = pot_buy.with_columns(
            pl.when(pl.col("daily_ret").cast(pl.Float64, strict=False) >= 0.06)
             .then(pl.lit("谨慎追高")).otherwise(pl.lit("正常")).alias("_status")
        ).with_columns(
            pl.when(pl.col("_status") == "谨慎追高").then(pl.col("_board_score") * 0.7)
             .otherwise(pl.col("_board_score")).alias("_score")
        )
        # 市场动量门控: 5日走弱 → 全候选降权×0.5; 恐慌超跌仅留超跌反弹
        if mkt_gate:
            if mkt_panic:
                pot_buy = pot_buy.filter(pl.col("pattern") == "PT_OVERSOLD_BOUNCE")
                pot_buy = pot_buy.with_columns((pl.col("_score") * 0.8).alias("_score"))
            else:
                pot_buy = pot_buy.with_columns((pl.col("_score") * 0.5).alias("_score"))
        pot_buy = pot_buy.sort(["_score", "confidence"], descending=True)
        total = pot_buy.height
        pot_buy = pot_buy.head(50)
        import html as _html

        # ---- 自定义列顺序: 表格上方一个小下拉框 (popover), 拖列头排序, 不固定占屏 ----
        avail_cols = list(BUY_COL_META.keys())  # 全部列始终可选 (无后视数据时 T+10/超额 显示 "-")
        # 首次进入从磁盘恢复持久化的列顺序 (刷新保持); 否则用默认
        if "pa_col_order" not in st.session_state:
            st.session_state["pa_col_order"] = _load_col_order()
        order = [k for k in st.session_state.get("pa_col_order", []) if k in avail_cols]
        order += [k for k in avail_cols if k not in order]
        st.session_state["pa_col_order"] = order

        # ---- 自定义列顺序: 一次点开/收起 的横排拖拽面板 (popover 无法编程关闭, 故用可收起面板) ----
        _show_sort = st.session_state.get("pa_col_sort_show", False)
        # 保存结果提示 (成功/失败均可见, 不依赖面板开合)
        _sort_msg = st.session_state.pop("pa_col_sort_msg", "")
        if _sort_msg:
            if _sort_msg.startswith("✔"):
                st.success(_sort_msg)
            else:
                st.error(_sort_msg)
        _sort_top = st.columns([1, 5])
        with _sort_top[0]:
            _btn_lab = "✨ 收起列顺序" if _show_sort else "☰ 调整列顺序"
            if st.button(_btn_lab, key="pa_col_sort_toggle", use_container_width=False):
                st.session_state["pa_col_sort_show"] = not _show_sort
                st.rerun()
        if _show_sort:
            with st.container(border=True):
                st.caption("按住首行表头横向拖动调整顺序；拖好点「✔ 保存顺序」生效并自动收起。右侧列多时可左右滚动横条。")
                _col_res = _col_sort(
                    items=[{"key": k, "label": BUY_COL_META[k]} for k in order],
                    default=[k for k in order],
                    key=f"pa_col_sort_{st.session_state.get('pa_col_sort_ver', 0)}",
                )
                _c2 = st.columns(3)
                with _c2[0]:
                    st.button("恢复默认", key="pa_col_reset", on_click=_reset_buy_cols)
                with _c2[1]:
                    _use_now = st.button("用当前顺序", key="pa_col_use_now",
                                         use_container_width=True)
                with _c2[2]:
                    if st.button("✖ 关闭", key="pa_col_close_py", use_container_width=True):
                        st.session_state["pa_col_sort_show"] = False
                        st.rerun()
                if _use_now and isinstance(_col_res, dict) and _col_res.get("order"):
                    _ord = _col_res["order"]
                    _new = [k for k in _ord if k in avail_cols]
                    _new += [k for k in order if k not in _new]
                    st.session_state["pa_col_order"] = _new
                    st.session_state["pa_col_sort_ver"] = st.session_state.get("pa_col_sort_ver", 0) + 1
                    _save_col_order(_new)
                if isinstance(_col_res, dict):
                    _act = _col_res.get("action")
                    # 组件内「✔ 保存顺序」→ 保存并自动收起面板
                    if _act == "save":
                        _ord = _col_res.get("order")
                        print(f"[col_sort] save: _col_res={_col_res} "
                              f"order_is_list={isinstance(_ord, list)} "
                              f"n={len(_ord) if isinstance(_ord, list) else 'NA'}", flush=True)
                        if isinstance(_ord, list) and _ord:
                            _new = [k for k in _ord if k in avail_cols]
                            _new += [k for k in order if k not in _new]
                            st.session_state["pa_col_order"] = _new
                            st.session_state["pa_col_sort_ver"] = st.session_state.get("pa_col_sort_ver", 0) + 1
                            _saved = _save_col_order(_new)
                            st.session_state["pa_col_sort_saved"] = _saved
                            st.session_state["pa_col_sort_msg"] = (
                                f"✔ 已保存 {len(_new)} 列顺序" if _saved
                                else "✘ 保存失败(盘未写入), 见后端日志 col_sort"
                            )
                        st.session_state["pa_col_sort_show"] = False
                        print(f"[col_sort] _col_res keys={list(_col_res.keys()) if isinstance(_col_res, dict) else type(_col_res)}", flush=True)
                        st.rerun()
                    # 组件内「✖ 关闭」→ 收起面板
                    elif _act == "close":
                        st.session_state["pa_col_sort_show"] = False
                        st.rerun()

        head = (
            '<div class="stock-card"><table class="stock-table"><thead><tr>'
            + "".join(f'<th>{BUY_COL_META[c]}</th>' for c in order)
            + '</tr></thead><tbody>'
        )
        body = []
        for r in pot_buy.iter_rows(named=True):
            dr = r.get("daily_ret")
            stt = r.get("_status", "正常")
            tags = []
            if stt == "谨慎追高":
                tags.append("⚠️谨慎追高")
            if mkt_gate:
                tags.append("市场走弱")
            t10 = r.get("ret_10d")
            exc = (t10 - r.get("bench_10d")) if t10 is not None and r.get("bench_10d") is not None else None
            sym = r.get("symbol", "")
            name = r.get("name", "")
            close_day = r.get("close")
            close_latest = latest_closes.get(sym)
            close_chg = (close_latest - close_day) / close_day if close_latest and close_day else None
            ind_q = r.get("ind_q")
            con_q = r.get("con_q")
            its = r.get("ind_trend_score")
            pattern_zh = PATTERN_ZH.get(r.get("pattern", ""), r.get("pattern", ""))
            action = r.get("action", "wait")
            conf = r.get("confidence", 0)
            dirp = r.get("dir")
            dir_p = r.get("dir_p")
            evd_esc = _html.escape(str(r.get("evidence", "") or ""))
            ind_str = _html.escape(_board_str(sym, ind_names))
            con_str = _html.escape(_board_str(sym, con_names))
            row_bg = ' style="background:rgba(245,158,11,0.14);"' if stt == "谨慎追高" else ""
            chg_cls, chg_str = _pct_cell(close_chg)
            dr_cls, dr_str = _pct_cell(dr)
            t10_cls, t10_str = _pct_cell(t10)
            exc_cls, exc_str = _pct_cell(exc)
            dir_cls, dir_str = {
                "up": ("change-up", "涨"), "flat": ("change-flat", "横"), "down": ("change-down", "跌"),
            }.get(dirp, ("change-flat", "-"))
            dirp_str = f"{dir_p*100:.0f}%" if dir_p is not None else "-"
            cells = {
                "code": f'<td class="code-cell">{_html.escape(str(sym))}</td>',
                "name": f'<td class="name-cell">{_html.escape(str(name))}</td>',
                "close_day": f'<td class="close-cell">{_num(close_day)}</td>',
                "close_latest": f'<td class="close-cell">{_num(close_latest)}</td>',
                "chg": f'<td class="{chg_cls}">{chg_str}</td>',
                "industry": f'<td class="board-cell">{ind_str}</td>',
                "concept": f'<td class="board-cell">{con_str}</td>',
                "ind_q": f'<td class="metric-cell">{_num(ind_q)}</td>',
                "con_q": f'<td class="metric-cell">{_num(con_q)}</td>',
                "ind_trend": f'<td class="metric-cell">{_num(its)}</td>',
                "dir": f'<td class="{dir_cls}">{dir_str}</td>',
                "dir_p": f'<td class="metric-cell">{dirp_str}</td>',
                "daily_ret": f'<td class="{dr_cls}">{dr_str}</td>',
                "t10": f'<td class="{t10_cls}">{t10_str}</td>',
                "excess": f'<td class="{exc_cls}">{exc_str}</td>',
                "tag": f'<td class="tag-cell">{_html.escape("、".join(tags))}</td>',
                "evidence": f'<td class="evd-cell" title="{evd_esc}">{evd_esc}</td>',
                "pattern": f'<td class="act-{action}">{_html.escape(pattern_zh)}</td>',
                "conf": f'<td class="conf-cell">{_num(conf)}</td>',
            }
            body.append(f'<tr{row_bg}>' + "".join(cells[c] for c in order) + '</tr>')
        st.markdown(head + "".join(body) + "</tbody></table></div>", unsafe_allow_html=True)
        if total > 50:
            st.caption(f"（候选共 {total} 只，仅显示排名前 50）")
        st.caption("行业势能≥0.5=强势行业。2026年1-8月回测：强势行业买入候选组合 T+10 +2.26%/超额+3.56%；市场近5日涨时买入 +2.00%，5日跌时买入 -0.09% → 走弱降权/恐慌仅留超跌反弹；过热行业(q>0.9)动量市延续有效(T+10 +3.13%)；当日涨幅≥6% 谨慎追高。")
    else:
        st.info("今日强势行业中无买入候选（市场偏弱或无合适形态）。")

    # 过热行业中的买入信号 (动量延续观察, 已含在主表中, 此处仅提示)
    hot_buy = buy_d.filter(pl.col("ind_q").cast(pl.Float64, strict=False) > 0.9)
    if hot_buy.height:
        st.caption(f"🟠 另有 {hot_buy.height} 只买入信号来自过热行业(q>0.9)，已含在上表。2026动量市过热行业延续有效(T+10 +3.13%)，无需回避。")

    # 卖出预警 (仅 bear/panic 有信号)
    sell_d = df.filter(pl.col("action") == "sell")
    if sell_d.height:
        st.markdown("### 🚨 卖出预警（弱势市）")
        rows_s = []
        for r in sell_d.sort("confidence", descending=True).iter_rows(named=True):
            sym_s = r.get("symbol", "")
            cd_s = r.get("close")
            cl_s = latest_closes.get(sym_s)
            cg_s = (cl_s - cd_s) / cd_s if cl_s and cd_s else None
            rows_s.append({
                "代码": sym_s,
                "名称": r.get("name", ""),
                "所属行业": _board_str(r.get("symbol"), ind_names),
                "所属概念": _board_str(r.get("symbol"), con_names),
                "主形态": r.get("pattern", ""),
                "置信度": r.get("confidence", 0),
                "当日收盘": f"{cd_s:.2f}" if cd_s is not None else "-",
                "最新收盘": f"{cl_s:.2f}" if cl_s is not None else "-",
                "涨跌": f"{cg_s:+.2%}" if cg_s is not None else "-",
                "依据": r.get("evidence", ""),
            })
        st.dataframe(pd.DataFrame(rows_s), hide_index=True, use_container_width=True)
    else:
        st.caption("今日无卖出信号（卖出仅在熊市/恐慌市触发，当前环境下超买/背离股按持股观察处理）。")

# ============================================================
# Tab[5] 上榜明细
# ============================================================
with tabs[4]:
    st.markdown("### 当日个股形态明细" + ("（历史回放·全市场）" if is_history else "（上榜股）"))
    display = df.sort("confidence", descending=True)
    rows = []
    for r in display.iter_rows(named=True):
        action = r.get("action", "wait")
        daily_ret = r.get("daily_ret")
        t10 = r.get("ret_10d")
        exc = (t10 - r.get("bench_10d")) if t10 is not None and r.get("bench_10d") is not None else None
        sym = r.get("symbol", "")
        close_day = r.get("close")
        close_latest = latest_closes.get(sym)
        close_chg = (close_latest - close_day) / close_day if close_latest and close_day else None
        rows.append({
            "代码": sym,
            "名称": r.get("name", ""),
            "所属行业": _board_str(r.get("symbol"), ind_names),
            "所属概念": _board_str(r.get("symbol"), con_names),
            "主形态": r.get("pattern", ""),
            "次形态": r.get("sub_pattern", "") or "-",
            "建议": _action_badge(action),
            "置信度": r.get("confidence", 0),
            "行业势能": round(float(r.get("ind_q")), 2) if r.get("ind_q") is not None else None,
            "概念势能": round(float(r.get("con_q")), 2) if r.get("con_q") is not None else None,
            "方向预测": {"up": "涨⬆", "flat": "横➡", "down": "跌⬇"}.get(r.get("dir"), "-"),
            "方向概率": f"{r.get('dir_p', 0)*100:.0f}%" if r.get("dir_p") is not None else "-",
            "当日收盘": f"{close_day:.2f}" if close_day is not None else "-",
            "最新收盘": f"{close_latest:.2f}" if close_latest is not None else "-",
            "涨跌": f"{close_chg:+.2%}" if close_chg is not None else "-",
            "T+10": f"{t10:+.2%}" if t10 is not None else "-",
            "超额": f"{exc:+.2%}" if exc is not None else "-",
            "依据": r.get("evidence", ""),
        })
    view = pd.DataFrame(rows)
    st.dataframe(
        view,
        hide_index=True,
        use_container_width=True,
        column_config={
            "置信度": st.column_config.ProgressColumn("置信度", min_value=0.0, max_value=1.0, format="%.2f"),
        },
    )

# ============================================================
# Tab[6] 个股分析
# ============================================================
with tabs[5]:
    st.markdown("### 🔍 个股分析")
    st.caption("输入任意股票代码或名称，实时判定当日形态与交易建议，并结合历史回测给出未来可能性参考（不限于上榜股票）。")
    query = st.text_input("股票代码 / 名称", placeholder="如 600000 / 浦发银行", key="pa_query")

    if query and query.strip():
        q = query.strip()
        name_map = {}
        try:
            from engines.universe.symbol_name_map import SymbolNameMap
            name_map = SymbolNameMap.get_name_map()
        except Exception:
            pass

        hit = None
        if q in name_map:
            hit = q
        else:
            for sym, nm in name_map.items():
                if q in nm:
                    hit = sym
                    break
        if hit is None and q.isdigit():
            hit = q

        if hit:
            # 优先用当日预计算(上榜池, 含后视收益); 未上榜个股 → analyze_symbol 实时判定
            r = None
            rows = load_pattern_analysis(selected_date, symbols=[hit])
            if rows is not None and not rows.is_empty():
                r = rows.to_dicts()[0]
            else:
                try:
                    ar = analyze_symbol(hit, selected_date)
                    if ar is not None and not ar.is_empty():
                        r = ar.to_dicts()[0]
                except Exception as _e:
                    st.warning(f"实时形态计算失败：{_e}")
                    r = None

            if r is None:
                st.info(f"{q} 在 {selected_date} 无法判定形态（当日无有效CS数据或数据不足）。")
            else:
                action = r.get("action", "wait")
                label = ACTION_LABELS.get(action, action)
                color = ACTION_COLORS.get(action, "#94a3b8")
                st.markdown(
                    f"### {r.get('name', '')}（{r.get('symbol', '')}）"
                    f"<span style='color:{color};font-size:1.2rem;font-weight:800'>  {label}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**市场状态**：{reg_label}　|　{REGIME_NOTE.get(regime, '')}")

                # 当前形态状态判断
                st.markdown("#### 当前状态判断")
                cols = st.columns(4)
                cols[0].metric("主形态", PATTERN_ZH.get(r.get("pattern", ""), r.get("pattern", "-")))
                cols[1].metric("次形态", PATTERN_ZH.get(r.get("sub_pattern", ""), r.get("sub_pattern", "-")) or "-")
                cols[2].metric("置信度", f"{r.get('confidence', 0):.2f}")
                cols[3].metric("板块加权", f"×{r.get('board_mult', 1.0):.2f}" if r.get('board_mult') is not None else "-")

                # 板块归属与势能
                sym = r.get("symbol")
                st.markdown(
                    f"**所属行业**：{_board_str(sym, ind_names, limit=3)}　|　"
                    f"**所属概念**：{_board_str(sym, con_names, limit=4)}"
                )
                ind = r.get('ind_q'); con = r.get('con_q')
                if ind is not None and con is not None:
                    st.markdown(f"**行业势能**：{ind:.2f}　|　**概念势能**：{con:.2f}　（>0.5 为买入准入区）")
                else:
                    st.markdown("**行业/概念势能**：暂无数据")
                its = r.get('ind_trend_score'); its_dir = r.get('ind_trend_dir')
                if its is not None:
                    st.markdown(f"**行业 33因子趋势**：{its:.2f}（{its_dir}）　— 回测：≥0.4 个股 T+10 +1.2%，<0.4 需谨慎")

                # 价格
                sym_close = r.get('close')
                sym_latest = latest_closes.get(sym)
                sym_chg = (sym_latest - sym_close) / sym_close if sym_latest and sym_close else None
                if sym_chg is not None:
                    st.markdown(
                        f"**当日收盘**：{sym_close:.2f}　|　**最新收盘**：{sym_latest:.2f}"
                        f"　|　**自当日涨跌**：{sym_chg:+.2%}"
                    )
                else:
                    st.markdown(
                        f"**当日收盘**：{sym_close if sym_close is not None else '-'}　|　"
                        f"**最新收盘**：{sym_latest if sym_latest is not None else '-'}　|　"
                        f"**当日涨跌**：{r.get('daily_ret', '-')}"
                    )

                # 未来10日走势: 预计算 LGB 预测优先 (2026-01~09), 回退实时模型/历史先验
                pat = r.get("pattern", "")
                model_flag = False
                fstate = None
                # 预计算方向预测 (load_pattern_analysis 已 join: up/flat/down/dir/dir_p)
                if r.get("dir"):
                    fstate = {
                        "up": float(r.get("up", 0.0)), "flat": float(r.get("flat", 0.0)),
                        "down": float(r.get("down", 0.0)), "dir": r.get("dir"),
                        "dir_p": float(r.get("dir_p", 0.0)), "n": 1,
                    }
                    model_flag = True
                if fstate is None:
                    fstate = _model_future_fv(sym, selected_date)
                if fstate is None:
                    fstate = _pattern_future(pat, str(regime), ind)
                else:
                    model_flag = True

                # ---- 板块短期前瞻 ----
                st.markdown("#### 🏭 所属板块短期前瞻")
                so = _sector_outlook(sym, ind_names, con_names, selected_date)
                if so:
                    so_rows = []
                    for srow in so:
                        ts = srow["趋势分"]
                        td = srow["方向"]
                        q = srow["势能"]
                        # 方向预测 (映射回测结论)
                        if ts is None:
                            fut = "数据不足"
                        elif ts >= 0.4:
                            fut = "偏强 ↗（历史: 板块内个股 T+10 +1.2%）"
                        elif ts >= 0.2:
                            fut = "中性 →（+0.09%）"
                        else:
                            fut = "偏弱 ↘（-0.68%）"
                        so_rows.append({
                            "层级": srow["层级"],
                            "板块": srow["板块"],
                            "趋势分": f"{ts:.2f}" if ts is not None else "-",
                            "方向": td or "-",
                            "势能分位": f"{q:.2f}" if q is not None else "-",
                            "未来5-10日预测": fut,
                        })
                    st.dataframe(
                        pd.DataFrame(so_rows), hide_index=True, use_container_width=True
                    )
                else:
                    st.markdown("无板块趋势数据。")

                # ---- T+10 交易策略 ----
                st.markdown("#### 📈 T+10 短期交易策略")
                tac = _t10_tactics(r, fstate, its, ind)
                lvl_color = {"buy": "#ef4444", "hold": "#60a5fa", "trim": "#f59e0b", "wait": "#94a3b8"}
                st.markdown(
                    f"<div style='background:{lvl_color.get(tac['level'],'#334155')}22;"
                    f"border-left:5px solid {lvl_color.get(tac['level'],'#334155')};"
                    f"border-radius:8px;padding:12px 16px;font-size:1.05rem'>"
                    f"<b style='color:{lvl_color.get(tac['level'],'#94a3b8')};font-size:1.15rem'>"
                    f"{ {'buy':'🟢 建议买入','hold':'🔵 建议持有','trim':'🟡 建议减仓','wait':'⚪ 建议观望'}[tac['level']] }</b>"
                    f"<div style='color:#e2e8f0;margin-top:6px'>{tac['advice']}</div>"
                    f"<div style='color:#94a3b8;font-size:0.85rem;margin-top:6px'>依据：{tac['detail']}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                # ---- 未来可能性 (LightGBM 模型优先; 回退历史同形态×regime 统计) ----
                _title = "🤖 未来10日走势预测（LightGBM 模型）" if model_flag else "🔮 未来10日走势预测（历史回测统计）"
                st.markdown(f"#### {_title}")
                valid = fstate and (model_flag or fstate.get("n", 0) >= 30)
                if valid:
                    n = fstate.get("n", 1)
                    up = fstate["up"] * 100
                    flat = fstate["flat"] * 100
                    down = fstate["down"] * 100
                    d = fstate["dir"]
                    d_label = {"up": "上涨 📈", "down": "下跌 📉", "flat": "横盘 ➡️"}[d]
                    # 方向占比条形图 (HTML/CSS)
                    st.markdown(
                        f"<div style='margin:8px 0;font-size:0.95rem'>"
                        f"<span style='color:#ef4444'>上涨 {up:.0f}%</span>　|　"
                        f"<span style='color:#94a3b8'>横盘 {flat:.0f}%</span>　|　"
                        f"<span style='color:#10b981'>下跌 {down:.0f}%</span>"
                        f"<div style='display:flex;height:10px;border-radius:5px;overflow:hidden;margin-top:6px'>"
                        f"<div style='width:{up:.1f}%;background:#ef4444'></div>"
                        f"<div style='width:{flat:.1f}%;background:#64748b'></div>"
                        f"<div style='width:{down:.1f}%;background:#10b981'></div>"
                        f"</div></div>",
                        unsafe_allow_html=True,
                    )
                    pat_zh2 = PATTERN_ZH.get(pat, pat)
                    if model_flag:
                        # 模型预测: 展示概率与主方向
                        if d == "up" and up >= 40:
                            st.success(
                                f"**{pat_zh2}** 个股根据 **形态×regime×板块势能×行业趋势** 综合，"
                                f"未来10日 **{up:.0f}%** 上涨、{flat:.0f}% 横盘、{down:.0f}% 下跌 → **主方向：上涨**"
                            )
                        elif d == "down" and down >= 40:
                            st.warning(
                                f"**{pat_zh2}** 个股根据 **形态×regime×板块势能×行业趋势** 综合，"
                                f"未来10日 **{down:.0f}%** 下跌、{flat:.0f}% 横盘、{up:.0f}% 上涨 → **主方向：下跌**"
                            )
                        else:
                            st.info(
                                f"**{pat_zh2}** 个股未来10日 上涨 {up:.0f}% / 横盘 {flat:.0f}% / 下跌 {down:.0f}% → **主方向：{d_label}**"
                            )
                    elif d == "up" and up >= 40:
                        st.success(
                            f"**{pat_zh2}** 形态在 **{fstate['regime']}** 市场下（样本 n={n:,}），"
                            f"历史未来10日 **{up:.0f}%** 上涨、{flat:.0f}% 横盘、{down:.0f}% 下跌 → **主方向：上涨**"
                        )
                    elif d == "down" and down >= 40:
                        st.warning(
                            f"**{pat_zh2}** 形态在 **{fstate['regime']}** 市场下（样本 n={n:,}），"
                            f"历史未来10日 **{down:.0f}%** 下跌、{flat:.0f}% 横盘、{up:.0f}% 上涨 → **主方向：下跌**"
                        )
                    else:
                        st.info(
                            f"**{pat_zh2}** 形态在 **{fstate['regime']}** 市场下（样本 n={n:,}），"
                            f"历史未来10日 上涨 {up:.0f}% / 横盘 {flat:.0f}% / 下跌 {down:.0f}% → **主方向：{d_label}**"
                        )
                elif fstate:
                    st.markdown(f"历史样本过少（n={fstate['n']}），统计意义有限。")
                else:
                    st.markdown("暂无该形态的历史回测样本。")

                st.markdown(f"**因子依据**：{r.get('evidence', '-')}")
        else:
            st.warning(f"未找到股票：{q}")

# ============================================================
# Tab[7] 回测规则
# ============================================================
with tabs[6]:
    with st.expander("🧭 决策树门控规则（回测优化版）", expanded=True):
        st.markdown("""
**卖出**（仅 **bear** 弱势市触发）：
- `PT_VOL_DIVERGE` 量价背离 → bear 全板块 sell（T+10 -1.14%，胜率41%）
- `PT_OVERBOUGHT` 超买 → 仅 bear+强势板块 sell（T+10 -0.90%，胜率42%）
- panic/其他 → hold（恐慌后超跌反弹拉走卖出股，卖出失灵）

**买入**（regime × 板块势能门控 + 板块 33因子趋势）：
- 反转类（V型反转/逆势抗跌/超跌反弹）：bull → 持股；弱势板块(bq<0.4) → 等待；否则买入
- 启动类（震荡启动/放量突破）：bear/panic → 等待；横盘+弱势板块 → 等待；否则买入
- **regime 不可靠（sideways/unknown）**：行业 33因子趋势分 **<0.4 → 等待**（回测：此类个股 T+10 +0.1% 以下）；**≥0.4 → 买入/持股**（T+10 +1.2%）

**持股**（bear 退出 + 趋势门控）：
- 上升趋势/缩量回调在 bear 下 → 等待（持有 T+10 平均 -2.4% / -1.0%）
- 横盘市 + 行业趋势分 <0.3 → 等待；其余 regime 持有均正收益（bull +1.45% / 横盘 +1.46% / panic +1.72%）
""")

    st.markdown("### 形态验证（回测: 形态×行动×regime 的 T+5 超额）")
    _bt_g, _bt_pivot = _cached_bt_validation()
    if _bt_g is not None:
        st.dataframe(_bt_g, hide_index=True, use_container_width=True)
        st.caption("通过标准：买入=excess_t5>0且mean_t5>0且n≥100 | 卖出=mean_t5<0且胜率<50% | 持股=excess_t5>0 | 等待=excess_t5≤0")
        if _bt_pivot is not None:
            st.markdown("### 形态 × 市场状态（T+10 收益 %）")
            st.dataframe(_bt_pivot, hide_index=True, use_container_width=True)
            st.caption("各形态在 panic/bear/bull/sideways 下的 T+10 平均收益(%)，n≥100。门控后买入集中于正收益环境、卖出集中于 bear。")
    else:
        bt = load_pattern_backtest()
        if bt is None or bt.is_empty():
            st.info("暂无回测数据，请先运行: `th pattern-advisor backtest`")
        else:
            st.info("回测样本缺少 ret_5d/bench_5d 列")
