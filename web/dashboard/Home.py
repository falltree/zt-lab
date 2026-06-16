"""ACOS 2.1 Civilization Dashboard — Top20选股首页

数据解耦原则:
  页面自动从parquet文件读取数据，不依赖系统代码。
  只要storage/下有标准parquet文件，页面就能正常显示。

日历交互逻辑:
  1. 有top20数据的日期 → 点击显示
  2. 无top20数据但有CS数据的交易日 → 点击触发预测
  3. 未来日期或数据未更新 → 提示原因
"""
import sys
import os
import json as _json
import subprocess
# 确保项目根目录和dashboard目录都在sys.path中
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_dashboard_dir = os.path.dirname(os.path.abspath(__file__))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if _dashboard_dir not in sys.path:
    sys.path.insert(0, _dashboard_dir)

import calendar
from datetime import date, datetime, timedelta

import streamlit as st
import polars as pl

from components.data_loader import (
    load_top20, load_available_dates, load_latest_closes, load_closes_on_date,
    load_allocation_history, load_prediction_log, load_species_registry, load_genome_registry,
    load_trading_days_from_cs, load_daily_summary,
)
from components.metrics_cards import REGIME_LABELS, RISK_LABELS, STRATEGY_LABELS, SPECIES_TYPE_LABELS
from components.theme import apply_dark_theme

st.set_page_config(page_title="🎯 Top20选股", page_icon="🎯", layout="wide")
apply_dark_theme()

# ===== 固定样式（不随代码变化） =====
st.markdown("""
<style>
/* 侧边栏日历按钮 — 有数据(green) / 可预测(orange) / 不可点击(gray) / 选中(blue) */
[data-testid="stSidebar"] .stButton button {
    border: none !important; border-radius: 6px !important; font-size: 14px !important;
    font-weight: 500 !important; min-height: 32px !important; padding: 4px 2px !important;
    line-height: 1.2 !important; box-shadow: none !important; transition: all 0.15s !important;
}
[data-testid="stSidebar"] .stButton button:not([disabled]):not([kind="primary"]):not([aria-label="◀"]):not([aria-label="▶"]):not([aria-label*="月"]) {
    background: linear-gradient(135deg, #059669, #10b981) !important; color: white !important; font-weight: 700 !important;
}
[data-testid="stSidebar"] .stButton button:not([disabled]):not([kind="primary"]):not([aria-label="◀"]):not([aria-label="▶"]):not([aria-label*="月"]):hover {
    background: linear-gradient(135deg, #047857, #059669) !important; box-shadow: 0 3px 8px rgba(16,185,129,0.4) !important;
}
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: linear-gradient(135deg, #3b82f6, #2563eb) !important; color: white !important;
    font-weight: 700 !important; box-shadow: 0 3px 8px rgba(59,130,246,0.5) !important;
}
[data-testid="stSidebar"] .stButton button:disabled {
    background: #334155 !important; color: #64748b !important; cursor: default !important; opacity: 1 !important;
}
[data-testid="stSidebar"] .stButton button[aria-label="◀"],
[data-testid="stSidebar"] .stButton button[aria-label="▶"] {
    background: #334155 !important; color: #94a3b8 !important; min-height: 34px !important; font-size: 16px !important;
}

/* 侧边栏年月下拉框字体 */
[data-testid="stSidebar"] div[data-testid="stSelectbox"] label { display: none !important; }
[data-testid="stSidebar"] div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    font-size: 18px !important; font-weight: 600 !important; color: #f1f5f9 !important;
    min-height: 36px !important;
}
[data-testid="stSidebar"] div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {
    width: 20px !important; height: 20px !important;
}

/* 侧边栏 Quick Stats */
.sidebar-stats { background: #0f172a; border-radius: 10px; padding: 12px 16px; margin-top: 12px; }
.sidebar-stats .stat-row { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #334155; }
.sidebar-stats .stat-row:last-child { border-bottom: none; }
.sidebar-stats .stat-label { color: #94a3b8; font-size: 14px; }
.sidebar-stats .stat-value { color: #f1f5f9; font-size: 15px; font-weight: 600; }
.sidebar-stats .health-ok { color: #10b981; font-weight: 700; }
.sidebar-stats .health-bad { color: #ef4444; font-weight: 700; }

/* 市场环境条 — 字体大小与原页面一致 */
.env-bar {
    display: flex; align-items: center; gap: 24px; padding: 10px 20px;
    background: #1e293b; border-radius: 10px; margin-bottom: 14px;
    font-size: 15px; color: #e2e8f0;
}
.env-bar .env-label { font-size: 14px; color: #94a3b8; margin-right: 4px; }
.env-bar .env-value { font-size: 16px; font-weight: 700; }

/* 股票表格 */
.stock-card { background: #1e293b; border-radius: 12px; padding: 16px; box-shadow: 0 8px 20px rgba(15,23,42,0.5); overflow-x: auto; }
.stock-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
.stock-table thead { position: sticky; top: 0; z-index: 10; }
.stock-table thead th { background: #334155; color: #cbd5e1; font-size: 15px; font-weight: 600; letter-spacing: 0.5px; padding: 10px 10px; text-align: center; border-bottom: none; }
.stock-table tbody td { color: #e2e8f0; font-size: 16px; padding: 10px 10px; border-bottom: 1px solid #334155; transition: background 0.15s; text-align: center; }
.stock-table tbody tr:hover { background: #334155; }
.stock-table .rank-cell { font-weight: 700; font-size: 16px; }
.stock-table .rank-1 { color: #fbbf24; } .stock-table .rank-2 { color: #d1d5db; } .stock-table .rank-3 { color: #f97316; }
.stock-table .code-cell { color: #60a5fa; font-size: 16px; font-weight: 600; }
.stock-table .name-cell { font-weight: 600; font-size: 16px; color: #f1f5f9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stock-table .species-cell { color: #93c5fd; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stock-table .score-positive { color: #10b981; font-size: 16px; font-weight: 600; }
.stock-table .score-neutral { color: #60a5fa; font-size: 16px; }
.stock-table .score-low { color: #94a3b8; font-size: 16px; }
.stock-table .close-cell { color: #e2e8f0; font-size: 16px; font-weight: 500; }
.stock-table .change-up { color: #ef4444; font-weight: 600; font-size: 16px; }
.stock-table .change-down { color: #10b981; font-weight: 600; font-size: 16px; }
.stock-table .change-flat { color: #94a3b8; font-size: 16px; }

/* 物种详情卡片 */
.species-detail-card { background: #0f172a; border-radius: 10px; padding: 16px; margin-bottom: 12px; border: 1px solid #334155; }
.species-detail-card .sp-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.species-detail-card .sp-name { font-size: 17px; font-weight: 700; color: #93c5fd; }
.species-detail-card .sp-type { font-size: 14px; padding: 3px 10px; border-radius: 4px; font-weight: 600; }
.species-detail-card .sp-desc { font-size: 14px; color: #94a3b8; margin-bottom: 10px; line-height: 1.6; }
.species-detail-card .sp-metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 10px; }
.species-detail-card .sp-metric { text-align: center; }
.species-detail-card .sp-metric-label { font-size: 12px; color: #64748b; }
.species-detail-card .sp-metric-value { font-size: 15px; font-weight: 600; color: #f1f5f9; }
.species-detail-card .genome-section { margin-top: 10px; }
.species-detail-card .genome-title { font-size: 14px; color: #93c5fd; font-weight: 600; margin-bottom: 6px; }
.species-detail-card .factor-chip { display: inline-block; padding: 3px 10px; border-radius: 4px; font-size: 13px; margin: 2px; font-weight: 500; }
.species-detail-card .factor-chip.primitive { background: rgba(59,130,246,0.15); border: 1px solid rgba(59,130,246,0.3); color: #93c5fd; }
.species-detail-card .factor-chip.derived { background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.3); color: #6ee7b7; }
.species-detail-card .factor-chip.event { background: rgba(245,158,11,0.15); border: 1px solid rgba(245,158,11,0.3); color: #fbbf24; }
.species-detail-card .factor-chip.combo_event { background: rgba(139,92,246,0.15); border: 1px solid rgba(139,92,246,0.3); color: #a78bfa; }
.species-detail-card .factor-logic { font-size: 13px; color: #94a3b8; margin-top: 6px; line-height: 1.5; }
</style>
""", unsafe_allow_html=True)

# ===== 数据加载 =====
# 加载两套系统的可用日期
civ_dates = load_available_dates("civilization")
acos_dates = load_available_dates("acos21")
trading_days = load_trading_days_from_cs()  # CS数据覆盖的所有交易日

# 合并两套日期用于日历显示
all_dates_set = set(civ_dates) | set(acos_dates)
dates = sorted(all_dates_set, reverse=True)

if not dates and not trading_days:
    st.warning("暂无预测数据，请先运行 `dh update` 更新数据，再运行 `th civilization v2-predict` 或 ACOS 2.1 replay")
    st.stop()

dates_set = all_dates_set

# ===== 判断日期是否可预测 =====
def _is_future_date(ds: str) -> bool:
    """判断是否为未来日期（当天20点前也算未来）"""
    today = date.today()
    target = date.fromisoformat(ds)
    if target > today:
        return True
    if target == today:
        now = datetime.now()
        if now.hour < 20:
            return True
    return False

def _has_cs_data(ds: str) -> bool:
    """判断该日期是否有CS数据（即数据已更新）"""
    return ds in trading_days

def _can_predict(ds: str) -> tuple[bool, str]:
    """判断该日期是否可以触发预测，返回 (can_predict, reason)

    可预测条件:
    1. 是交易日且有CS数据
    2. 不是未来日期
    """
    if _is_future_date(ds):
        return False, "未来日期，数据尚未生成"
    if not _has_cs_data(ds):
        return False, "非交易日或数据未更新，请先执行 dh update"
    return True, ""

def _run_prediction(ds: str) -> bool:
    """触发指定日期的预测，返回是否成功"""
    try:
        cmd = [
            sys.executable, "trainhub.py",
            "civilization", "v2-predict",
            "--date", ds,
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd="/home/falltree/zt-lab",
            timeout=300,
        )
        if result.returncode == 0:
            return True
        else:
            st.error(f"预测失败: {result.stderr[-500:] if result.stderr else '未知错误'}")
            return False
    except subprocess.TimeoutExpired:
        st.error("预测超时（5分钟），请手动执行")
        return False
    except Exception as e:
        st.error(f"预测执行异常: {e}")
        return False

# ===== 辅助函数 =====
def _first_date_with_data(year: int, month: int) -> str:
    prefix = f"{year}-{month:02d}-"
    for d in dates:
        if d.startswith(prefix):
            return d
    return None

def _last_trading_day_in_month(year: int, month: int) -> str:
    prefix = f"{year}-{month:02d}-"
    for d in reversed(dates):
        if d.startswith(prefix):
            return d
    last_day = calendar.monthrange(year, month)[1]
    return f"{year}-{month:02d}-{last_day:02d}"

# ===== 初始化 =====
if "selected_date" not in st.session_state:
    st.session_state.selected_date = dates[0] if dates else str(date.today())
if "active_source" not in st.session_state:
    st.session_state.active_source = "civilization"

# ===== 导航回调（on_click/on_change 在脚本重跑前执行，可安全修改 session_state） =====
def _sync_selectbox_to_date():
    """将 sel_year/sel_month 同步到 selected_date 对应的年月"""
    new_date = date.fromisoformat(st.session_state.selected_date)
    st.session_state.sel_year = new_date.year
    st.session_state.sel_month = new_date.month - 1  # 0-indexed for selectbox

def _prev_month():
    cur = date.fromisoformat(st.session_state.selected_date)
    y, m = cur.year, cur.month
    ny, nm = (y - 1, 12) if m == 1 else (y, m - 1)
    first_d = _first_date_with_data(ny, nm)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(ny, nm)
    _sync_selectbox_to_date()

def _next_month():
    cur = date.fromisoformat(st.session_state.selected_date)
    y, m = cur.year, cur.month
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    first_d = _first_date_with_data(ny, nm)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(ny, nm)
    _sync_selectbox_to_date()

def _on_year_change():
    new_year = st.session_state.sel_year
    cur = date.fromisoformat(st.session_state.selected_date)
    first_d = _first_date_with_data(new_year, cur.month)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(new_year, cur.month)

def _on_month_change():
    new_month = st.session_state.sel_month + 1
    cur = date.fromisoformat(st.session_state.selected_date)
    first_d = _first_date_with_data(cur.year, new_month)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(cur.year, new_month)

def _select_cal_day(ds):
    st.session_state.selected_date = ds
    _sync_selectbox_to_date()

def _select_cal_day_predict(ds):
    st.session_state.selected_date = ds
    st.session_state.trigger_predict = ds
    _sync_selectbox_to_date()

# ===== 侧边栏：日历 + Quick Stats =====
with st.sidebar:
    sel_date = date.fromisoformat(st.session_state.selected_date)
    year, month = sel_date.year, sel_date.month

    # 数据源切换
    civ_dates_set = set(civ_dates)
    acos_dates_set = set(acos_dates)

    def _on_source_change():
        st.session_state.active_source = st.session_state.source_selector

    source_col1, source_col2 = st.columns(2)
    with source_col1:
        st.button(
            "🏛 ACOS v2",
            key="btn_civ",
            type="primary" if st.session_state.active_source == "civilization" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"active_source": "civilization"}),
        )
    with source_col2:
        st.button(
            "🧬 ACOS 2.1",
            key="btn_acos",
            type="primary" if st.session_state.active_source == "acos21" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"active_source": "acos21"}),
        )

    active_source = st.session_state.active_source

    # 月份导航：◀ 年份下拉 月份下拉 ▶
    all_years = list(range(2014, date.today().year + 1))
    all_months = list(range(1, 13))
    year_idx = all_years.index(year) if year in all_years else 0

    nav1, nav2, nav3, nav4 = st.columns([1, 4, 3, 1])
    with nav1:
        st.button("◀", key="prev_month", on_click=_prev_month)
    with nav2:
        sel_year = st.selectbox("年", all_years, index=year_idx, format_func=lambda y: f"{y}", key="sel_year", on_change=_on_year_change, label_visibility="collapsed")
    with nav3:
        month_labels = [f"{m:02d}" for m in all_months]
        sel_month_idx = st.selectbox("月", range(len(all_months)), index=month - 1, format_func=lambda i: month_labels[i], key="sel_month", on_change=_on_month_change, label_visibility="collapsed")
    with nav4:
        st.button("▶", key="next_month", on_click=_next_month)

    # 日历网格
    hdr = st.columns(7)
    for i, name in enumerate(["日", "一", "二", "三", "四", "五", "六"]):
        with hdr[i]:
            st.markdown(f"<div style='text-align:center;font-weight:600;color:#64748b;font-size:13px;'>{name}</div>", unsafe_allow_html=True)

    cal = calendar.Calendar(firstweekday=6)
    for week in cal.monthdayscalendar(year, month):
        cols = st.columns(7)
        for i, day in enumerate(week):
            with cols[i]:
                if day == 0:
                    st.write("")
                else:
                    ds = f"{year}-{month:02d}-{day:02d}"
                    has_civ = ds in civ_dates_set
                    has_acos = ds in acos_dates_set
                    has_data = has_civ or has_acos
                    is_selected = ds == st.session_state.selected_date

                    # 数据源指示点
                    if has_civ and has_acos:
                        dot = '<span style="font-size:8px;color:#10b981;">●</span><span style="font-size:8px;color:#60a5fa;">●</span>'
                    elif has_civ:
                        dot = '<span style="font-size:8px;color:#10b981;">●</span>'
                    elif has_acos:
                        dot = '<span style="font-size:8px;color:#60a5fa;">●</span>'
                    else:
                        dot = ""

                    if is_selected:
                        st.button(str(day), key=f"cal_{ds}", type="primary", use_container_width=True)
                    elif has_data:
                        st.button(str(day), key=f"cal_{ds}", on_click=_select_cal_day, args=(ds,), use_container_width=True)
                    else:
                        can_predict, reason = _can_predict(ds)
                        if can_predict:
                            st.button(str(day), key=f"cal_{ds}", on_click=_select_cal_day_predict, args=(ds,), use_container_width=True)
                        else:
                            st.button(str(day), key=f"cal_{ds}", disabled=True, use_container_width=True)

                    # 显示数据源指示点
                    if dot and not is_selected:
                        st.markdown(f"<div style='text-align:center;margin-top:-8px;'>{dot}</div>", unsafe_allow_html=True)

    # ===== Quick Stats =====
    selected_date = st.session_state.selected_date
    df_for_stats = load_top20(selected_date, source=active_source) if selected_date in dates_set else None

    score_std = "--"
    top_bot_gap = "--"
    health_status = "--"
    health_cls = ""

    if df_for_stats is not None and not df_for_stats.is_empty() and "score" in df_for_stats.columns:
        scores = df_for_stats["score"].drop_nulls().to_list()
        if scores:
            import statistics
            score_std = f"{statistics.stdev(scores):.6f}" if len(scores) > 1 else "--"
            top20_mean = sum(scores) / len(scores)
            top_bot_gap = f"{top20_mean:.6f}"
            health_status = "正常" if top20_mean > 0.05 else "警告"
            health_cls = "health-ok" if top20_mean > 0.05 else "health-bad"

    st.markdown(f"""
    <div class="sidebar-stats">
        <div class="stat-row">
            <span class="stat-label">评分标准差</span>
            <span class="stat-value">{score_std}</span>
        </div>
        <div class="stat-row">
            <span class="stat-label">顶底差距</span>
            <span class="stat-value">{top_bot_gap}</span>
        </div>
        <div class="stat-row">
            <span class="stat-label">健康度</span>
            <span class="stat-value {health_cls}">{health_status}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ===== 主区域 =====
selected_date = st.session_state.selected_date
active_source = st.session_state.active_source

# 数据源标签
source_label = "🏛 ACOS v2" if active_source == "civilization" else "🧬 ACOS 2.1"

# 处理触发预测
if st.session_state.get("trigger_predict"):
    predict_date = st.session_state.trigger_predict
    st.session_state.trigger_predict = None  # 清除触发标记

    can_predict, reason = _can_predict(predict_date)
    if not can_predict:
        st.warning(f"**{predict_date}** 无法预测：{reason}")
        st.stop()

    # 检查是否已有数据（可能replay期间已生成）
    if predict_date in dates_set:
        st.session_state.selected_date = predict_date
        st.rerun()

    # 执行预测
    with st.spinner(f"正在执行 {predict_date} 的预测，请稍候..."):
        success = _run_prediction(predict_date)

    if success:
        # 刷新可用日期
        civ_dates = load_available_dates("civilization")
        acos_dates = load_available_dates("acos21")
        dates_set = set(civ_dates) | set(acos_dates)
        st.session_state.selected_date = predict_date
        st.success(f"**{predict_date}** 预测完成！")
        st.rerun()
    else:
        st.stop()

if selected_date not in dates_set:
    # 无预测数据，判断原因
    can_predict, reason = _can_predict(selected_date)
    if can_predict:
        st.info(f"**{selected_date}** 暂无Top20数据。点击日历中该日期的按钮可自动触发预测。")
    else:
        st.warning(f"**{selected_date}** 暂无Top20数据：{reason}")
    st.stop()

# 加载Top20数据（按当前source）
df = load_top20(selected_date, source=active_source)
if df is None or df.is_empty():
    # 当前source无数据，尝试另一个source
    other_source = "acos21" if active_source == "civilization" else "civilization"
    df = load_top20(selected_date, source=other_source)
    if df is not None and not df.is_empty():
        other_label = "🏛 ACOS v2" if other_source == "civilization" else "🧬 ACOS 2.1"
        st.info(f"当前数据源 {source_label} 无此日数据，已自动切换到 {other_label}")
        active_source = other_source
    else:
        st.error(f"加载 {selected_date} 的Top20数据失败（两套系统均无数据）")
        st.stop()

# ===== 从daily_summary获取每日市场环境 (解耦: 不依赖系统代码) =====
regime = "unknown"
risk = "neutral"
strategy = "balanced"
niche_sig = ""
n_species = 0
species_weights = {}

# 从daily_summary.parquet获取当日regime (replay输出)
summary_df = load_daily_summary(source=active_source)
if not summary_df.is_empty() and "date" in summary_df.columns:
    day_row = summary_df.filter(pl.col("date") == selected_date)
    if not day_row.is_empty():
        row_data = day_row.row(0, named=True)
        regime = row_data.get("regime", "unknown")
        # 映射 regime → risk
        if regime in ("bear",):
            risk = "risk_off"
            strategy = "defensive"
        elif regime in ("bull",):
            risk = "risk_on"
            strategy = "aggressive"
        elif regime in ("volatile",):
            risk = "risk_on"
            strategy = "balanced"
        else:
            risk = "neutral"
            strategy = "balanced"
    else:
        # 回退到最近的记录
        earlier = summary_df.filter(pl.col("date") <= selected_date).sort("date", descending=True)
        if not earlier.is_empty():
            row_data = earlier.row(0, named=True)
            regime = row_data.get("regime", "unknown")
            if regime in ("bear",):
                risk = "risk_off"
                strategy = "defensive"
            elif regime in ("bull",):
                risk = "risk_on"
                strategy = "aggressive"
            elif regime in ("volatile",):
                risk = "risk_on"
                strategy = "balanced"
            else:
                risk = "neutral"
                strategy = "balanced"

# 从prediction_log补充物种权重和niche信息
pred_log = load_prediction_log()
alloc_df = load_allocation_history()

if not pred_log.is_empty() and "date" in pred_log.columns:
    # 去重：每个日期只取最后一条
    pred_log_dedup = pred_log.sort("date").group_by("date").last()
    log_row = pred_log_dedup.filter(pl.col("date") == selected_date)
    if not log_row.is_empty():
        if not niche_sig and "niche_signature" in log_row.columns:
            niche_sig = str(log_row["niche_signature"][0])
        sw_str = log_row["species_weights"][0] if "species_weights" in log_row.columns else "{}"
        if isinstance(sw_str, str):
            species_weights = _json.loads(sw_str)
        n_species = len(species_weights)
    else:
        # 回退到最近的记录
        earlier = pred_log_dedup.filter(pl.col("date") <= selected_date).sort("date", descending=True)
        if not earlier.is_empty():
            if not niche_sig and "niche_signature" in earlier.columns:
                niche_sig = str(earlier["niche_signature"][0])
            sw_str = earlier["species_weights"][0] if "species_weights" in earlier.columns else "{}"
            if isinstance(sw_str, str):
                species_weights = _json.loads(sw_str)
            n_species = len(species_weights)

# 从top20的contributing_species推断物种信息
if "contributing_species" in df.columns:
    all_species_ids = set()
    for val in df["contributing_species"].to_list():
        if isinstance(val, str):
            try:
                for s in _json.loads(val):
                    all_species_ids.add(s)
            except:
                all_species_ids.add(val)
        elif isinstance(val, list):
            all_species_ids.update(val)
    if all_species_ids and not species_weights:
        n_species = len(all_species_ids)

if not alloc_df.is_empty() and "date" in alloc_df.columns:
    alloc_row = alloc_df.filter(pl.col("date") == selected_date)
    if not alloc_row.is_empty():
        if not niche_sig and "niche_signature" in alloc_row.columns:
            niche_sig = str(alloc_row["niche_signature"][0])

sa_str = "{}"
if not alloc_df.is_empty() and "date" in alloc_df.columns:
    # 去重：每个日期只取最后一条
    alloc_dedup = alloc_df.sort("date").group_by("date").last()
    alloc_row = alloc_dedup.filter(pl.col("date") == selected_date)
    if not alloc_row.is_empty() and "strategy_allocation" in alloc_row.columns:
        sa_str = alloc_row["strategy_allocation"][0]
    else:
        earlier_alloc = alloc_dedup.filter(pl.col("date") <= selected_date).sort("date", descending=True)
        if not earlier_alloc.is_empty() and "strategy_allocation" in earlier_alloc.columns:
            sa_str = earlier_alloc["strategy_allocation"][0]
strategy_allocation = _json.loads(sa_str) if isinstance(sa_str, str) else sa_str

# 风险和策略直接从当日regime推导（不再依赖strategy_allocation最大值）
if regime in ("risk_off", "crisis", "bear", "panic"):
    risk = "risk_off"
    strategy = "defensive"
elif regime in ("risk_on", "bull", "euphoria"):
    risk = "risk_on"
    strategy = "aggressive"
elif regime in ("volatile",):
    risk = "risk_on"
    strategy = "balanced"
else:
    # neutral, range, sideways
    risk = "neutral"
    strategy = "balanced"

# ===== 物种名称映射 =====
species_df = load_species_registry(source=active_source)
species_name_map = {}
species_detail_map = {}

if not species_df.is_empty():
    for sp_row in species_df.iter_rows(named=True):
        sid = sp_row.get("species_id", "")
        sp_name = sp_row.get("species_name", sid)
        # 显示格式：物种名(物种ID)，如 "守护者-反转防守(SP_001)"
        species_name_map[sid] = f"{sp_name}({sid})"
        species_detail_map[sid] = sp_row

# ===== 为每只股票分配物种 =====
if "contributing_species" in df.columns:
    def _parse_contrib(val):
        if isinstance(val, str):
            try:
                return _json.loads(val)
            except:
                return [val]
        elif isinstance(val, list):
            return val
        return []

    sp_assignments = []
    sp_id_assignments = []
    for val in df["contributing_species"].to_list():
        contribs = _parse_contrib(val)
        if contribs:
            # 显示所有贡献物种，用逗号分隔
            names = [species_name_map.get(c, c) for c in contribs]
            sp_assignments.append(" ".join(names))
            sp_id_assignments.append(contribs[0])
        else:
            sp_assignments.append("-")
            sp_id_assignments.append("")
    df = df.with_columns([
        pl.Series("species_name", sp_assignments),
        pl.Series("species_id", sp_id_assignments),
    ])
elif "species_name" not in df.columns:
    df = df.with_columns([
        pl.lit("-").alias("species_name"),
        pl.lit("").alias("species_id"),
    ])

# ===== 收盘价 =====
symbols = df["symbol"].to_list()

if "pick_close" not in df.columns:
    closes_on_date = load_closes_on_date(selected_date, symbols)
    if closes_on_date:
        df = df.with_columns(
            pl.col("symbol").map_elements(lambda s: closes_on_date.get(s), return_dtype=pl.Float64).alias("pick_close")
        )
    else:
        df = df.with_columns(pl.lit(None).cast(pl.Float64).alias("pick_close"))

latest_closes = load_latest_closes(symbols)

# ===== 市场环境条（字体大小与原页面一致） =====
regime_color = {
    # Behavioral Regime
    "risk_on": "#10b981", "risk_off": "#ef4444", "neutral": "#60a5fa",
    "volatile": "#8b5cf6", "crisis": "#f97316",
    # Legacy Regime
    "bull": "#10b981", "bear": "#ef4444", "range": "#60a5fa",
    "euphoria": "#f59e0b", "panic": "#f97316",
    "unknown": "#64748b",
}
risk_color = {"risk_on": "#10b981", "neutral": "#94a3b8", "risk_off": "#ef4444", "unknown": "#64748b"}
strategy_color = {"aggressive": "#10b981", "defensive": "#3b82f6", "stable": "#f59e0b", "balanced": "#a78bfa"}

species_counts = df.group_by("species_name").len().sort("len", descending=True) if "species_name" in df.columns else None
top_species = str(species_counts["species_name"][0]) if species_counts is not None and not species_counts.is_empty() else "-"

niche_html = f'<span><span class="env-label">生态位</span><span class="env-value" style="color:#c084fc">{niche_sig}</span></span>' if niche_sig else ""
source_badge = f'<span><span class="env-label">数据源</span><span class="env-value" style="color:#fbbf24">{source_label}</span></span>'
env_html = f"""
<div class="env-bar">
    {source_badge}
    <span><span class="env-label">市场</span><span class="env-value" style="color:{regime_color.get(regime, '#94a3b8')}">{REGIME_LABELS.get(regime, regime)}</span></span>
    <span><span class="env-label">风险</span><span class="env-value" style="color:{risk_color.get(risk, '#94a3b8')}">{RISK_LABELS.get(risk, risk)}</span></span>
    <span><span class="env-label">策略</span><span class="env-value" style="color:{strategy_color.get(strategy, '#94a3b8')}">{STRATEGY_LABELS.get(strategy, strategy)}</span></span>
    {niche_html}
    <span><span class="env-label">主物种</span><span class="env-value" style="color:#93c5fd">{top_species}</span></span>
    <span><span class="env-label">集成</span><span class="env-value" style="color:#34d399">{n_species}个</span></span>
</div>
"""
st.markdown(env_html, unsafe_allow_html=True)

# ===== 上榜统计（直接从parquet读取，不计算） =====
# consecutive_days, total_days, is_new 已在生成top20时计算并保存

# ===== Top20 表格 =====
table_html = """<div class="stock-card">
<table class="stock-table">
<thead><tr>
    <th style="width:5%;">#</th>
    <th style="width:10%;">代码</th>
    <th style="width:14%;">名称</th>
    <th style="width:12%;">选出物种</th>
    <th style="width:10%;">Alpha分</th>
    <th style="width:8%;">上榜</th>
    <th style="width:12%;">选出日收盘</th>
    <th style="width:12%;">最新收盘</th>
    <th style="width:9%;">涨跌</th>
</tr></thead><tbody>
"""

for row in df.iter_rows(named=True):
    rank = row.get("rank", 0)
    symbol = row.get("symbol", "")
    name = row.get("name", "")
    sp_name = str(row.get("species_name", ""))
    score = row.get("score", 0) or 0
    pick_close = row.get("pick_close")

    lc = latest_closes.get(symbol)
    latest_close = lc if not isinstance(lc, tuple) else lc[0]

    if latest_close is not None and pick_close is not None and pick_close != 0:
        change_pct = (latest_close - pick_close) / pick_close * 100
    else:
        change_pct = None

    rank_cls = f"rank-{rank}" if isinstance(rank, int) and rank <= 3 else ""
    if score > 0.5:
        score_cls = "score-positive"
    elif score > 0.1:
        score_cls = "score-neutral"
    else:
        score_cls = "score-low"

    score_str = f"{score:.4f}" if score is not None else "-"
    pick_str = f"{pick_close:.2f}" if pick_close is not None else "-"
    latest_str = f"{latest_close:.2f}" if latest_close is not None else "-"

    if change_pct is not None:
        if change_pct > 0:
            change_cls, change_str = "change-up", f"+{change_pct:.2f}%"
        elif change_pct < 0:
            change_cls, change_str = "change-down", f"{change_pct:.2f}%"
        else:
            change_cls, change_str = "change-flat", "0.00%"
    else:
        change_cls, change_str = "change-flat", "-"

    # 上榜统计：从parquet字段读取
    is_new = row.get("is_new", False)
    consecutive_days = row.get("consecutive_days", 1)
    total_days = row.get("total_days", 1)

    if is_new:
        streak_html = '<span style="color:#10b981;font-weight:700;">首次上榜</span>'
    else:
        streak_html = f'<span style="color:#f59e0b;font-weight:600;">{consecutive_days}/{total_days}</span>'

    # 首次上榜整行高亮
    row_bg = ' style="background:rgba(16,185,129,0.08);"' if is_new else ''

    table_html += f"""
<tr{row_bg}>
    <td class="rank-cell {rank_cls}">{rank}</td>
    <td class="code-cell">{symbol}</td>
    <td class="name-cell">{name}</td>
    <td class="species-cell">{sp_name}</td>
    <td class="{score_cls}">{score_str}</td>
    <td>{streak_html}</td>
    <td class="close-cell">{pick_str}</td>
    <td class="close-cell">{latest_str}</td>
    <td class="{change_cls}">{change_str}</td>
</tr>"""

table_html += "</tbody></table></div>"
table_html += """<div style="color:#64748b; font-size:13px; margin-top:8px; padding:0 4px;">
上榜说明：首次上榜 = 近20个交易日首次进入Top20；2/5 = 连续2天进入Top20 / 近20个交易日总上榜5天
</div>"""
st.markdown(table_html, unsafe_allow_html=True)

# ===== 物种详情（含因子偏好和Regime亲和性） =====
st.divider()
st.subheader("物种详情")

genome_df = load_genome_registry()

# 构建genome_id → factor信息映射
genome_map = {}
if not genome_df.is_empty():
    for g_row in genome_df.iter_rows(named=True):
        gid = g_row.get("genome_id", "")
        genome_map[gid] = g_row

# 因子语义映射
FACTOR_SEMANTICS = {
    "DMI": {"name": "趋向指标", "desc": "衡量趋势方向和强度", "factors": "pdi(上升)、mdi(下降)、adx(趋势强度)"},
    "DXQR": {"name": "多空强弱", "desc": "量化多空力量对比", "factors": "qd(强多)、sd(强空)、zd(涨跌)"},
    "ZLCC": {"name": "主力持仓", "desc": "追踪主力资金流向", "factors": "zl1/zl2/zl3/zl6/zl12为不同周期主力线"},
    "RSI": {"name": "相对强弱", "desc": "衡量超买超卖状态", "factors": "rsi1/rsi2/rsi3为不同周期"},
    "KDJ": {"name": "随机指标", "desc": "捕捉短期买卖信号", "factors": "k(快线)、d(慢线)、j(方向线)"},
    "CCI": {"name": "商品通道", "desc": "衡量价格偏离统计平均的程度", "factors": "cci"},
    "ADTM": {"name": "动态动量", "desc": "衡量价格变化的加速度", "factors": "adtm"},
    "VOL": {"name": "成交量", "desc": "量价关系分析", "factors": "vol(量)、mavol5/mavol35(均量)"},
    "BOLL": {"name": "布林带", "desc": "衡量价格波动区间", "factors": "ub(上轨)、lb(下轨)、mb(中轨)、band_width(带宽)、bb(位置)"},
    "MACD": {"name": "指数平滑异同", "desc": "趋势跟踪指标", "factors": "dif(差离值)、dea(信号线)、macd(柱状)"},
}

# 根据策略类型推断因子组合
STRATEGY_FACTORS = {
    "Guardian": ["BOLL", "VOL", "ADTM", "DMI"],
    "Hunter": ["MACD", "RSI", "KDJ", "CCI", "DXQR"],
    "Citizen": ["MACD", "RSI", "KDJ", "DXQR", "ZLCC", "CCI"],
    "Explorer": ["MACD", "RSI", "KDJ", "CCI", "DXQR", "ZLCC", "BOLL", "VOL", "ADTM", "DMI"],
}

# Regime亲和性映射
REGIME_AFFINITY = {
    "Guardian": {"regimes": ["risk_off", "neutral", "crisis", "bear", "range", "panic"], "label": "风险规避/中性/危机", "desc": "在市场下跌和震荡中表现稳健，偏好低波动防御性股票"},
    "Hunter": {"regimes": ["risk_on", "volatile", "bull", "euphoria"], "label": "风险偏好/高波动", "desc": "在市场上涨中捕捉超额收益，偏好高弹性突破性股票"},
    "Citizen": {"regimes": ["risk_on", "risk_off", "neutral", "bull", "bear", "range"], "label": "全市场状态", "desc": "根据市场状态灵活调整，综合多因子信号选股"},
    "Explorer": {"regimes": ["neutral", "volatile", "range", "euphoria"], "label": "震荡/高波动", "desc": "尝试新因子组合和事件驱动策略"},
}
REGIME_ZH = {
    # Behavioral Regime
    "risk_on": "风险偏好", "risk_off": "风险规避", "neutral": "中性",
    "volatile": "高波动", "crisis": "危机",
    # Legacy Regime
    "bull": "牛市", "bear": "熊市", "range": "震荡",
    "euphoria": "狂热", "panic": "恐慌",
}

if not species_df.is_empty():
    # 获取今天参与预测的物种ID
    active_species_ids = list(species_weights.keys()) if species_weights else []

    # 如果没有从log获取到，使用表格中出现的species_id反查
    if not active_species_ids and "species_id" in df.columns:
        active_species_ids = [s for s in df["species_id"].unique().to_list() if s]

    # 显示每个物种卡片
    display_species = species_df
    if active_species_ids:
        display_species = species_df.filter(pl.col("species_id").is_in(active_species_ids))

    if display_species.is_empty():
        display_species = species_df.filter(pl.col("active") == True) if "active" in species_df.columns else species_df

    for sp_row in display_species.iter_rows(named=True):
        sid = sp_row.get("species_id", "")
        sname = sp_row.get("species_name", sid)
        stype = sp_row.get("strategy_type", "")
        genome_ids_str = sp_row.get("genome_ids", "")

        # 权重
        weight = species_weights.get(sid, 0)

        # 解析genome_ids
        genome_ids = []
        if genome_ids_str and isinstance(genome_ids_str, str):
            genome_ids = [g.strip() for g in genome_ids_str.split(",") if g.strip()]

        # 获取基因组详情
        genome_details = []
        for gid in genome_ids:
            ginfo = genome_map.get(gid)
            if ginfo:
                genome_details.append(ginfo)

        # 如果没有genome_ids，根据策略类型推断因子
        inferred_factors = STRATEGY_FACTORS.get(stype, [])

        # 构建因子chips HTML
        factor_chips_html = ""
        factor_logic_html = ""

        if genome_details:
            factor_sources = set()
            for gd in genome_details:
                src = gd.get("source_factor", "")
                gtype = gd.get("genome_type", "primitive")
                expr = gd.get("expression", "")
                label = gd.get("semantic_label", "")
                desc = gd.get("semantic_description", "")
                factor_sources.add(src)

                chip_cls = gtype if gtype in ("primitive", "derived", "event", "combo_event") else "primitive"
                factor_chips_html += f'<span class="factor-chip {chip_cls}">{src}→{expr}</span>'

                if label or desc:
                    factor_logic_html += f'<div class="factor-logic">• {src}→{expr}: {label or desc}</div>'

            for src in factor_sources:
                sem = FACTOR_SEMANTICS.get(src)
                if sem:
                    factor_logic_html += f'<div class="factor-logic">【{sem["name"]}】{sem["desc"]}，{sem["factors"]}</div>'
        elif inferred_factors:
            for f in inferred_factors:
                sem = FACTOR_SEMANTICS.get(f)
                if sem:
                    factor_chips_html += f'<span class="factor-chip primitive">{f}({sem["name"]})</span>'
                    factor_logic_html += f'<div class="factor-logic">【{sem["name"]}】{sem["desc"]}，{sem["factors"]}</div>'

        # Regime亲和性
        affinity = REGIME_AFFINITY.get(stype, {})
        regime_html = ""
        if affinity:
            regime_labels = "、".join([REGIME_ZH.get(r, r) for r in affinity.get("regimes", [])])
            regime_html = f'<div class="factor-logic"><span style="color:#f59e0b;">Regime亲和性: {affinity["label"]}</span> — {affinity["desc"]}</div>'

        # genome_ids展示
        genome_ids_html = ""
        if genome_ids:
            genome_ids_html = f'<div class="factor-logic">基因组ID: {", ".join(genome_ids)}</div>'

        # 类型颜色 — 基于物种家族
        family_colors = {
            "reversal": "#10b981", "momentum": "#ef4444", "volume_price": "#60a5fa",
            "breakout": "#f59e0b", "quality": "#8b5cf6", "rotation": "#06b6d4",
        }
        family_bg = {
            "reversal": "rgba(16,185,129,0.15)", "momentum": "rgba(239,68,68,0.15)", "volume_price": "rgba(96,165,250,0.15)",
            "breakout": "rgba(245,158,11,0.15)", "quality": "rgba(139,92,246,0.15)", "rotation": "rgba(6,182,212,0.15)",
        }
        # 兼容旧策略类型名
        type_colors = {"Guardian": "#10b981", "Hunter": "#ef4444", "Citizen": "#60a5fa", "Explorer": "#f59e0b"}
        type_bg = {"Guardian": "rgba(16,185,129,0.15)", "Hunter": "rgba(239,68,68,0.15)", "Citizen": "rgba(96,165,250,0.15)", "Explorer": "rgba(245,158,11,0.15)"}
        # 优先使用family颜色
        semantic = sp_row.get("semantic_label", stype)
        sp_color = family_colors.get(semantic, type_colors.get(stype, "#94a3b8"))
        sp_bg = family_bg.get(semantic, type_bg.get(stype, "rgba(51,65,85,0.15)"))

        with st.expander(f"🧬 {sname} ({sid}) — 权重: {weight:.1%}", expanded=False):
            st.markdown(f"""
            <div class="species-detail-card">
                <div class="sp-header">
                    <span class="sp-name">{sname}</span>
                    <span class="sp-type" style="background:{sp_bg};color:{sp_color}">{stype}</span>
                </div>
                <div class="sp-metrics">
                    <div class="sp-metric"><div class="sp-metric-label">策略类型</div><div class="sp-metric-value">{sname}</div></div>
                    <div class="sp-metric"><div class="sp-metric-label">预测权重</div><div class="sp-metric-value">{f"{weight:.1%}"}</div></div>
                </div>
                <div class="genome-section">
                    <div class="genome-title">因子偏好 {'(' + str(len(genome_details)) + '个基因组)' if genome_details else '(推断)'}</div>
                    {factor_chips_html}
                    {factor_logic_html}
                    {regime_html}
                    {genome_ids_html}
                </div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.info("暂无物种注册表数据")
