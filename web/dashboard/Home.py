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
    load_trading_days_from_cs, load_daily_summary, load_pullback_signals, load_sell_signals, search_stock,
    load_empty_pick_dates, load_cross_category_resonance, load_cross_mp_alpha_resonance,
)

# 缓存收盘价加载，避免每次交互重复扫描通达信文件
@st.cache_data(ttl=60, show_spinner=False)
def _cached_closes_on_date(target_date: str, symbols_tuple: tuple) -> dict:
    return load_closes_on_date(target_date, list(symbols_tuple))

@st.cache_data(ttl=60, show_spinner=False)
def _cached_latest_closes(symbols_tuple: tuple) -> dict:
    return load_latest_closes(list(symbols_tuple))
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
/* 有数据的按钮 — 绿色 */
[data-testid="stSidebar"] .stButton button:not([disabled]):not([kind="primary"]):not([aria-label="◀"]):not([aria-label="▶"]):not([aria-label*="月"]) {
    background: linear-gradient(135deg, #059669, #10b981) !important; color: white !important; font-weight: 700 !important;
}
[data-testid="stSidebar"] .stButton button:not([disabled]):not([kind="primary"]):not([aria-label="◀"]):not([aria-label="▶"]):not([aria-label*="月"]):hover {
    background: linear-gradient(135deg, #047857, #059669) !important; box-shadow: 0 3px 8px rgba(16,185,129,0.4) !important;
}
/* 选中按钮 — 蓝色 */
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: linear-gradient(135deg, #3b82f6, #2563eb) !important; color: white !important;
    font-weight: 700 !important; box-shadow: 0 3px 8px rgba(59,130,246,0.5) !important;
}
/* 禁用按钮 — 灰色 */
[data-testid="stSidebar"] .stButton button:disabled {
    background: #334155 !important; color: #64748b !important; cursor: default !important; opacity: 1 !important;
}
[data-testid="stSidebar"] .stButton button[aria-label="◀"],
[data-testid="stSidebar"] .stButton button[aria-label="▶"] {
    background: #334155 !important; color: #94a3b8 !important; min-height: 34px !important; font-size: 16px !important;
}

/* 侧边栏年月下拉框字体 */
[data-testid="stSidebar"] div[data-testid="stSelectbox"] label { display: none !important; }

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
.stock-table .code-cell { color: #60a5fa; font-size: 18px; font-weight: 600; }
.stock-table .name-cell { font-weight: 600; font-size: 16px; color: #f1f5f9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stock-table .species-cell { color: #93c5fd; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stock-table .score-positive { color: #10b981; font-size: 16px; font-weight: 600; }
.stock-table .score-neutral { color: #60a5fa; font-size: 16px; }
.stock-table .score-low { color: #94a3b8; font-size: 16px; }
.stock-table .close-cell { color: #e2e8f0; font-size: 18px; font-weight: 500; }
.stock-table .change-up { color: #ef4444; font-weight: 600; font-size: 18px; }
.stock-table .change-down { color: #10b981; font-weight: 600; font-size: 18px; }
.stock-table .change-flat { color: #94a3b8; font-size: 18px; }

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

/* 导航按钮样式 */
.nav-bar {
    display: flex; gap: 12px; padding: 6px 0;
}
.nav-bar a {
    display: inline-block; padding: 6px 24px; border-radius: 6px; font-size: 16px; font-weight: 700;
    text-decoration: none; line-height: 1.5;
}
.nav-top20 { background: linear-gradient(135deg,#1e3a5f,#1e40af); color: #93c5fd; border: 1px solid #3b82f6; }
.nav-top20:hover { background: linear-gradient(135deg,#1e40af,#2563eb); color: #bfdbfe; }
.nav-pullback { background: linear-gradient(135deg,#3b1f0b,#92400e); color: #fbbf24; border: 1px solid #f59e0b; }
.nav-pullback:hover { background: linear-gradient(135deg,#92400e,#b45309); color: #fde68a; }

/* 侧边栏搜索框字体放大 */
[data-testid="stSidebar"] input[data-testid="stTextInput"] {
    font-size: 18px !important; min-height: 42px !important;
}
[data-testid="stSidebar"] input[data-testid="stTextInput"]::placeholder {
    font-size: 16px !important;
}
</style>
""", unsafe_allow_html=True)

# ===== 数据加载 =====
# 加载各数据源的可用日期
# 主页面 5 个物种: v21 / reversal / cross_mp / vtype / range_v11
v21_dates = load_available_dates("v21")
reversal_dates = load_available_dates("reversal")
cross_mp_dates = load_available_dates("cross_mp")
vtype_dates = load_available_dates("vtype")
range_v11_dates = load_available_dates("range_v11")
trading_days = load_trading_days_from_cs()  # CS数据覆盖的所有交易日
# 加载各 source 的"已预测但无符合条件选股"标记日期 (避免反复点击触发预测)
v21_empty_dates = load_empty_pick_dates("v21")
reversal_empty_dates = load_empty_pick_dates("reversal")
cross_mp_empty_dates = load_empty_pick_dates("cross_mp")
vtype_empty_dates = load_empty_pick_dates("vtype")
range_v11_empty_dates = load_empty_pick_dates("range_v11")

# 合并所有日期用于日历显示
all_dates_set = (set(v21_dates) | set(reversal_dates) | set(cross_mp_dates)
                | set(vtype_dates) | set(range_v11_dates))
dates = sorted(all_dates_set, reverse=True)

if not dates and not trading_days:
    st.warning("暂无预测数据，请先运行 `dh update` 更新数据，再运行 `th civilization v2-predict` 或 ACOS 2.1 replay")
    st.stop()

dates_set = all_dates_set

# ===== 判断日期是否可预测 =====
def _is_future_date(ds: str) -> bool:
    """判断是否为未来日期（当天19点前也算未来，因为收盘数据未同步）"""
    today = date.today()
    target = date.fromisoformat(ds)
    if target > today:
        return True
    if target == today:
        now = datetime.now()
        if now.hour < 19:  # 19点前数据尚未同步完成
            return True
    return False

def _is_weekend(ds: str) -> bool:
    """判断是否为周末"""
    target = date.fromisoformat(ds)
    return target.weekday() >= 5

def _has_cs_data(ds: str) -> bool:
    """判断该日期是否有CS数据（即数据已更新）"""
    return ds in trading_days

def _has_top20_data(ds: str, source: str = None) -> bool:
    """判断该日期是否已有top20数据（按当前选中物种检查）"""
    source = source or st.session_state.get("active_source", "v21")
    _source_dates_map = {
        "v21": v21_dates,
        "reversal": reversal_dates,
        "cross_mp": cross_mp_dates,
        "vtype": vtype_dates,
        "range_v11": range_v11_dates,
    }
    return ds in set(_source_dates_map.get(source, v21_dates))

def _is_predicted_empty(ds: str, source: str = None) -> bool:
    """判断该日期是否已标记为"已预测但无符合条件选股"（按当前选中物种检查）"""
    source = source or st.session_state.get("active_source", "v21")
    _source_empty_map = {
        "v21": v21_empty_dates,
        "reversal": reversal_empty_dates,
        "cross_mp": cross_mp_empty_dates,
        "vtype": vtype_empty_dates,
        "range_v11": range_v11_empty_dates,
    }
    return ds in _source_empty_map.get(source, set())

def _classify_date(ds: str, source: str = None) -> tuple[str, str]:
    """分类日期，返回 (category, detail)

    分类:
    - "has_data": 已有top20数据，直接显示
    - "predicted_empty": 已预测但无符合条件选股 (marker 已写), 不可重复触发预测
    - "can_predict": 交易日且有CS数据，可直接预测
    - "need_update": 交易日但缺CS数据，需先update（仅限今天或历史日期）
    - "non_trading": 非交易日（周末/节假日）
    - "future_no_data": 未来交易日，CS数据尚未生成（仅限今天收盘前）
    - "future_unavailable": 未来日期（非今天），无法预测
    - "future_non_trading": 未来非交易日
    """
    is_future = _is_future_date(ds)
    is_weekend_day = _is_weekend(ds)
    today = date.today()
    target = date.fromisoformat(ds)
    is_today_future = is_future and target == today  # 今天但收盘前

    # 未来日期（非今天）→ 不可预测
    if is_future and not is_today_future:
        if is_weekend_day:
            return "future_non_trading", "未来非交易日（周末），无法预测"
        else:
            return "future_unavailable", "未来日期，市场尚未交易"

    # 今天收盘前（19点前）→ 不可预测，数据尚未同步
    if is_today_future:
        if is_weekend_day:
            return "future_non_trading", "今日为周末，非交易日"
        return "future_unavailable", "今日19点后可更新数据并预测"

    # 历史日期
    if _has_top20_data(ds, source):
        return "has_data", "已有预测数据"

    # 历史日期无top20数据:
    # - 如果已写 empty marker → predicted_empty (灰色不可点击, 区分"未预测"vs"已预测空")
    # - 如果是今天且无 marker → can_predict (橙色可点击, 可触发predict)
    # - 如果是历史日期且无 marker → replay未覆盖或无候选, 灰色不可点击
    if _is_predicted_empty(ds, source):
        return "predicted_empty", "当日已预测，无符合条件选股"

    if _has_cs_data(ds):
        if target == today:
            return "can_predict", "今日交易日，CS数据已就绪，可预测"
        else:
            return "non_trading", "当日无符合条件选股（replay无候选）"

    if is_weekend_day:
        return "non_trading", "周末，非交易日"

    # 历史日期，非周末但无CS数据 → 可能是节假日或数据未更新
    nearby_has_cs = False
    for offset in range(1, 5):
        for d in [target - timedelta(days=offset), target + timedelta(days=offset)]:
            if str(d) in trading_days:
                nearby_has_cs = True
                break
        if nearby_has_cs:
            break

    if nearby_has_cs:
        return "non_trading", "节假日，非交易日"
    else:
        return "need_update", "交易日但数据未更新，需先执行 dh update"

def _run_datahub_update() -> bool:
    """执行datahub update all + update-index"""
    try:
        # Step 1: update all
        cmd = [sys.executable, "datahub.py", "update", "all"]
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd="/home/falltree/zt-lab",
            timeout=600,
        )
        if result.returncode != 0:
            st.error(f"datahub update 失败: {result.stderr[-500:] if result.stderr else '未知错误'}")
            return False

        # Step 2: update-index
        cmd = [sys.executable, "datahub.py", "update-index"]
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd="/home/falltree/zt-lab",
            timeout=300,
        )
        # update-index失败不终止，仅warning
        if result.returncode != 0:
            st.warning(f"update-index 失败（不影响核心预测）: {result.stderr[-200:] if result.stderr else ''}")

        return True
    except subprocess.TimeoutExpired:
        st.error("datahub update 超时（10分钟），请手动执行")
        return False
    except Exception as e:
        st.error(f"datahub update 执行异常: {e}")
        return False

def _run_prediction(ds: str) -> bool:
    """触发指定日期的预测，根据当前选中物种执行对应命令，返回是否成功"""
    source = st.session_state.get("active_source", "v21")

    # source → trainhub predict 命令映射
    # v21 使用 acos21-mp-predict (保存到 acos21_mp_top20.parquet, 与web读取路径一致)
    _predict_cmd_map = {
        "v21":       ["acos21-mp-predict"],
        "reversal":  ["reversal-predict"],
        "cross_mp":  ["cross-mp-predict"],
        "vtype":     ["vtype-predict"],
        "range_v11": ["range-v11-predict"],
        # 实验页面旧物种
        "vanguard":  ["vanguard-predict"],
        "v4":        ["v4-predict"],
        "v8":        ["v8-predict"],
    }
    cmd_names = _predict_cmd_map.get(source, ["v21-predict"])

    success = True
    for cmd_name in cmd_names:
        try:
            cmd = [
                sys.executable, "trainhub.py",
                "civilization", cmd_name,
                "--date", ds,
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                cwd="/home/falltree/zt-lab",
                timeout=300,
            )
            if result.returncode != 0:
                st.error(f"{cmd_name} 预测失败: {result.stderr[-500:] if result.stderr else '未知错误'}")
                success = False
        except subprocess.TimeoutExpired:
            st.error(f"{cmd_name} 预测超时（5分钟）")
            success = False
        except Exception as e:
            st.error(f"{cmd_name} 预测异常: {e}")
            success = False

    return success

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
    st.session_state.active_source = "v21"
# 兼容旧 session state: 将已废弃的 source 回退到 v21
elif st.session_state.active_source in ("civilization", "acos21", "vanguard", "v4", "v8"):
    st.session_state.active_source = "v21"

# ===== 导航回调（on_click/on_change 在脚本重跑前执行，可安全修改 session_state） =====
def _sync_selectbox_to_date():
    """将 sel_year/sel_month 同步到 selected_date 对应的年月"""
    new_date = date.fromisoformat(st.session_state.selected_date)
    st.session_state.sel_year = new_date.year
    st.session_state.sel_month = new_date.month - 1  # 0-indexed for selectbox

def _get_scroll_target_for_date_change():
    """日期切换时，根据当前所在区域决定滚动目标"""
    last = st.session_state.get("last_nav", "")
    if last == "pullback":
        return "pullback-section"
    elif last == "sellguard":
        return "sellguard-section"
    else:
        return "top20-section"

def _prev_month():
    cur = date.fromisoformat(st.session_state.selected_date)
    y, m = cur.year, cur.month
    ny, nm = (y - 1, 12) if m == 1 else (y, m - 1)
    first_d = _first_date_with_data(ny, nm)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(ny, nm)
    st.session_state.scroll_target = _get_scroll_target_for_date_change()
    _sync_selectbox_to_date()

def _next_month():
    cur = date.fromisoformat(st.session_state.selected_date)
    y, m = cur.year, cur.month
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    first_d = _first_date_with_data(ny, nm)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(ny, nm)
    st.session_state.scroll_target = _get_scroll_target_for_date_change()
    _sync_selectbox_to_date()

def _on_year_change():
    new_year = st.session_state.sel_year
    cur = date.fromisoformat(st.session_state.selected_date)
    first_d = _first_date_with_data(new_year, cur.month)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(new_year, cur.month)
    st.session_state.scroll_target = _get_scroll_target_for_date_change()

def _on_month_change():
    new_month = st.session_state.sel_month + 1
    cur = date.fromisoformat(st.session_state.selected_date)
    first_d = _first_date_with_data(cur.year, new_month)
    st.session_state.selected_date = first_d if first_d else _last_trading_day_in_month(cur.year, new_month)
    st.session_state.scroll_target = _get_scroll_target_for_date_change()

def _select_cal_day(ds):
    st.session_state.selected_date = ds
    st.session_state.scroll_target = _get_scroll_target_for_date_change()
    _sync_selectbox_to_date()

def _select_cal_day_predict(ds):
    st.session_state.selected_date = ds
    st.session_state.trigger_predict = ds
    st.session_state.scroll_target = _get_scroll_target_for_date_change()
    _sync_selectbox_to_date()

# ===== 侧边栏：日历 + Quick Stats =====
with st.sidebar:
    # ===== 搜索框（置顶） =====
    def _on_search_change():
        """回车触发搜索"""
        val = st.session_state.stock_search
        if val and val.strip():
            st.session_state.search_query = val.strip()
            st.session_state.scroll_target = "search-section"

    search_col, btn_col = st.columns([5, 1])
    with search_col:
        st.text_input("🔍 搜索股票", placeholder="输入代码或名称，回车搜索", key="stock_search", label_visibility="collapsed", on_change=_on_search_change)
    with btn_col:
        if st.button("🔍", key="btn_search", use_container_width=True):
            val = st.session_state.get("stock_search", "")
            if val and val.strip():
                st.session_state.search_query = val.strip()
                st.session_state.scroll_target = "search-section"

    # ===== 快捷导航 =====
    _last_nav = st.session_state.get("last_nav", "")
    nav1, nav2, nav3 = st.columns(3)
    with nav1:
        st.button("📍 Top20", key="nav_top20", use_container_width=True,
                   type="primary" if _last_nav == "top20" else "secondary",
                   on_click=lambda: st.session_state.update({"scroll_target": "top20-section", "last_nav": "top20"}))
    with nav2:
        st.button("🔄 回调买点", key="nav_pullback", use_container_width=True,
                   type="primary" if _last_nav == "pullback" else "secondary",
                   on_click=lambda: st.session_state.update({"scroll_target": "pullback-section", "last_nav": "pullback"}))
    with nav3:
        st.button("🛡️ 卖出守卫", key="nav_sellguard", use_container_width=True,
                   type="primary" if _last_nav == "sellguard" else "secondary",
                   on_click=lambda: st.session_state.update({"scroll_target": "sellguard-section", "last_nav": "sellguard"}))

    sel_date = date.fromisoformat(st.session_state.selected_date)
    year, month = sel_date.year, sel_date.month

    # 数据源切换
    v21_dates_set = set(v21_dates)
    reversal_dates_set = set(reversal_dates)
    cross_mp_dates_set = set(cross_mp_dates)
    vtype_dates_set = set(vtype_dates)
    range_v11_dates_set = set(range_v11_dates)

    def _on_source_change():
        st.session_state.active_source = st.session_state.source_selector

    # 主页面 5 个物种: v21 / reversal / cross_mp / vtype / range_v11
    source_col1, source_col2, source_col3, source_col4, source_col5 = st.columns(5)
    with source_col1:
        st.button(
            "🧬 v2.1",
            key="btn_v21",
            type="primary" if st.session_state.active_source == "v21" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"active_source": "v21", "source_just_changed": True, "scroll_target": "top20-section", "last_nav": "top20"}),
            help="v2.1 统一物种 (合并 v2/v4/v8/vanguard/v21): acos21_mp MP多周期增强 + 第三轮IC优化 + 反向过滤事件",
        )
    with source_col2:
        st.button(
            "🛡️ 逆势",
            key="btn_reversal",
            type="primary" if st.session_state.active_source == "reversal" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"active_source": "reversal", "source_just_changed": True, "scroll_target": "top20-section", "last_nav": "top20"}),
            help="逆势物种 V6d (生产版本): V5g (V4-l+SMX生命线+大角度惩罚) + 33因子强共振OR硬过滤 (mdi_el/rsi1_eh/jzd_tdn) + 加权. 跨期 top20 +0.85%, big_dn 3.2%; 7月 +5.08%, big_dn 1.2%. V6e 分层选股已回退. 长期可用物种, 不限于7月",
        )
    with source_col3:
        st.button(
            "🔁 跨周期",
            key="btn_cross_mp",
            type="primary" if st.session_state.active_source == "cross_mp" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"active_source": "cross_mp", "source_just_changed": True, "scroll_target": "top20-section", "last_nav": "top20"}),
            help="跨周期物种 V2 (P9): 日线+60min EOD 6状态协同, 4动量/突破物种64combo, V2 多均线趋势检测 (2022-2026 replay)",
        )
    with source_col4:
        st.button(
            "📈 V型反转",
            key="btn_vtype",
            type="primary" if st.session_state.active_source == "vtype" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"active_source": "vtype", "source_just_changed": True, "scroll_target": "top20-section", "last_nav": "top20"}),
            help="V型反转物种 V3: V2基础过滤 + 回撤深度过滤(pre_ret_20d<=-10%) + 6个负信号减分(假反弹偏向状态), mean=4.37% vs V2 2.09% (2022-2026 replay, 49号验证)",
        )
    with source_col5:
        st.button(
            "📊 Range v1.1",
            key="btn_range_v11",
            type="primary" if st.session_state.active_source == "range_v11" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"active_source": "range_v11", "source_just_changed": True, "scroll_target": "top20-section", "last_nav": "top20"}),
            help="震荡物种 v1.1: 100技术事件+18结构事件, 全交易日replay, 负IC事件惩罚(类似vtype V3)",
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
                    # 日历绿色基于当前选中物种 (而非任一物种), 避免物种无数据时仍显示绿色
                    if active_source == "v21":
                        has_data = ds in v21_dates_set
                    elif active_source == "reversal":
                        has_data = ds in reversal_dates_set
                    elif active_source == "cross_mp":
                        has_data = ds in cross_mp_dates_set
                    elif active_source == "vtype":
                        has_data = ds in vtype_dates_set
                    elif active_source == "range_v11":
                        has_data = ds in range_v11_dates_set
                    else:
                        has_data = ds in v21_dates_set
                    is_selected = ds == st.session_state.selected_date

                    if is_selected:
                        st.button(str(day), key=f"cal_{ds}", type="primary", use_container_width=True)
                    elif has_data:
                        st.button(str(day), key=f"cal_{ds}", on_click=_select_cal_day, args=(ds,), use_container_width=True)
                    else:
                        cat, detail = _classify_date(ds, active_source)
                        if cat in ("can_predict", "need_update"):
                            # 可预测的日期 — 可点击（绿色），触发预测
                            st.button(str(day), key=f"cal_{ds}", on_click=_select_cal_day_predict, args=(ds,), use_container_width=True)
                        elif cat == "predicted_empty":
                            # 已预测但无符合条件选股 — 灰色禁用 + ⊙ 标记区分"未预测"
                            st.markdown(
                                f"<div style='text-align:center;color:#94a3b8;font-size:13px;"
                                f"padding:6px 0;border-radius:6px;' title='{detail}'>⊙{day}</div>",
                                unsafe_allow_html=True
                            )
                        else:
                            # 非交易日或未来日期 — 灰色禁用
                            st.button(str(day), key=f"cal_{ds}", disabled=True, use_container_width=True)

    # ===== 回到最新日期按钮 =====
    # 找到当前数据源的最新日期
    if active_source == "v21":
        source_dates = v21_dates
    elif active_source == "reversal":
        source_dates = reversal_dates
    elif active_source == "cross_mp":
        source_dates = cross_mp_dates
    elif active_source == "vtype":
        source_dates = vtype_dates
    elif active_source == "range_v11":
        source_dates = range_v11_dates
    else:
        # 兼容旧 session state (civilization/acos21/vanguard/v4/v8) → 回退到 v21
        st.session_state.active_source = "v21"
        source_dates = v21_dates
    latest_date = source_dates[0] if source_dates else dates[0] if dates else None

    if latest_date and st.session_state.selected_date != latest_date:
        if st.button("⏩ 回到最新日期", key="btn_latest_date", use_container_width=True, type="primary"):
            st.session_state.selected_date = latest_date
            st.session_state.scroll_target = _get_scroll_target_for_date_change()
            st.rerun()
    elif latest_date:
        st.markdown(f"""
        <div style='text-align:center;padding:8px;color:#64748b;font-size:12px;'>
            已是最新: {latest_date}
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    if st.button("🧪 实验页面", key="btn_experiment", use_container_width=True,
                 help="v2/v4/vanguard 历史物种 Top20 (已合并到 v2.1)"):
        st.switch_page("pages/experiment.py")

# ===== 主区域 =====
selected_date = st.session_state.selected_date
active_source = st.session_state.active_source

# source 切换后，如果 selected_date 在新 source 中无数据但可预测，自动触发 predict
if st.session_state.pop("source_just_changed", False):
    if not _has_top20_data(selected_date, active_source):
        cat, detail = _classify_date(selected_date, active_source)
        if cat in ("can_predict", "need_update"):
            st.session_state.trigger_predict = selected_date

# 处理导航滚动
scroll_target = st.session_state.pop("scroll_target", None)
if scroll_target:
    import streamlit.components.v1 as components
    components.html(f"""
    <script>
        function _scrollToTarget() {{
            var target = window.parent.document.getElementById('{scroll_target}');
            if (!target) {{
                var iframes = window.parent.document.querySelectorAll('iframe');
                for (var i = 0; i < iframes.length; i++) {{
                    try {{
                        target = iframes[i].contentDocument.getElementById('{scroll_target}');
                        if (target) {{ target.scrollIntoView({{behavior:'smooth', block:'start'}}); break; }}
                    }} catch(e) {{}}
                }}
            }} else {{
                target.scrollIntoView({{behavior:'smooth', block:'start'}});
            }}
        }}
        // 延迟执行以确保页面已渲染完成
        setTimeout(_scrollToTarget, 150);
    </script>
    """, height=0)

# 提前渲染 top20-section 锚点，确保从回调买点/卖出守卫切换数据源时能正确跳转
st.markdown('<div id="top20-section"></div>', unsafe_allow_html=True)

# 数据源标签
if active_source == "v21":
    source_label = "🧬 v2.1 统一物种"
elif active_source == "reversal":
    source_label = "🛡️ 逆势 V6d"
elif active_source == "cross_mp":
    source_label = "🔁 跨周期 P9"
elif active_source == "vtype":
    source_label = "📈 V型反转 V3"
elif active_source == "range_v11":
    source_label = "📊 Range v1.1 震荡"
else:
    source_label = "🧬 v2.1 统一物种"

# 处理触发预测
if st.session_state.get("trigger_predict"):
    predict_date = st.session_state.trigger_predict
    st.session_state.trigger_predict = None  # 清除触发标记

    cat, detail = _classify_date(predict_date, active_source)

    if cat == "non_trading":
        st.warning(f"**{predict_date}** {detail}，无法预测")
        st.stop()

    if cat == "future_non_trading":
        st.warning(f"**{predict_date}** {detail}")
        st.stop()

    if cat == "future_unavailable":
        st.warning(f"**{predict_date}** {detail}，请等待市场收盘后再操作")
        st.stop()

    # 检查是否已有数据（可能replay期间已生成）
    if cat == "has_data":
        st.session_state.selected_date = predict_date
        st.rerun()

    # 需要先更新数据的情况
    if cat in ("need_update", "future_no_data"):
        with st.spinner(f"正在更新数据（dh update all + update-index），请稍候..."):
            update_ok = _run_datahub_update()
        if not update_ok:
            st.stop()
        # 更新后重新加载交易日
        trading_days = load_trading_days_from_cs()
        # 重新分类
        cat, detail = _classify_date(predict_date, active_source)
        if cat in ("non_trading", "future_non_trading"):
            st.warning(f"**{predict_date}** 数据更新后仍无CS数据：{detail}")
            st.stop()
        if cat not in ("can_predict", "has_data"):
            st.warning(f"**{predict_date}** 数据更新后仍无法预测：{detail}")
            st.stop()

    # 执行预测（根据当前选中物种）
    with st.spinner(f"正在执行 **{predict_date}** 的预测（{source_label}），请稍候..."):
        success = _run_prediction(predict_date)

    if success:
        # 刷新当前选中物种的可用日期 + empty marker 缓存
        _refresh_source = active_source
        if _refresh_source == "v21":
            v21_dates = load_available_dates("v21")
            v21_dates_set = set(v21_dates)
            v21_empty_dates = load_empty_pick_dates("v21")
        elif _refresh_source == "reversal":
            reversal_dates = load_available_dates("reversal")
            reversal_dates_set = set(reversal_dates)
            reversal_empty_dates = load_empty_pick_dates("reversal")
        elif _refresh_source == "cross_mp":
            cross_mp_dates = load_available_dates("cross_mp")
            cross_mp_dates_set = set(cross_mp_dates)
            cross_mp_empty_dates = load_empty_pick_dates("cross_mp")
        elif _refresh_source == "vtype":
            vtype_dates = load_available_dates("vtype")
            vtype_dates_set = set(vtype_dates)
            vtype_empty_dates = load_empty_pick_dates("vtype")
        elif _refresh_source == "range_v11":
            range_v11_dates = load_available_dates("range_v11")
            range_v11_dates_set = set(range_v11_dates)
            range_v11_empty_dates = load_empty_pick_dates("range_v11")
        st.session_state.selected_date = predict_date
        # 检查是否有选股结果
        _check_df = load_top20(predict_date, source=active_source)
        if _check_df is None or _check_df.is_empty():
            st.info(f"**{predict_date}** 预测完成，但当日无符合条件的选股。{source_label}")
        else:
            st.success(f"**{predict_date}** 预测完成！{source_label}")
        st.rerun()
    else:
        st.stop()

if selected_date not in dates_set:
    # 无预测数据，判断原因
    cat, detail = _classify_date(selected_date, active_source)
    if cat in ("can_predict", "need_update", "future_no_data"):
        st.info(f"**{selected_date}** 暂无Top20数据。点击日历中该日期的按钮可自动触发预测。")
    elif cat == "future_unavailable":
        st.warning(f"**{selected_date}** {detail}，请等待市场收盘后再操作")
    elif cat == "predicted_empty":
        st.info(f"**{selected_date}** {detail}。日历中以 ⊙ 标识, 无需重复触发预测。")
    else:
        st.warning(f"**{selected_date}** 暂无Top20数据：{detail}")
    st.stop()

# 加载Top20数据（按当前source，不自动fallback）
df = load_top20(selected_date, source=active_source)
if df is None or df.is_empty():
    # 当前source无此日数据，明确提示
    st.warning(f"{source_label} 暂无 **{selected_date}** 的数据。请切换其他物种按钮查看，或检查 replay 覆盖范围。")
    st.stop()

# 跨类别共振 symbol 集合 — 同日期被不同类别文明也选中的股票 (用于整行高亮)
resonance_symbols = load_cross_category_resonance(selected_date, active_source)

# cross_mp alpha 共振 symbol 集合 — cross_mp 与 v2/v4/v8/vanguard 互选的股票 (金色高亮)
# 回测证明: 这类共振 T+5 收益 +2.6%~+4.6%, 是最强 alpha 组合核
cross_mp_alpha_symbols = load_cross_mp_alpha_resonance(selected_date, active_source)

# ===== 从daily_summary获取每日市场环境 (解耦: 不依赖系统代码) =====
regime = "unknown"
risk = "neutral"
strategy = "balanced"
niche_sig = ""
n_species = 0
species_weights = {}

# 单物种固定权重
if active_source == "v21":
    species_weights = {"SP_ACOS21_MP": 1.0}
    n_species = 1
elif active_source == "reversal":
    species_weights = {"SP_REVERSAL": 1.0}
    n_species = 1
elif active_source == "cross_mp":
    species_weights = {"CIV_CROSS_MP": 1.0}
    n_species = 1
elif active_source == "vtype":
    species_weights = {"SP_VTYPE_V3": 1.0}
    n_species = 1
elif active_source == "range_v11":
    species_weights = {"SP_RANGE_V11": 1.0}
    n_species = 1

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
# 优先使用已有的species_id/species_name（如acos21多物种数据）
# 仅当缺少这些字段时，才从contributing_species推断
# V4/V8 等实验数据有 species_id 但可能无 species_name，用 species_name_map 补全
if "species_id" in df.columns and "species_name" not in df.columns:
    sp_names = [species_name_map.get(sid, sid) for sid in df["species_id"].to_list()]
    df = df.with_columns(pl.Series("species_name", sp_names))

if "species_id" not in df.columns or "species_name" not in df.columns:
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
        cols_to_add = []
        if "species_name" not in df.columns:
            cols_to_add.append(pl.Series("species_name", sp_assignments))
        if "species_id" not in df.columns:
            cols_to_add.append(pl.Series("species_id", sp_id_assignments))
        if cols_to_add:
            df = df.with_columns(cols_to_add)
    else:
        cols_to_add = []
        if "species_name" not in df.columns:
            cols_to_add.append(pl.lit("-").alias("species_name"))
        if "species_id" not in df.columns:
            cols_to_add.append(pl.lit("").alias("species_id"))
        if cols_to_add:
            df = df.with_columns(cols_to_add)

# ===== 收盘价 =====
symbols = df["symbol"].to_list()

if "pick_close" not in df.columns:
    closes_on_date = _cached_closes_on_date(selected_date, tuple(symbols))
    if closes_on_date:
        df = df.with_columns(
            pl.col("symbol").map_elements(lambda s: closes_on_date.get(s), return_dtype=pl.Float64).alias("pick_close")
        )
    else:
        df = df.with_columns(pl.lit(None).cast(pl.Float64).alias("pick_close"))

latest_closes = _cached_latest_closes(tuple(symbols))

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

# ===== 搜索结果 =====
st.markdown('<div id="search-section"></div>', unsafe_allow_html=True)
search_kw = st.session_state.pop("search_query", None)
if search_kw:
    with st.spinner(f"正在搜索 '{search_kw}'..."):
        search_results = search_stock(search_kw)
    if search_results is not None and not (isinstance(search_results, pl.DataFrame) and search_results.is_empty()):
        n_v2 = len(search_results.filter(pl.col("source") == "V2"))
        n_21 = len(search_results.filter(pl.col("source") == "2.1"))
        n_vg = len(search_results.filter(pl.col("source") == "Vanguard"))
        n_v4 = len(search_results.filter(pl.col("source") == "V4"))
        n_v8 = len(search_results.filter(pl.col("source") == "V8"))
        n_p9 = len(search_results.filter(pl.col("source") == "P9"))
        n_rev = len(search_results.filter(pl.col("source") == "逆势"))
        n_unique = search_results["symbol"].n_unique()

        st.subheader(f"🔍 搜索结果: {search_kw}")
        stats_html = f'<span style="color:#94a3b8;font-size:14px;">共 <b style="color:#f1f5f9;">{len(search_results)}</b> 条记录，涉及 <b style="color:#f1f5f9;">{n_unique}</b> 只股票'
        if n_v2 > 0:
            stats_html += f' | V2 <b style="color:#10b981;">{n_v2}</b>'
        if n_21 > 0:
            stats_html += f' | 2.1 <b style="color:#60a5fa;">{n_21}</b>'
        if n_vg > 0:
            stats_html += f' | Vanguard <b style="color:#a78bfa;">{n_vg}</b>'
        if n_v4 > 0:
            stats_html += f' | V4 <b style="color:#ef4444;">{n_v4}</b>'
        if n_v8 > 0:
            stats_html += f' | V8 <b style="color:#f59e0b;">{n_v8}</b>'
        if n_p9 > 0:
            stats_html += f' | P9 <b style="color:#06b6d4;">{n_p9}</b>'
        if n_rev > 0:
            stats_html += f' | 逆势 <b style="color:#10b981;">{n_rev}</b>'
        stats_html += '</span>'
        st.markdown(stats_html, unsafe_allow_html=True)

        # 搜索结果表格
        search_table_html = """<div class="stock-card">
<table class="stock-table">
<thead><tr>
    <th style="width:10%;">代码</th>
    <th style="width:14%;">名称</th>
    <th style="width:12%;">日期</th>
    <th style="width:10%;">来源</th>
    <th style="width:14%;">详情</th>
    <th style="width:10%;">收盘价</th>
</tr></thead><tbody>
"""
        for row in search_results.iter_rows(named=True):
            symbol = row.get("symbol", "")
            name = row.get("name", "")
            rdate = row.get("date", "")
            source = row.get("source", "")
            detail = row.get("detail", "")
            close = row.get("close")

            # 来源颜色
            if source == "V2":
                src_cls = "color:#10b981;font-weight:600;"
            elif source == "2.1":
                src_cls = "color:#60a5fa;font-weight:600;"
            elif source == "Vanguard":
                src_cls = "color:#a78bfa;font-weight:600;"
            elif source == "V4":
                src_cls = "color:#ef4444;font-weight:600;"
            elif source == "V8":
                src_cls = "color:#f59e0b;font-weight:600;"
            elif source == "P9":
                src_cls = "color:#06b6d4;font-weight:600;"
            elif source == "逆势":
                src_cls = "color:#10b981;font-weight:600;"
            else:
                src_cls = "color:#fbbf24;font-weight:600;"

            close_str = f"{close:.2f}" if close is not None else "-"
            detail_str = str(detail)[:30] if detail else "-"

            search_table_html += f"""
<tr>
    <td class="code-cell">{symbol}</td>
    <td class="name-cell">{name}</td>
    <td>{rdate}</td>
    <td style="{src_cls}">{source}</td>
    <td style="font-size:13px;color:#94a3b8;">{detail_str}</td>
    <td class="close-cell">{close_str}</td>
</tr>"""

        search_table_html += "</tbody></table></div>"
        st.markdown(search_table_html, unsafe_allow_html=True)
    elif search_results is not None and isinstance(search_results, pl.DataFrame) and search_results.is_empty():
        st.warning(f"未找到与 '{search_kw}' 相关的股票")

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

df = df.sort("rank") if "rank" in df.columns else df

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

    # 跨类别共振整行高亮 (紫色) + cross_mp alpha 共振高亮 (金色, 优先级最高)
    is_resonance = symbol in resonance_symbols
    is_cross_mp_alpha = symbol in cross_mp_alpha_symbols
    if is_cross_mp_alpha:
        # 金色: cross_mp 与 v2/v4/v8/vanguard 互选的 alpha 共振 (T+5 +2.6%~+4.6%)
        row_bg = ' style="background:rgba(245,158,11,0.25); box-shadow: inset 3px 0 0 #f59e0b;"'
    elif is_resonance:
        row_bg = ' style="background:rgba(168,85,247,0.22); box-shadow: inset 3px 0 0 #a855f7;"'
    elif is_new:
        row_bg = ' style="background:rgba(16,185,129,0.08);"'
    else:
        row_bg = ''

    # 共振行代码前缀标记: ⚡ cross_mp alpha (金色), 🔀 跨类别共振 (紫色), 可叠加
    prefix_parts = []
    if is_cross_mp_alpha:
        prefix_parts.append("⚡")
    if is_resonance:
        prefix_parts.append("🔀")
    symbol_display = f"{' '.join(prefix_parts)} {symbol}" if prefix_parts else symbol

    table_html += f"""
<tr{row_bg}>
    <td class="rank-cell {rank_cls}">{rank}</td>
    <td class="code-cell">{symbol_display}</td>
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
<br>日历说明：<span style="color:#10b981;">●</span> 绿色=ACOS v2数据 <span style="color:#60a5fa;">●</span> 蓝色=ACOS 2.1数据 灰色=无数据
<br>🔀 <span style="color:#a855f7;">紫色高亮</span> = 跨类别共振股 (同日被不同类别文明也选中: trend/reversal 互跨)
<br>⚡ <span style="color:#f59e0b;">金色高亮</span> = 跨周期 alpha 共振 (cross_mp 与 v2/v4/v8/vanguard 同日同时选中, 回测 T+5 +2.6%~+4.6%)
</div>"""
st.markdown(table_html, unsafe_allow_html=True)

# ===== 回调买点监控 =====
st.markdown('<div id="pullback-section"></div>', unsafe_allow_html=True)
st.divider()
st.subheader("回调买点监控")

pullback_df = load_pullback_signals(selected_date)
if isinstance(pullback_df, str) and pullback_df == "NO_TOP20_DATA":
    st.warning(f"⏳ {selected_date} 的 ACOS Top20 数据尚未生成，请等待数据更新后刷新页面")
elif pullback_df is not None and not pullback_df.is_empty():
    # 强制去重：确保每只股票只出现一次
    pullback_df = pullback_df.unique(subset=["symbol"])

    # 信号类型筛选
    if "signal_name" in pullback_df.columns:
        signal_types = pullback_df["signal_name"].unique().to_list()
        signal_labels = ["全部"] + signal_types
        selected_signal = st.selectbox("信号类型", signal_labels, index=0, key="pb_signal_filter")
        if selected_signal != "全部":
            pullback_df = pullback_df.filter(pl.col("signal_name") == selected_signal)

    # 信号数量统计
    n_total = len(pullback_df)
    n_traj = len(pullback_df.filter(pl.col("signal_name") == "轨迹事件评分")) if "signal_name" in pullback_df.columns else 0
    n_qd30 = len(pullback_df.filter(pl.col("signal_name") == "QD<30回调")) if "signal_name" in pullback_df.columns else 0

    stats_html = f'<span style="color:#94a3b8;font-size:13px;">共 <b style="color:#f1f5f9;">{n_total}</b> 只'
    if n_traj > 0:
        stats_html += f' | 轨迹事件评分 <b style="color:#93c5fd;">{n_traj}</b>'
    if n_qd30 > 0:
        stats_html += f' | QD&lt;30回调 <b style="color:#fbbf24;">{n_qd30}</b>'
    stats_html += '</span>'
    st.markdown(stats_html, unsafe_allow_html=True)

    pb_table_html = """<div class="stock-card">
<table class="stock-table">
<thead><tr>
    <th style="width:4%;">#</th>
    <th style="width:9%;">代码</th>
    <th style="width:10%;">名称</th>
    <th style="width:9%;">上榜日期</th>
    <th style="width:8%;">买点收盘</th>
    <th style="width:8%;">回调幅度</th>
    <th style="width:7%;">上榜后天数</th>
    <th style="width:8%;">来源</th>
    <th style="width:8%;">最新收盘</th>
    <th style="width:7%;">涨跌</th>
    <th style="width:12%;">信号</th>
</tr></thead><tbody>
"""
    for idx, row in enumerate(pullback_df.iter_rows(named=True), start=1):
        symbol = row.get("symbol", "")
        name = row.get("name", "")
        list_date = row.get("list_date", "")
        list_close = row.get("list_close")
        buy_close = row.get("buy_close")
        pullback_pct = row.get("pullback_pct")
        days_after = row.get("days_after_list")
        source = row.get("source", "")
        signal_name = row.get("signal_name", "")
        signal_wr = row.get("signal_wr")
        score = row.get("score")
        latest_close = row.get("latest_close")
        change_pct = row.get("change_pct")

        # 格式化日期
        list_date_str = str(list_date)[:10] if list_date else "-"

        buy_str = f"{buy_close:.2f}" if buy_close is not None else "-"
        pb_str = f"{pullback_pct:.1f}%" if pullback_pct is not None else "-"
        days_str = f"{days_after}天" if days_after is not None else "-"
        latest_str = f"{latest_close:.2f}" if latest_close is not None else "-"

        # 来源物种显示（v2→V2, v21→2.1, v4→V4, v8→V8, vanguard→VG, cross_mp→P9, reversal→逆势）
        _src_map = {"v2": "V2", "v21": "2.1", "v4": "V4", "v8": "V8", "vanguard": "VG", "cross_mp": "P9", "reversal": "逆势"}
        parts = source.split("+")
        source_str = "+".join(_src_map.get(p, p) for p in parts)

        if change_pct is not None:
            if change_pct > 0:
                change_cls, change_str = "change-up", f"+{change_pct:.2f}%"
            elif change_pct < 0:
                change_cls, change_str = "change-down", f"{change_pct:.2f}%"
            else:
                change_cls, change_str = "change-flat", "0.00%"
        else:
            change_cls, change_str = "change-flat", "-"

        # 回调幅度颜色
        if pullback_pct is not None:
            if pullback_pct > 0:
                pb_cls = "change-down"
            else:
                pb_cls = "change-up"
        else:
            pb_cls = ""

        # 信号名称颜色
        if signal_name == "QD<30回调":
            sig_cls = "color:#fbbf24;font-weight:600;"
        else:
            sig_cls = "color:#93c5fd;"

        pb_table_html += f"""
<tr>
    <td style="color:#64748b;">{idx}</td>
    <td class="code-cell">{symbol}</td>
    <td class="name-cell">{name}</td>
    <td>{list_date_str}</td>
    <td class="close-cell">{buy_str}</td>
    <td class="{pb_cls}">{pb_str}</td>
    <td>{days_str}</td>
    <td style="font-size:12px;color:#93c5fd;">{source_str}</td>
    <td class="close-cell">{latest_str}</td>
    <td class="{change_cls}">{change_str}</td>
    <td style="font-size:12px;{sig_cls}">{signal_name}</td>
</tr>"""

    pb_table_html += "</tbody></table></div>"
    pb_table_html += f"""<div style="color:#64748b; font-size:13px; margin-top:8px; padding:0 4px;">
{selected_date} 回调买点信号：历史上榜股票（V2 / 2.1 / V4 / V8 / Vanguard / P9 / 逆势）在当日出现回调买点。
<br>选股窗口：过去 45 个交易日内曾在上述 7 个物种 top20 上榜的股票。
<br><b>轨迹事件评分</b>：JQD零轴穿越/QD底背离/价格底背离等事件打分，score>=5 触发（上榜后>=7 天）。
<br><b>QD&lt;30回调</b>：QD下降到30以下 + 当日下跌 + 上榜后>=5 天。
<br><b>回调幅度</b> = (上榜收盘 - 买点收盘) / 上榜收盘 × 100%，正值 = 从上榜日回调了该幅度。<b>胜率</b> = 该信号类型在回测中的 T+5 胜率。
</div>"""
    st.markdown(pb_table_html, unsafe_allow_html=True)
else:
    st.info(f"{selected_date} 暂无回调买点信号（当日无信号触发，或买点数据尚未生成）")
# ===== 卖出守卫监控 =====
st.markdown('<div id="sellguard-section"></div>', unsafe_allow_html=True)
st.divider()
st.subheader("卖出守卫监控")

sell_df = load_sell_signals(selected_date)
if sell_df is not None and not sell_df.is_empty():
    # 强制去重
    sell_df = sell_df.unique(subset=["symbol"])

    # 物种筛选
    if "species_name" in sell_df.columns:
        species_types = sell_df["species_name"].unique().to_list()
        species_labels = ["全部"] + sorted(species_types)
        selected_species = st.selectbox("卖出物种", species_labels, index=0, key="sell_species_filter")
        if selected_species != "全部":
            sell_df = sell_df.filter(pl.col("species_name") == selected_species)

    # 物种数量统计
    n_sell = len(sell_df)
    n_accel = len(sell_df.filter(pl.col("species_id") == "SP_SELL_ACCEL")) if "species_id" in sell_df.columns else 0
    n_volume = len(sell_df.filter(pl.col("species_id") == "SP_SELL_VOLUME")) if "species_id" in sell_df.columns else 0
    n_diverge = len(sell_df.filter(pl.col("species_id") == "SP_SELL_DIVERGE")) if "species_id" in sell_df.columns else 0

    stats_html = f'<span style="color:#94a3b8;font-size:13px;">共 <b style="color:#f1f5f9;">{n_sell}</b> 只'
    if n_accel > 0:
        stats_html += f' | 加速度衰减 <b style="color:#a78bfa;">{n_accel}</b>'
    if n_volume > 0:
        stats_html += f' | 量价背离 <b style="color:#60a5fa;">{n_volume}</b>'
    if n_diverge > 0:
        stats_html += f' | 多因子共振 <b style="color:#f97316;">{n_diverge}</b>'
    stats_html += '</span>'
    st.markdown(stats_html, unsafe_allow_html=True)

    sell_table_html = """<div class="stock-card">
<table class="stock-table">
<thead><tr>
    <th style="width:4%;">#</th>
    <th style="width:9%;">代码</th>
    <th style="width:10%;">名称</th>
    <th style="width:9%;">上榜日期</th>
    <th style="width:8%;">卖出收盘</th>
    <th style="width:8%;">涨幅</th>
    <th style="width:7%;">上榜后天数</th>
    <th style="width:6%;">ACOS</th>
    <th style="width:8%;">最新收盘</th>
    <th style="width:7%;">涨跌</th>
    <th style="width:14%;">信号</th>
</tr></thead><tbody>
"""
    for idx, row in enumerate(sell_df.iter_rows(named=True), start=1):
        symbol = row.get("symbol", "")
        name = row.get("name", "")
        list_date = row.get("list_date", "")
        sell_close = row.get("sell_close")
        gain_pct = row.get("gain_pct")
        days_after = row.get("days_after_list")
        source = row.get("source", "")
        species_id = row.get("species_id", "")
        species_name = row.get("species_name", "")
        signal_detail = row.get("signal_detail", "")
        latest_close = row.get("latest_close")
        change_pct = row.get("change_pct")

        list_date_str = str(list_date)[:10] if list_date else "-"
        sell_str = f"{sell_close:.2f}" if sell_close is not None else "-"
        gain_str = f"{gain_pct:+.1f}%" if gain_pct is not None else "-"
        days_str = f"{days_after}天" if days_after is not None else "-"
        latest_str = f"{latest_close:.2f}" if latest_close is not None else "-"

        # 涨幅颜色
        if gain_pct is not None:
            if gain_pct > 0:
                gain_cls = "change-up"
            else:
                gain_cls = "change-down"
        else:
            gain_cls = ""

        # 涨跌颜色
        if change_pct is not None:
            if change_pct > 0:
                change_cls, change_str = "change-up", f"+{change_pct:.2f}%"
            elif change_pct < 0:
                change_cls, change_str = "change-down", f"{change_pct:.2f}%"
            else:
                change_cls, change_str = "change-flat", "0.00%"
        else:
            change_cls, change_str = "change-flat", "-"

        # ACOS版本显示
        _src_map = {"v2": "V2", "v21": "2.1", "v4": "V4", "v8": "V8"}
        parts = source.split("+")
        source_str = "+".join(_src_map.get(p, p) for p in parts)

        # 物种颜色
        if species_id == "SP_SELL_ACCEL":
            sig_cls = "color:#a78bfa;font-weight:600;"
        elif species_id == "SP_SELL_VOLUME":
            sig_cls = "color:#60a5fa;font-weight:600;"
        elif species_id == "SP_SELL_DIVERGE":
            sig_cls = "color:#f97316;font-weight:600;"
        else:
            sig_cls = "color:#94a3b8;"

        # 信号显示：物种名+详情
        sig_display = f"{species_name}｜{signal_detail}" if signal_detail else species_name

        sell_table_html += f"""
<tr>
    <td style="color:#64748b;">{idx}</td>
    <td class="code-cell">{symbol}</td>
    <td class="name-cell">{name}</td>
    <td>{list_date_str}</td>
    <td class="close-cell">{sell_str}</td>
    <td class="{gain_cls}">{gain_str}</td>
    <td>{days_str}</td>
    <td>{source_str}</td>
    <td class="close-cell">{latest_str}</td>
    <td class="{change_cls}">{change_str}</td>
    <td style="font-size:11px;{sig_cls}">{sig_display}</td>
</tr>"""

    sell_table_html += "</tbody></table></div>"
    sell_table_html += f"""<div style="color:#64748b; font-size:13px; margin-top:8px; padding:0 4px;">
{selected_date} 卖出守卫信号：历史上榜股票在当日出现因子-价格背离卖出信号。
<br><b style="color:#a78bfa;">加速度衰减</b>：QD还在升但JQD/SD/JSD已降，趋势减速前兆（T+5准确率65%）。
<br><b style="color:#60a5fa;">量价背离</b>：价格涨但量缩+趋势结构弱，上涨不可持续（T+5准确率63%）。
<br><b style="color:#f97316;">多因子共振</b>：3+因子同时与价格背离，市场共识转弱（T+5准确率64%）。
<br>涨幅=(卖出收盘-上榜收盘)/上榜收盘×100%。涨跌=(最新收盘-卖出收盘)/卖出收盘×100%。
</div>"""
    st.markdown(sell_table_html, unsafe_allow_html=True)
else:
    st.info(f"{selected_date} 暂无卖出守卫信号")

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
    # ACOS 2.1 物种
    "SP_HUNTER": ["BOLL", "MACD", "RSI", "KDJ", "CCI", "DMI"],
    "SP_BREAKOUT": ["BOLL", "MACD", "RSI", "KDJ", "CCI", "VOL"],
    "SP_REVERSAL": ["BOLL", "MACD", "RSI", "KDJ", "CCI", "VOL"],
    "SP_CITIZEN": ["VOL", "MACD", "RSI", "KDJ", "CCI", "DXQR"],
    # Vanguard 物种（提前预测物种）
    "SP_VANGUARD": ["BOLL", "MACD", "RSI", "KDJ", "CCI", "ADTM"],
}

# Regime亲和性映射
REGIME_AFFINITY = {
    "Guardian": {"regimes": ["risk_off", "neutral", "crisis", "bear", "range", "panic"], "label": "风险规避/中性/危机", "desc": "在市场下跌和震荡中表现稳健，偏好低波动防御性股票"},
    "Hunter": {"regimes": ["risk_on", "volatile", "bull", "euphoria"], "label": "风险偏好/高波动", "desc": "在市场上涨中捕捉超额收益，偏好高弹性突破性股票"},
    "Citizen": {"regimes": ["risk_on", "risk_off", "neutral", "bull", "bear", "range"], "label": "全市场状态", "desc": "根据市场状态灵活调整，综合多因子信号选股"},
    "Explorer": {"regimes": ["neutral", "volatile", "range", "euphoria"], "label": "震荡/高波动", "desc": "尝试新因子组合和事件驱动策略"},
    # ACOS 2.1 物种
    "SP_HUNTER": {"regimes": ["risk_on", "volatile", "bull", "euphoria"], "label": "强势市场主力", "desc": "因子加权排名，偏好强势突破，在上涨市场中捕捉超额收益"},
    "SP_BREAKOUT": {"regimes": ["risk_on", "volatile", "bull"], "label": "突破启动", "desc": "事件驱动，偏好突破启动信号，在强势市场中增强选股"},
    "SP_REVERSAL": {"regimes": ["risk_off", "crisis", "bear", "panic"], "label": "弱市反弹", "desc": "事件驱动，偏好超卖反弹信号，在弱市中寻找反转机会"},
    "SP_CITIZEN": {"regimes": ["risk_on", "risk_off", "neutral"], "label": "量价共振", "desc": "量价因子混合，综合多维度信号，始终参与选股"},
    # Vanguard 物种
    "SP_VANGUARD": {"regimes": ["risk_on", "neutral", "volatile", "bull"], "label": "提前预测", "desc": "因子广度+预测排名+领先事件，提前1-3天捕获v2/v2.1将选中的股票"},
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
        # 兼容旧策略类型名 + ACOS 2.1物种 + Vanguard
        type_colors = {"Guardian": "#10b981", "Hunter": "#ef4444", "Citizen": "#60a5fa", "Explorer": "#f59e0b",
                       "SP_HUNTER": "#ef4444", "SP_BREAKOUT": "#f59e0b", "SP_REVERSAL": "#10b981", "SP_CITIZEN": "#60a5fa",
                       "SP_VANGUARD": "#a78bfa"}
        type_bg = {"Guardian": "rgba(16,185,129,0.15)", "Hunter": "rgba(239,68,68,0.15)", "Citizen": "rgba(96,165,250,0.15)", "Explorer": "rgba(245,158,11,0.15)",
                   "SP_HUNTER": "rgba(239,68,68,0.15)", "SP_BREAKOUT": "rgba(245,158,11,0.15)", "SP_REVERSAL": "rgba(16,185,129,0.15)", "SP_CITIZEN": "rgba(96,165,250,0.15)",
                   "SP_VANGUARD": "rgba(167,139,250,0.15)"}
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
