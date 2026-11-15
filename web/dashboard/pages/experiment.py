"""实验页面 — V4/V8猎手因子Top20

独立页面，不影响ACOS V2/2.1主页面。
从sandbox/experiments/读取V4和V8的top20 parquet文件。
"""
import sys
import os
import calendar
from datetime import date, datetime, timedelta
from pathlib import Path

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
_dashboard_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if _dashboard_dir not in sys.path:
    sys.path.insert(0, _dashboard_dir)

import streamlit as st
import polars as pl

from components.theme import apply_dark_theme
from components.data_loader import load_trading_days_from_cs, load_empty_pick_dates, load_cross_category_resonance, load_cross_mp_alpha_resonance

st.set_page_config(page_title="🧪 实验页面", page_icon="🧪", layout="wide")
apply_dark_theme()

# 注入与主页面一致的CSS（日历+表格）
st.markdown("""
<style>
/* 侧边栏日历按钮 — 有数据(green) / 不可点击(gray) / 选中(blue) */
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
</style>
""", unsafe_allow_html=True)

EXPERIMENT_DIR = Path("/home/falltree/zt-lab/sandbox/experiments")


def load_experiment_top20(version: str) -> pl.DataFrame:
    """加载实验版本top20"""
    if version == "v2":
        # v2 = 原始Hunter因子加权排名物种 (含 DXQR/ZLCC 信号优化)
        path = EXPERIMENT_DIR / "v2_top20.parquet"
    elif version == "vanguard":
        path = EXPERIMENT_DIR / "vanguard_top20.parquet"
    elif version == "smart_gated":
        path = EXPERIMENT_DIR / "smart_gated_top20.parquet"
    else:
        path = EXPERIMENT_DIR / f"hunter_{version}_top20.parquet"
    if not path.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(path))
    if df['date'].dtype == pl.String:
        df = df.with_columns(pl.col('date').str.strptime(pl.Date, '%Y-%m-%d').alias('date'))
    return df


def load_latest_closes(symbols: list) -> dict:
    """从通达信日线加载最新收盘价"""
    from components.data_loader import load_latest_closes
    return load_latest_closes(symbols)


def load_closes_on_date(target_date: str, symbols: list) -> dict:
    """加载指定日期收盘价"""
    from components.data_loader import load_closes_on_date as _load
    return _load(target_date, symbols)

@st.cache_data(ttl=60, show_spinner=False)
def _cached_closes_on_date(target_date: str, symbols_tuple: tuple) -> dict:
    from components.data_loader import load_closes_on_date as _load
    return _load(target_date, list(symbols_tuple))

@st.cache_data(ttl=60, show_spinner=False)
def _cached_latest_closes(symbols_tuple: tuple) -> dict:
    from components.data_loader import load_latest_closes
    return load_latest_closes(list(symbols_tuple))


# 加载数据 — 实验页面保留: V2 / V4 / V8 / Vanguard / Smart-Gated
# (range_v11 / cross_mp / vtype / reversal 已迁移至主页面)
v2_df = load_experiment_top20("v2")
v4_df = load_experiment_top20("v4")
v8_df = load_experiment_top20("v8")
vanguard_df = load_experiment_top20("vanguard")
smart_gated_df = load_experiment_top20("smart_gated")

v2_dates = sorted(v2_df['date'].unique().to_list()) if len(v2_df) > 0 else []
v4_dates = sorted(v4_df['date'].unique().to_list()) if len(v4_df) > 0 else []
v8_dates = sorted(v8_df['date'].unique().to_list()) if len(v8_df) > 0 else []
vanguard_dates = sorted(vanguard_df['date'].unique().to_list()) if len(vanguard_df) > 0 else []
smart_gated_dates = sorted(smart_gated_df['date'].unique().to_list()) if len(smart_gated_df) > 0 else []
all_exp_dates = sorted(set(v2_dates + v4_dates + v8_dates + vanguard_dates + smart_gated_dates))
trading_days = load_trading_days_from_cs()
# 加载各 source 的"已预测但无符合条件选股"标记日期
v2_empty_dates = load_empty_pick_dates("v2")
v4_empty_dates = load_empty_pick_dates("v4")
v8_empty_dates = load_empty_pick_dates("v8")
vanguard_empty_dates = load_empty_pick_dates("vanguard")
smart_gated_empty_dates = load_empty_pick_dates("smart_gated")

# 实验物种 → trainhub predict 命令映射
_EXP_PREDICT_CMD = {
    "v2":         "v2-predict",
    "v4":         "v4-predict",
    "v8":         "v8-predict",
    "vanguard":   "vanguard-predict",
    "smart_gated": "smart-gated-predict",
}

def _exp_classify_date(ds: str, version: str) -> tuple[str, str]:
    """分类日期（实验页面专用，按当前选中物种检查）"""
    _ver_dates_map = {
        "v2": set(d.isoformat() for d in v2_dates),
        "v4": set(d.isoformat() for d in v4_dates),
        "v8": set(d.isoformat() for d in v8_dates),
        "vanguard": set(d.isoformat() for d in vanguard_dates),
        "smart_gated": set(d.isoformat() for d in smart_gated_dates),
    }
    _ver_empty_map = {
        "v2": v2_empty_dates,
        "v4": v4_empty_dates,
        "v8": v8_empty_dates,
        "vanguard": vanguard_empty_dates,
        "smart_gated": smart_gated_empty_dates,
    }
    ver_dates = _ver_dates_map.get(version, set())
    ver_empty = _ver_empty_map.get(version, set())
    today = date.today()
    target = date.fromisoformat(ds)
    is_future = target > today or (target == today and datetime.now().hour < 19)
    is_weekend = target.weekday() >= 5

    if is_future:
        if is_weekend:
            return "future_non_trading", "未来非交易日（周末），无法预测"
        return "future_unavailable", "未来日期，市场尚未交易"

    if ds in ver_dates:
        return "has_data", "已有预测数据"

    # 已预测但无符合条件选股 (marker 已写) → 不可重复触发预测
    if ds in ver_empty:
        return "predicted_empty", "当日已预测，无符合条件选股"

    # 历史日期无top20数据:
    # - 如果是今天 → can_predict (橙色可点击, 可触发predict)
    # - 如果是历史日期 (< 今天) → replay已覆盖但无候选, 灰色不可点击
    if ds in trading_days:
        if target == today:
            return "can_predict", "今日交易日，CS数据已就绪，可预测"
        else:
            return "non_trading", "当日无符合条件选股（replay无候选）"

    if is_weekend:
        return "non_trading", "周末，非交易日"

    # 检查是否为节假日
    for offset in range(1, 5):
        for d in [target - timedelta(days=offset), target + timedelta(days=offset)]:
            if d.isoformat() in trading_days:
                return "non_trading", "节假日，非交易日"

    return "need_update", "交易日但数据未更新，需先执行 dh update"

def _exp_run_prediction(ds: str, version: str) -> bool:
    """执行实验物种的预测"""
    import subprocess
    cmd_name = _EXP_PREDICT_CMD.get(version, "v4-predict")
    try:
        cmd = [sys.executable, "trainhub.py", "civilization", cmd_name, "--date", ds]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd="/home/falltree/zt-lab", timeout=300)
        if result.returncode != 0:
            st.error(f"{cmd_name} 预测失败: {result.stderr[-500:] if result.stderr else '未知错误'}")
            return False
        return True
    except subprocess.TimeoutExpired:
        st.error(f"{cmd_name} 预测超时（5分钟）")
        return False
    except Exception as e:
        st.error(f"{cmd_name} 预测异常: {e}")
        return False

def _exp_run_datahub_update() -> bool:
    """执行 datahub update all + update-index"""
    import subprocess
    try:
        result = subprocess.run([sys.executable, "datahub.py", "update", "all"],
                                capture_output=True, text=True, cwd="/home/falltree/zt-lab", timeout=600)
        if result.returncode != 0:
            st.error(f"datahub update 失败: {result.stderr[-500:] if result.stderr else '未知错误'}")
            return False
        subprocess.run([sys.executable, "datahub.py", "update-index"],
                       capture_output=True, text=True, cwd="/home/falltree/zt-lab", timeout=300)
        return True
    except subprocess.TimeoutExpired:
        st.error("datahub update 超时（10分钟），请手动执行")
        return False
    except Exception as e:
        st.error(f"datahub update 执行异常: {e}")
        return False

# 初始化session state
if "exp_selected_date" not in st.session_state:
    st.session_state.exp_selected_date = all_exp_dates[-1].isoformat()
if "exp_active_version" not in st.session_state or st.session_state.exp_active_version in ("range_v11", "cross_mp", "vtype", "reversal"):
    # range_v11/cross_mp/vtype/reversal 已迁移至主页面, 回退到 V4
    st.session_state.exp_active_version = "v4"

# ===== 侧边栏 =====
with st.sidebar:
    st.markdown("### 🧪 实验页面")
    st.markdown("V2/V4/V8/Vanguard 猎手因子 + Smart-Gated 元物种 Top20 (2022-2026)  ·  range_v11/cross_mp/vtype/reversal 已迁移至主页面 🚀")
    st.divider()

    # 版本切换 (5 列): V2 / V4 / V8 / Vanguard / Smart-Gated
    v1_col, v2_col, v3_col, v4_col, v5_col = st.columns(5)
    with v1_col:
        st.button(
            "V2",
            key="exp_btn_v2",
            type="primary" if st.session_state.exp_active_version == "v2" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"exp_active_version": "v2"}),
            help="V2 = 原始Hunter因子加权排名物种 (强势突破选股, 含 DXQR/ZLCC 信号优化)",
        )
    with v2_col:
        st.button(
            "V4",
            key="exp_btn_v4",
            type="primary" if st.session_state.exp_active_version == "v4" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"exp_active_version": "v4"}),
            help="V4 事件硬过滤+Hunter排名",
        )
    with v3_col:
        st.button(
            "V8",
            key="exp_btn_v8",
            type="primary" if st.session_state.exp_active_version == "v8" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"exp_active_version": "v8"}),
            help="V8 突破前夜特征",
        )
    with v4_col:
        st.button(
            "Vanguard",
            key="exp_btn_vanguard",
            type="primary" if st.session_state.exp_active_version == "vanguard" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"exp_active_version": "vanguard"}),
            help="Vanguard 突破先锋物种 (已合并到主页面 v2.1, 此处保留供对比)",
        )
    with v5_col:
        st.button(
            "智能门控",
            key="exp_btn_smart_gated",
            type="primary" if st.session_state.exp_active_version == "smart_gated" else "secondary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"exp_active_version": "smart_gated"}),
            help="Smart-Gated 物种 V6 (Meta-Species, Regime-Gated 物种融合): 根据当日 market regime (bull/sideways/bear/panic) 切换不同物种组合. bull/sideways: cross_mp+vtype/v2/reversal; bear: 严格只用 reversal (0 picks > 劣质 picks); panic: reversal+vtype/cross_mp. 永久禁用 v8/v4/vanguard. 整体+0.98%, bear+0.45% (vs V1 -0.26%), 2026-07 -0.80% (vs V1 -1.69%). source 列显示实际子物种.",
        )

    # 日历 — 按当前版本过滤日期
    _active_ver = st.session_state.exp_active_version
    if _active_ver == "v2":
        _version_dates = v2_dates
    elif _active_ver == "v8":
        _version_dates = v8_dates
    elif _active_ver == "vanguard":
        _version_dates = vanguard_dates
    elif _active_ver == "smart_gated":
        _version_dates = smart_gated_dates
    else:
        _version_dates = v4_dates

    # 如果当前选中日期不在该版本的日期中, 优先切换到同年同月最近的有效日期
    # (避免切换月份时1号非交易日导致跳回最新日期)
    if _version_dates and st.session_state.exp_selected_date not in {d.isoformat() for d in _version_dates}:
        sel_iso = st.session_state.exp_selected_date
        sel_y, sel_m = int(sel_iso[:4]), int(sel_iso[5:7])
        same_month = [d for d in _version_dates if d.year == sel_y and d.month == sel_m]
        if same_month:
            st.session_state.exp_selected_date = same_month[0].isoformat()
        else:
            st.session_state.exp_selected_date = _version_dates[-1].isoformat()

    sel_date = date.fromisoformat(st.session_state.exp_selected_date)
    year, month = sel_date.year, sel_date.month

    # 同步 selectbox 状态 (exp_sel_year/exp_sel_month) 与 exp_selected_date
    # 必须在 selectbox 渲染前更新, 否则 widget 会使用旧的 session_state 值
    # 当用户通过 selectbox 本身改变时, on_change 回调会先更新 exp_selected_date,
    # 此时二者已一致, 不会触发覆盖
    st.session_state.exp_sel_year = year
    st.session_state.exp_sel_month = month - 1  # 0-indexed

    exp_dates_set = set(d.isoformat() for d in _version_dates)

    def _on_year_change():
        st.session_state.exp_selected_date = date(
            st.session_state.exp_sel_year, st.session_state.exp_sel_month + 1, 1
        ).isoformat()

    def _on_month_change():
        st.session_state.exp_selected_date = date(
            st.session_state.exp_sel_year, st.session_state.exp_sel_month + 1, 1
        ).isoformat()

    all_years = list(range(2022, 2027))
    all_months = list(range(1, 13))
    year_idx = all_years.index(year) if year in all_years else 0

    nav1, nav2, nav3, nav4 = st.columns([1, 4, 3, 1])
    with nav1:
        if st.button("◀", key="exp_prev_month"):
            if month == 1:
                year, month = year - 1, 12
            else:
                month = month - 1
            st.session_state.exp_selected_date = date(year, month, 1).isoformat()
    with nav2:
        st.selectbox("年", all_years, index=year_idx, format_func=lambda y: f"{y}",
                     key="exp_sel_year", on_change=_on_year_change, label_visibility="collapsed")
    with nav3:
        month_labels = [f"{m:02d}" for m in all_months]
        st.selectbox("月", range(len(all_months)), index=month - 1,
                     format_func=lambda i: month_labels[i],
                     key="exp_sel_month", on_change=_on_month_change, label_visibility="collapsed")
    with nav4:
        if st.button("▶", key="exp_next_month"):
            if month == 12:
                year, month = year + 1, 1
            else:
                month = month + 1
            st.session_state.exp_selected_date = date(year, month, 1).isoformat()

    # 日历网格
    hdr = st.columns(7)
    for i, name in enumerate(["日", "一", "二", "三", "四", "五", "六"]):
        with hdr[i]:
            st.markdown(f"<div style='text-align:center;font-weight:600;color:#64748b;font-size:13px;'>{name}</div>",
                        unsafe_allow_html=True)

    cal = calendar.Calendar(firstweekday=6)
    for week in cal.monthdayscalendar(year, month):
        cols = st.columns(7)
        for i, day in enumerate(week):
            with cols[i]:
                if day == 0:
                    st.write("")
                else:
                    ds = f"{year}-{month:02d}-{day:02d}"
                    has_data = ds in exp_dates_set
                    is_selected = ds == st.session_state.exp_selected_date

                    if is_selected:
                        st.button(str(day), key=f"exp_cal_{ds}", type="primary", use_container_width=True)
                    elif has_data:
                        st.button(str(day), key=f"exp_cal_{ds}",
                                  on_click=lambda d=ds: st.session_state.update({"exp_selected_date": d}),
                                  use_container_width=True)
                    else:
                        cat, detail = _exp_classify_date(ds, _active_ver)
                        if cat in ("can_predict", "need_update"):
                            # 可预测的日期 — 可点击，触发预测
                            st.button(str(day), key=f"exp_cal_{ds}",
                                      on_click=lambda d=ds: st.session_state.update({
                                          "exp_selected_date": d, "exp_trigger_predict": d
                                      }),
                                      use_container_width=True)
                        elif cat == "predicted_empty":
                            # 已预测但无符合条件选股 — 灰色禁用 + ⊙ 标记区分"未预测"
                            st.markdown(
                                f"<div style='text-align:center;color:#94a3b8;font-size:13px;"
                                f"padding:6px 0;border-radius:6px;' title='{detail}'>⊙{day}</div>",
                                unsafe_allow_html=True
                            )
                        else:
                            st.button(str(day), key=f"exp_cal_{ds}", disabled=True, use_container_width=True)

    # 回到最新 (当前版本最新日期)
    latest_exp_date = _version_dates[-1].isoformat() if _version_dates else all_exp_dates[-1].isoformat()
    if st.session_state.exp_selected_date != latest_exp_date:
        if st.button("⏩ 回到最新日期", key="exp_btn_latest", use_container_width=True, type="primary"):
            st.session_state.exp_selected_date = latest_exp_date
            st.rerun()
    else:
        st.markdown(f"""
        <div style='text-align:center;padding:8px;color:#64748b;font-size:12px;'>
            已是最新: {latest_exp_date}
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("""
    **V4**: 事件硬过滤+Hunter排名
    - 过滤极端强势事件
    - 排除假突破特征

    **V8**: 突破前夜特征
    - 因子排名40%
    - 强势事件40%
    - 弱势事件扣分20%

    **Range v1.1**: 震荡市场事件驱动物种
    - 100 技术事件 + 18 结构事件 (OHLCV)
    - Walkforward IC + t3dom 融合 (K=70)
    - IC^0.2 权重 + log2(n) boost
    - Regime 过滤: HS300 20日波动率 >= 13.5%
    - Replay: 2022-2026 (4 段 regime ON)
    - OOS T+5 = +0.899% (v1.0: +0.809%)

    **跨周期物种**: 日线+60min EOD 协同 (V2 多均线趋势检测)
    - 4 动量/突破物种 (趋势缩量蓄势/突破回撤买点/趋势回撤买点/量能突破)
    - 64 筛选 combo × 4 物种映射
    - 6 状态 (extreme_low/high, break_up_p30/down_p70, trend_up/dn)
    - 试点因子: rsi1, macd, k, vol, cci
    - 多均线趋势检测: MA5/10/20/30/60/135, 3日斜率, 趋势得分 >0.5 (上升) / >=0.67 (强上升)
    - Rolling: 日线120日 + 60min EOD 20日 + close 300日 warmup (MA135)
    - Replay: 2022-2026 (1058 交易日, avg_ret_5d +0.90%)

    **V型反转物种 V3** (2026-07-22 真假反弹差异研究): V2 + 回撤深度过滤 + 负信号减分
    - V2基础: 强势股回撤反弹 (pre_ret_5d<=-5% AND daily_ret>3%) + 10个Top IC combo事件
    - V3新增回撤深度过滤: pre_ret_20d <= -10% (47号: 真反弹-17% vs 假反弹+3%, IC=-0.32)
    - V3新增负信号减分: V2_score - 0.5*neg_penalty (6个假反弹偏向状态, 47号占比diff<-13%)
    - 负信号: 日线 rsi3_trend_up/sd_trend_dn/adx_trend_dn + 60min qd/rsi1/cci_break_up_p30
    - 验证 (49号): V3 mean=4.37% vs V2 2.09% (Δ+2.28%), win=58.91%, big_dn=18.99%, IC=0.2801
    - 2026年6-7月假反弹期: V3 mean=-1.44% vs V2 -2.11% (改善0.67%), big_dn 35.04% vs 42.60%
    - 覆盖率 47% (days=231/489), 宁可少选不可选错

    **Vanguard**: 先锋排名动量 (已迁移至主页面)
    - 两阶段选择：Hunter前25 → 动量+事件重排
    - Hunter排名85%（与v2一致确保覆盖）
    - 排名动量10%（3天排名改善）
    - 领先事件5%（量价孕育+形态准备+状态转变）
    - 比 v2 提前1-3天发现强势股信号

    **Smart-Gated 物种 V6** (Meta-Species, Regime-Gated 物种融合)
    - 不直接选股, 根据 market regime 切换调用其他物种
    - bull/sideways: cross_mp 为主, vtype/v2/reversal 补充 (进攻型)
    - bear: 严格只用 reversal, 不补充 (0 picks > 劣质 picks, 防守型)
    - panic: reversal 为主, vtype/cross_mp 补充 (捕捉反弹)
    - 永久禁用 v8/v4/vanguard (全 regime 跑输 random)
    - 整体 T+5d: +0.98% (vs random +0.51%, vs V1 +0.95%)
    - Bear regime: +0.45% (vs V1 -0.26%, +0.71% 改善)
    - 2026-07: -0.80% (vs V1 -1.69%, +0.89% 改善)
    - Replay: 2022-2026 (1068 交易日, 30 个 bear regime 无 picks 天数)
    - source 列显示实际子物种 (cross_mp/vtype/v2/reversal)

    **逆势物种 V6d** (已迁移至主页面)
    - V6d (生产版本): V5g (V4-l+SMX生命线+大角度惩罚) + 33因子强共振OR硬过滤 (mdi_el/rsi1_eh/jzd_tdn) + 加权
    - 跨期 top20 +0.85%, big_dn 3.2%; 7月 +5.08%, big_dn 1.2%
    - V6e 分层选股已回退 (Tier2 V5g基础补足稀释了Tier1强共振优势)
    - 35-43号反向工程研究证明 reversal V6d 是熊市最优物种
    """)

# ===== 主区域 =====
selected_date = st.session_state.exp_selected_date
active_version = st.session_state.exp_active_version

# 处理触发预测（实验页面）
if st.session_state.get("exp_trigger_predict"):
    predict_date = st.session_state.exp_trigger_predict
    st.session_state.exp_trigger_predict = None

    cat, detail = _exp_classify_date(predict_date, active_version)

    if cat in ("non_trading", "future_non_trading", "future_unavailable"):
        st.warning(f"**{predict_date}** {detail}，无法预测")
        st.stop()

    if cat == "has_data":
        st.session_state.exp_selected_date = predict_date
        st.rerun()

    # 需要先更新数据
    if cat in ("need_update", "future_no_data"):
        with st.spinner(f"正在更新数据（dh update all + update-index），请稍候..."):
            update_ok = _exp_run_datahub_update()
        if not update_ok:
            st.stop()
        trading_days = load_trading_days_from_cs()
        cat, detail = _exp_classify_date(predict_date, active_version)
        if cat not in ("can_predict", "has_data"):
            st.warning(f"**{predict_date}** 数据更新后仍无法预测：{detail}")
            st.stop()

    _ver_label = {"v2": "V2", "v4": "V4", "v8": "V8", "vanguard": "Vanguard", "smart_gated": "智能门控"}.get(active_version, active_version.upper())
    with st.spinner(f"正在执行 **{predict_date}** 的预测（{_ver_label}），请稍候..."):
        success = _exp_run_prediction(predict_date, active_version)

    if success:
        # 重新加载当前版本数据 + empty marker 缓存
        if active_version == "v2":
            v2_df = load_experiment_top20("v2")
            v2_dates = sorted(v2_df['date'].unique().to_list()) if len(v2_df) > 0 else []
            v2_empty_dates = load_empty_pick_dates("v2")
        elif active_version == "v4":
            v4_df = load_experiment_top20("v4")
            v4_dates = sorted(v4_df['date'].unique().to_list()) if len(v4_df) > 0 else []
            v4_empty_dates = load_empty_pick_dates("v4")
        elif active_version == "v8":
            v8_df = load_experiment_top20("v8")
            v8_dates = sorted(v8_df['date'].unique().to_list()) if len(v8_df) > 0 else []
            v8_empty_dates = load_empty_pick_dates("v8")
        elif active_version == "vanguard":
            vanguard_df = load_experiment_top20("vanguard")
            vanguard_dates = sorted(vanguard_df['date'].unique().to_list()) if len(vanguard_df) > 0 else []
            vanguard_empty_dates = load_empty_pick_dates("vanguard")
        elif active_version == "smart_gated":
            smart_gated_df = load_experiment_top20("smart_gated")
            smart_gated_dates = sorted(smart_gated_df['date'].unique().to_list()) if len(smart_gated_df) > 0 else []
            smart_gated_empty_dates = load_empty_pick_dates("smart_gated")
        st.session_state.exp_selected_date = predict_date
        # 检查是否有选股结果
        from components.data_loader import load_top20 as _load_top20
        _check_df = _load_top20(predict_date, source=active_version)
        if _check_df is None or _check_df.is_empty():
            st.info(f"**{predict_date}** 预测完成，但当日无符合条件的选股。{_ver_label}")
        else:
            st.success(f"**{predict_date}** 预测完成！{_ver_label}")
        st.rerun()
    else:
        st.stop()

version_labels = {
    "v2": "V2 — Hunter因子加权排名+DXQR/ZLCC信号优化",
    "v4": "V4 — 事件硬过滤+排名",
    "v8": "V8 — 突破前夜特征",
    "vanguard": "Vanguard — 突破先锋物种 (合并前原物种, 供对比)",
    "smart_gated": "Smart-Gated 物种 V6 — Regime-Gated 物种融合 (bull/sideways=cross_mp; bear=严格只用reversal; panic=reversal+vtype/cross_mp)",
}

st.markdown(f"## 🧪 实验页面: {version_labels[active_version]}")
st.markdown(f"**日期**: {selected_date}")

# 加载选中日期的数据（只显示Top20）
if active_version == "v2":
    exp_df = v2_df
elif active_version == "v8":
    exp_df = v8_df
elif active_version == "vanguard":
    exp_df = vanguard_df
elif active_version == "smart_gated":
    exp_df = smart_gated_df
else:
    exp_df = v4_df
day_df = exp_df.filter(pl.col('date') == date.fromisoformat(selected_date))
if len(day_df) > 20:
    day_df = day_df.sort('score', descending=True).head(20)
    # 重新计算rank为1-20
    day_df = day_df.with_columns(pl.lit(0).alias("rank"))
    ranks = list(range(1, len(day_df) + 1))
    day_df = day_df.with_columns(pl.Series("rank", ranks))

if day_df.is_empty():
    _ver_label = {"v2": "V2", "v4": "V4", "v8": "V8", "vanguard": "Vanguard", "smart_gated": "智能门控"}.get(active_version, active_version.upper())
    cat, detail = _exp_classify_date(selected_date, active_version)
    if cat in ("can_predict", "need_update"):
        st.info(f"**{selected_date}** 暂无 {_ver_label} 数据。点击日历中该日期的按钮可自动触发预测。")
    elif cat == "predicted_empty":
        st.info(f"**{selected_date}** {detail}。日历中以 ⊙ 标识, 无需重复触发预测。")
    else:
        st.warning(f"⚠️ {selected_date} 无 {_ver_label} 实验数据：{detail}")
    st.stop()

# 跨类别共振 symbol 集合 — 同日期被不同类别文明也选中的股票 (用于整行高亮)
resonance_symbols = load_cross_category_resonance(selected_date, active_version)

# cross_mp alpha 共振 symbol 集合 — cross_mp 与 v2/v4/v8/vanguard 互选的股票 (金色高亮)
# 回测证明: 这类共振 T+5 收益 +2.6%~+4.6%, 是最强 alpha 组合核
cross_mp_alpha_symbols = load_cross_mp_alpha_resonance(selected_date, active_version)

# 加载收盘价（使用缓存避免重复加载）
symbols = day_df['symbol'].to_list()
symbols_tuple = tuple(symbols)
pick_closes = _cached_closes_on_date(selected_date, symbols_tuple)
latest_closes = _cached_latest_closes(symbols_tuple)

st.markdown(f'<div id="exp-top20-section"></div>', unsafe_allow_html=True)

# 表格样式（与主页面一致）
table_html = """<div class="stock-card">
<table class="stock-table">
<thead><tr>
    <th style="width:5%;">#</th>
    <th style="width:10%;">代码</th>
    <th style="width:14%;">名称</th>
    <th style="width:12%;">物种/版本</th>
    <th style="width:10%;">评分</th>
    <th style="width:8%;">上榜</th>
    <th style="width:12%;">选出日收盘</th>
    <th style="width:12%;">最新收盘</th>
    <th style="width:9%;">涨跌</th>
</tr></thead><tbody>
"""

for row in day_df.sort('rank').iter_rows(named=True):
    rank = row.get("rank", 0)
    symbol = row.get("symbol", "")
    name = row.get("name", "")
    score = row.get("score", 0) or 0

    pick_close = pick_closes.get(symbol)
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

    version_label = {"v2": "V2", "v4": "V4", "v8": "V8", "vanguard": "Vanguard", "smart_gated": "智能门控", "cross_mp": "跨周期"}.get(active_version, active_version.upper())

    # 跨周期文明子策略中文名 (cross_mp 是元文明, species_id=CIV_CROSS_MP, sub_species_id 记录子物种)
    _cross_mp_sub_zh = {
        "SP_TREND_VOLDRY": "趋势缩量蓄势",
        "SP_BREAKOUT_PULLBACK": "突破回撤买点",
        "SP_TREND_DIP": "趋势回撤买点",
        "SP_VOL_BREAKOUT": "量能突破",
    }
    # Smart-Gated: source 列显示实际子物种 (cross_mp/vtype/v2/reversal)
    _smart_gated_source_zh = {
        "cross_mp": "跨周期",
        "vtype": "V型反转",
        "v2": "V2动量",
        "reversal": "逆势",
    }
    if active_version == "smart_gated":
        # source 列是实际子物种 (cross_mp/vtype/v2/reversal), 显示中文
        src = row.get("source", "")
        species_display = _smart_gated_source_zh.get(src, src or version_label)
    elif active_version == "cross_mp":
        # cross_mp 元物种: 优先从 sub_species_id 读取子策略中文名, 旧数据回退到 species_id
        sub_sp = row.get("sub_species_id") or row.get("species_id", "")
        species_display = _cross_mp_sub_zh.get(sub_sp, sub_sp or version_label)
    else:
        species_display = version_label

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
    <td class="species-cell">{species_display}</td>
    <td class="{score_cls}">{score_str}</td>
    <td>{streak_html}</td>
    <td class="close-cell">{pick_str}</td>
    <td class="close-cell">{latest_str}</td>
    <td class="{change_cls}">{change_str}</td>
</tr>"""

table_html += "</tbody></table></div>"
table_html += """<div style="color:#64748b; font-size:13px; margin-top:8px; padding:0 4px;">
⚠️ 实验数据 — 仅供研究，不影响ACOS V2/2.1正式结果
<br>🔀 <span style="color:#a855f7;">紫色高亮</span> = 跨类别共振股 (同日被不同类别文明也选中: trend/reversal 互跨)
<br>⚡ <span style="color:#f59e0b;">金色高亮</span> = 跨周期 alpha 共振 (cross_mp 与 v2/v4/v8/vanguard 同日同时选中, 回测 T+5 +2.6%~+4.6%)
</div>"""
st.markdown(table_html, unsafe_allow_html=True)
