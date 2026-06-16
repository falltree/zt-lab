"""引导文明 - ACOS 引导目标设置与物种适应度评估"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

import streamlit as st
import polars as pl

from components.data_loader import (
    load_species_registry, load_prediction_log, load_top20,
)
from components.theme import apply_dark_theme
from trainer.civilization.guidance import GuidanceEngine

st.set_page_config(page_title="引导文明", page_icon="🧭", layout="wide")
apply_dark_theme()

# ===== 常量 =====
SPECIES_NAME_MAP = {
    "SP_001": "守护者-反转防守",
    "SP_002": "猎手-动量突破",
    "SP_003": "公民-量价共振",
}

SPECIES_STRATEGY_MAP = {
    "SP_001": "Guardian",
    "SP_002": "Hunter",
    "SP_003": "Citizen",
}

WEIGHT_LABELS = {
    "profit": "盈利",
    "stability": "稳定",
    "drawdown": "回撤",
    "diversity": "多样性",
}

WEIGHT_COLORS = {
    "profit": "#34d399",
    "stability": "#60a5fa",
    "drawdown": "#f59e0b",
    "diversity": "#c084fc",
}

DEFAULT_WEIGHTS = {
    "profit": 40,
    "stability": 30,
    "drawdown": 20,
    "diversity": 10,
}

DEFAULT_THRESHOLDS = {
    "profit_target": 20,
    "max_drawdown": 15,
    "min_win_rate": 55,
    "min_diversity": 30,
}

THRESHOLD_LABELS = {
    "profit_target": "目标年化收益",
    "max_drawdown": "最大回撤",
    "min_win_rate": "最低胜率",
    "min_diversity": "最低多样性",
}

THRESHOLD_MAX = {
    "profit_target": 100,
    "max_drawdown": 50,
    "min_win_rate": 100,
    "min_diversity": 100,
}


# ===== 加载当前配置 =====
def load_current_config():
    """从guidance.yaml加载当前配置到session_state"""
    try:
        config = GuidanceEngine.load_objectives()
        obj = config.get("objectives", GuidanceEngine.DEFAULT_OBJECTIVES)
        thr = config.get("thresholds", GuidanceEngine.DEFAULT_THRESHOLDS)
        # 权重转为0~100整数
        for key in DEFAULT_WEIGHTS:
            if key not in st.session_state:
                st.session_state[f"weight_{key}"] = int(round(obj.get(key, DEFAULT_WEIGHTS[key] / 100) * 100))
        for key in DEFAULT_THRESHOLDS:
            if key not in st.session_state:
                st.session_state[f"thr_{key}"] = int(round(thr.get(key, DEFAULT_THRESHOLDS[key] / 100 if key != "min_diversity" else DEFAULT_THRESHOLDS[key] / 100) * 100))
    except Exception:
        for key in DEFAULT_WEIGHTS:
            if key not in st.session_state:
                st.session_state[f"weight_{key}"] = DEFAULT_WEIGHTS[key]
        for key in DEFAULT_THRESHOLDS:
            if key not in st.session_state:
                st.session_state[f"thr_{key}"] = DEFAULT_THRESHOLDS[key]


load_current_config()

# ===== Section 1: 引导目标设置 =====
st.title("🧭 引导文明")
st.subheader("引导目标设置")

# 当前权重柱状图
weight_data = {
    "维度": [],
    "权重": [],
}
for key in ["profit", "stability", "drawdown", "diversity"]:
    weight_data["维度"].append(WEIGHT_LABELS[key])
    weight_data["权重"].append(st.session_state.get(f"weight_{key}", DEFAULT_WEIGHTS[key]))

weight_df = pl.DataFrame(weight_data)
st.bar_chart(weight_df, x="维度", y="权重", color="#60a5fa", use_container_width=True)

st.markdown("---")

# 权重滑块
st.markdown("#### 权重调节")
slider_cols = st.columns(4)
for i, key in enumerate(["profit", "stability", "drawdown", "diversity"]):
    with slider_cols[i]:
        st.slider(
            f"{WEIGHT_LABELS[key]}",
            min_value=0,
            max_value=100,
            value=st.session_state.get(f"weight_{key}", DEFAULT_WEIGHTS[key]),
            key=f"weight_{key}",
        )

# 权重归一化提示
total_weight = sum(st.session_state.get(f"weight_{key}", 0) for key in DEFAULT_WEIGHTS)
if total_weight > 0 and abs(total_weight - 100) > 1:
    st.caption(f"⚠️ 当前权重总和为 {total_weight}，保存时将自动归一化至 100%")

# 阈值设置
st.markdown("---")
st.markdown("#### 阈值设置")
thr_cols = st.columns(4)
for i, key in enumerate(["profit_target", "max_drawdown", "min_win_rate", "min_diversity"]):
    with thr_cols[i]:
        st.number_input(
            f"{THRESHOLD_LABELS[key]} (%)",
            min_value=0,
            max_value=THRESHOLD_MAX[key],
            value=st.session_state.get(f"thr_{key}", DEFAULT_THRESHOLDS[key]),
            key=f"thr_{key}",
        )

# 保存 / 重置按钮
btn_cols = st.columns([1, 1, 4])
with btn_cols[0]:
    if st.button("💾 保存", use_container_width=True):
        obj_weights = {
            "profit": st.session_state["weight_profit"] / 100,
            "stability": st.session_state["weight_stability"] / 100,
            "drawdown": st.session_state["weight_drawdown"] / 100,
            "diversity": st.session_state["weight_diversity"] / 100,
        }
        thresholds = {
            "profit_target": st.session_state["thr_profit_target"] / 100,
            "max_drawdown": st.session_state["thr_max_drawdown"] / 100,
            "min_win_rate": st.session_state["thr_min_win_rate"] / 100,
            "min_diversity": st.session_state["thr_min_diversity"] / 100,
        }
        try:
            GuidanceEngine.save_objectives({
                "objectives": obj_weights,
                "thresholds": thresholds,
            })
            st.success("✅ 引导目标已保存到 config/guidance.yaml")
        except Exception as e:
            st.error(f"❌ 保存失败: {e}")

with btn_cols[1]:
    if st.button("🔄 重置默认", use_container_width=True):
        for key in DEFAULT_WEIGHTS:
            st.session_state[f"weight_{key}"] = DEFAULT_WEIGHTS[key]
        for key in DEFAULT_THRESHOLDS:
            st.session_state[f"thr_{key}"] = DEFAULT_THRESHOLDS[key]
        st.rerun()

st.divider()

# ===== Section 2: 物种适应度评估 =====
st.subheader("物种适应度评估")

# 加载数据
species_df = load_species_registry()
pred_log = load_prediction_log()

# 构建物种预测历史
species_pred_history = {}  # species_id -> [{date, symbols, scores, returns}, ...]
if not pred_log.is_empty() and "species_weights" in pred_log.columns:
    for row in pred_log.iter_rows(named=True):
        date_val = str(row.get("date", ""))
        top_codes = row.get("top_n_codes", [])
        if isinstance(top_codes, str):
            try:
                top_codes = json.loads(top_codes)
            except (json.JSONDecodeError, TypeError):
                top_codes = []

        sw_str = row.get("species_weights", "{}")
        try:
            sw = json.loads(sw_str) if isinstance(sw_str, str) else sw_str
        except (json.JSONDecodeError, TypeError):
            sw = {}

        # 为每个物种构建预测历史条目
        for sid, weight in sw.items():
            if sid not in species_pred_history:
                species_pred_history[sid] = []
            # 将top_codes按物种权重比例分配
            n_codes = max(1, int(len(top_codes) * weight)) if top_codes else 0
            assigned_symbols = top_codes[:n_codes] if top_codes else []
            entry = {
                "date": date_val,
                "symbols": assigned_symbols,
                "scores": [],
                "returns": None,
            }
            species_pred_history[sid].append(entry)

# 计算适应度
fitness_results = []
objectives_config = GuidanceEngine.load_objectives()
objectives = objectives_config.get("objectives", GuidanceEngine.DEFAULT_OBJECTIVES)

species_ids = ["SP_001", "SP_002", "SP_003"]
for sid in species_ids:
    pred_history = species_pred_history.get(sid, [])
    result = GuidanceEngine.compute_fitness(
        species_id=sid,
        prediction_history=pred_history,
        objectives=objectives,
    )
    fitness_results.append({
        "物种": sid,
        "策略类型": SPECIES_NAME_MAP.get(sid, sid),
        "适应度": result["fitness"],
        "盈利分": result["profit_score"],
        "稳定分": result["stability_score"],
        "回撤分": result["drawdown_score"],
        "多样性分": result["diversity_score"],
    })

# 适应度表格（带颜色标记）
st.markdown("#### 适应度评估结果")

if fitness_results:
    fitness_df = pl.DataFrame(fitness_results)

    # 构建带颜色标记的HTML表格
    header_html = """
    <table style="width:100%; border-collapse:collapse; font-size:0.9rem;">
        <thead>
            <tr style="background:#1e293b; color:#94a3b8; border-bottom:2px solid #334155;">
                <th style="padding:10px; text-align:left;">物种</th>
                <th style="padding:10px; text-align:left;">策略类型</th>
                <th style="padding:10px; text-align:center;">适应度</th>
                <th style="padding:10px; text-align:center;">盈利分</th>
                <th style="padding:10px; text-align:center;">稳定分</th>
                <th style="padding:10px; text-align:center;">回撤分</th>
                <th style="padding:10px; text-align:center;">多样性分</th>
            </tr>
        </thead>
        <tbody>
    """

    for fr in fitness_results:
        fitness_val = fr["适应度"]
        if fitness_val > 0.6:
            fitness_color = "#34d399"
        elif fitness_val >= 0.4:
            fitness_color = "#fbbf24"
        else:
            fitness_color = "#ef4444"

        def score_cell(val):
            if val > 0.6:
                c = "#34d399"
            elif val >= 0.4:
                c = "#fbbf24"
            else:
                c = "#ef4444"
            return f'<td style="padding:10px; text-align:center; color:{c}; font-weight:600;">{val:.3f}</td>'

        row_html = f"""
            <tr style="background:#0f172a; border-bottom:1px solid #1e293b;">
                <td style="padding:10px; color:#60a5fa; font-weight:700;">{fr['物种']}</td>
                <td style="padding:10px; color:#e2e8f0;">{fr['策略类型']}</td>
                <td style="padding:10px; text-align:center; color:{fitness_color}; font-weight:700; font-size:1.05rem;">{fitness_val:.3f}</td>
                {score_cell(fr['盈利分'])}
                {score_cell(fr['稳定分'])}
                {score_cell(fr['回撤分'])}
                {score_cell(fr['多样性分'])}
            </tr>
        """
        header_html += row_html

    header_html += "</tbody></table>"
    st.markdown(header_html, unsafe_allow_html=True)

    # 适应度分解柱状图
    st.markdown("---")
    st.markdown("#### 适应度分解")

    chart_data = {
        "维度": [],
        "SP_001": [],
        "SP_002": [],
        "SP_003": [],
    }
    for dim_key, dim_label in [("盈利分", "盈利分"), ("稳定分", "稳定分"), ("回撤分", "回撤分"), ("多样性分", "多样性分")]:
        chart_data["维度"].append(dim_label)
        for fr in fitness_results:
            chart_data[fr["物种"]].append(fr[dim_key])

    chart_df = pl.DataFrame(chart_data)
    st.bar_chart(chart_df, x="维度", y=["SP_001", "SP_002", "SP_003"], use_container_width=True)

    # 物种图例
    legend_cols = st.columns(3)
    for i, sid in enumerate(species_ids):
        with legend_cols[i]:
            st.markdown(
                f'<div style="text-align:center; color:#94a3b8; font-size:0.85rem;">'
                f'<span style="color:#60a5fa; font-weight:600;">{sid}</span> — {SPECIES_NAME_MAP[sid]}'
                f'</div>',
                unsafe_allow_html=True,
            )

else:
    st.info("暂无适应度评估数据，请先运行预测流程")

# ===== 底部说明 =====
st.divider()
st.caption(
    "适应度 = 盈利权重×盈利分 + 稳定权重×稳定分 + 回撤权重×回撤分 + 多样性权重×多样性分  |  "
    "颜色: 🟢 > 0.6  🟡 0.4~0.6  🔴 < 0.4"
)
