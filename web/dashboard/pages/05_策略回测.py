"""策略回测 - ACOS 2.1-7 WalkForward验证与Reality反馈"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

import streamlit as st
import polars as pl

from components.data_loader import (
    load_backtest_results, load_production_species, load_species_registry,
    load_allocation_history, load_prediction_log, load_reality_slice_library,
)
from components.charts import allocation_timeline
from components.theme import apply_dark_theme

st.set_page_config(page_title="策略回测", page_icon="📊", layout="wide")
apply_dark_theme()

st.title("策略回测与Reality反馈")

# 加载数据
backtest_df = load_backtest_results()
prod_df = load_production_species()
species_df = load_species_registry()
alloc_df = load_allocation_history()
pred_log = load_prediction_log()
reality_lib = load_reality_slice_library()

# ===== Reality Slice =====
st.subheader("Reality Slice Library")
if not reality_lib.is_empty():
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总切片数", f"{reality_lib.height}")
    with col2:
        if "regime" in reality_lib.columns:
            n_regimes = reality_lib.select("regime").n_unique()
            st.metric("市场状态种类", f"{n_regimes}")
    with col3:
        if "date" in reality_lib.columns:
            date_range = f"{reality_lib['date'].min()} ~ {reality_lib['date'].max()}"
            st.metric("日期范围", date_range)

    # Regime分布
    if "regime" in reality_lib.columns:
        regime_dist = reality_lib.group_by("regime").len().sort("len", descending=True)
        st.write("市场状态分布")
        import plotly.graph_objects as go
        fig = go.Figure(go.Pie(
            labels=regime_dist["regime"].to_list(),
            values=regime_dist["len"].to_list(),
            hole=0.4,
            marker_colors=["#10b981", "#ef4444", "#60a5fa", "#8b5cf6", "#f59e0b", "#f97316"],
        ))
        fig.update_layout(template="plotly_dark", height=350, paper_bgcolor="#0f172a")
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Reality Slice Library为空，请运行 `dh update` 更新数据")

st.divider()

# ===== 预测历史 =====
st.subheader("预测历史")
if not pred_log.is_empty():
    col1, col2 = st.columns(2)
    with col1:
        st.metric("预测天数", f"{pred_log.height}")
        if "date" in pred_log.columns:
            st.write(f"从 {pred_log['date'].min()} 到 {pred_log['date'].max()}")
    with col2:
        if "extinction" in pred_log.columns:
            extinction_count = pred_log.filter(pl.col("extinction") == True).height
            st.metric("灭绝天数", f"{extinction_count}")

    # 预测日志表格
    display_cols = [c for c in ["date", "niche_signature", "market_regime", "confidence", "extinction"] if c in pred_log.columns]
    if display_cols:
        rename_map = {"date": "日期", "niche_signature": "生态位", "market_regime": "市场", "confidence": "置信度", "extinction": "灭绝"}
        actual_rename = {c: rename_map.get(c, c) for c in display_cols}
        st.dataframe(pred_log.sort("date", descending=True).select(display_cols).rename(actual_rename), hide_index=True, use_container_width=True)
else:
    st.info("暂无预测历史，请运行 `th civilization v2-runtime` 或 `th civilization v2-replay`")

st.divider()

# ===== 策略分配时间线 =====
st.subheader("策略分配时间线")
if not alloc_df.is_empty():
    st.plotly_chart(allocation_timeline(alloc_df), use_container_width=True)

    # Persistence & Reality Weights
    if "persistence" in alloc_df.columns and "reality_weights" in alloc_df.columns:
        st.write("动态权重详情")
        latest = alloc_df.sort("date", descending=True).head(5)
        for row in latest.iter_rows(named=True):
            date = row.get("date", "")
            niche = row.get("niche_signature", "")
            persistence = row.get("persistence", "{}")
            reality_w = row.get("reality_weights", "{}")
            confidence = row.get("confidence", 0)

            if isinstance(persistence, str):
                persistence = json.loads(persistence)
            if isinstance(reality_w, str):
                reality_w = json.loads(reality_w)

            with st.expander(f"{date} — Niche: {niche}, Confidence: {confidence:.3f}"):
                c1, c2 = st.columns(2)
                with c1:
                    st.write("Persistence:", {k: f"{v:.2f}" for k, v in persistence.items()})
                with c2:
                    st.write("Reality Weight:", {k: f"{v:.2f}" for k, v in reality_w.items()})
else:
    st.info("暂无分配历史")

st.divider()

# ===== 回测结果 =====
st.subheader("WalkForward回测")
if not backtest_df.is_empty():
    st.dataframe(backtest_df, hide_index=True, use_container_width=True)
elif not prod_df.is_empty():
    st.dataframe(prod_df.sort("avg_ic", descending=True) if "avg_ic" in prod_df.columns else prod_df, hide_index=True, use_container_width=True)
else:
    st.info("暂无回测数据")

# ===== 验证门槛 =====
st.divider()
st.subheader("验证门槛")
st.write("| 指标 | 阈值 | 说明 |")
st.write("|------|------|------|")
st.write("| IC | > 0.03 | 信息系数 |")
st.write("| ICIR | > 0.5 | IC信息比率 |")
st.write("| 方向准确率 | > 52% | 方向准确率 |")
st.write("| Reality Score | > 0.6 | 现实分数 |")

# ===== 操作 =====
st.divider()
st.subheader("操作")
st.info("""
请使用命令行执行：
- `th civilization v2-runtime` — 每日运行（Reality更新+预测）
- `th civilization v2-replay` — Bootstrap重演
- `th civilization v2-drift` — 检查Reality漂移
""")
