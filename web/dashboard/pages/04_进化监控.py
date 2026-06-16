"""进化监控 - 基因/胚胎/物种进化状态"""
import json
import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import polars as pl

from components.data_loader import (
    load_genome_registry, load_species_registry, load_prediction_log,
)
from components.theme import apply_dark_theme

st.set_page_config(page_title="进化监控", page_icon="🔬", layout="wide")
apply_dark_theme()

# ===== 翻译映射 =====
STATE_ZH = {
    "SQUEEZE": "挤压", "BEARISH": "看跌", "BULLISH": "看涨",
    "OVERSOLD": "超卖", "OVERBOUGHT": "超买", "NORMAL": "正常",
    "RECOVERING": "恢复中", "BOUNCE": "反弹",
    "ALIGNED_DOWN": "同步下行", "ALIGNED_UP": "同步上行",
}

SEMANTIC_LABEL_ZH = {
    "Volatility Compression": "波动率压缩",
    "Bearish Momentum": "看跌动量",
    "Smart Money Bearish": "主力看空",
    "Momentum Bounce": "动量反弹",
    "Oversold Bounce": "超卖反弹",
    "Trend Recovery": "趋势恢复",
    "Bullish Momentum": "看涨动量",
    "Smart Money Bullish": "主力看多",
}

GENOME_TYPE_ZH = {
    "primitive": "原始因子", "derived": "衍生因子",
    "event": "事件", "combo_event": "组合事件",
}

SOURCE_FACTOR_ZH = {
    "DMI": "趋向指标", "DXQR": "多空强弱", "ZLCC": "主力持仓",
    "RSI": "相对强弱", "KDJ": "随机指标", "CCI": "商品通道",
    "ADTM": "动态动量", "VOL": "成交量", "BOLL": "布林带",
    "MACD": "指数平滑异同",
}

STRATEGY_TYPE_ZH = {
    "Guardian": "守护者-反转防守", "Hunter": "猎手-动量突破",
    "Citizen": "公民-量价共振", "Explorer": "探索者",
}


def translate_expression(expr: str) -> str:
    """翻译表达式中的状态名为中文"""
    for en, zh in STATE_ZH.items():
        expr = expr.replace(en, zh)
    return expr


def translate_semantic_label(label: str) -> str:
    """翻译语义标签"""
    if not label:
        return ""
    # 处理组合标签如 "Smart Money Bearish + Bearish Momentum"
    parts = label.split(" + ")
    translated = [SEMANTIC_LABEL_ZH.get(p.strip(), p.strip()) for p in parts]
    return " + ".join(translated)


def translate_semantic_desc(desc: str) -> str:
    """翻译语义描述中的状态名和因子名"""
    if not desc:
        return ""
    for en, zh in STATE_ZH.items():
        desc = desc.replace(en, zh)
    return desc


# ===== 加载数据 =====
genome_df = load_genome_registry()
species_df = load_species_registry()
pred_log = load_prediction_log()

# ===== 进化统计 =====
st.title("🔬 进化监控")
st.subheader("进化统计")

total_genomes = genome_df.height if not genome_df.is_empty() else 0
active_genomes = 0
if not genome_df.is_empty() and "status" in genome_df.columns:
    active_genomes = genome_df.filter(pl.col("status") == "active").height

total_species = species_df.height if not species_df.is_empty() else 0
active_species = 0
if not species_df.is_empty() and "active" in species_df.columns:
    active_species = species_df.filter(pl.col("active") == True).height

pred_days = pred_log.height if not pred_log.is_empty() else 0

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("基因总数", f"{total_genomes}")
with c2:
    st.metric("活跃基因", f"{active_genomes}")
with c3:
    st.metric("物种总数", f"{total_species}")
with c4:
    st.metric("活跃物种", f"{active_species}")
with c5:
    st.metric("预测天数", f"{pred_days}")

st.divider()

# ===== 活跃基因 Top5 =====
st.subheader("活跃基因 Top5")

if not genome_df.is_empty() and "fitness_score" in genome_df.columns:
    top5 = genome_df.sort("fitness_score", descending=True).head(5)
    cards = st.columns(min(top5.height, 5))
    for i, row in enumerate(top5.iter_rows(named=True)):
        with cards[i]:
            gid = row.get("genome_id", "")
            sf = row.get("source_factor", "")
            sf_zh = SOURCE_FACTOR_ZH.get(sf, sf)
            gt = row.get("genome_type", "")
            gt_zh = GENOME_TYPE_ZH.get(gt, gt)
            expr_raw = row.get("expression", "")
            expr_zh = translate_expression(expr_raw)
            fitness = row.get("fitness_score", 0.0)
            sl_raw = row.get("semantic_label", "")
            sl_zh = translate_semantic_label(sl_raw)
            sd_raw = row.get("semantic_description", "")
            sd_zh = translate_semantic_desc(sd_raw)

            st.markdown(f"""
            <div style="background:#1e293b; border-radius:10px; padding:14px; border:1px solid #334155;">
                <div style="color:#60a5fa; font-size:1.1rem; font-weight:700; margin-bottom:6px;">{gid}</div>
                <div style="color:#94a3b8; font-size:0.85rem;">来源因子: <span style="color:#e2e8f0;">{sf}({sf_zh})</span></div>
                <div style="color:#94a3b8; font-size:0.85rem;">基因类型: <span style="color:#e2e8f0;">{gt_zh}</span></div>
                <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">表达式: <span style="color:#fbbf24; font-size:0.8rem;">{expr_zh}</span></div>
                <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">适应度: <span style="color:#34d399; font-weight:700;">{fitness:.4f}</span></div>
                <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">语义标签: <span style="color:#c084fc;">{sl_zh}</span></div>
                <div style="color:#64748b; font-size:0.78rem; margin-top:4px;">{sd_zh}</div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.info("暂无基因数据")

st.divider()

# ===== 胚胎 Top5 =====
st.subheader("胚胎 Top5")

if not genome_df.is_empty():
    embryo_df = genome_df.filter(
        pl.col("species_id").is_null() | (pl.col("species_id") == "")
    )
    if not embryo_df.is_empty() and "fitness_score" in embryo_df.columns:
        top5_embryo = embryo_df.sort("fitness_score", descending=True).head(5)
        cards = st.columns(min(top5_embryo.height, 5))
        for i, row in enumerate(top5_embryo.iter_rows(named=True)):
            with cards[i]:
                gid = row.get("genome_id", "")
                sf = row.get("source_factor", "")
                sf_zh = SOURCE_FACTOR_ZH.get(sf, sf)
                gt = row.get("genome_type", "")
                gt_zh = GENOME_TYPE_ZH.get(gt, gt)
                expr_raw = row.get("expression", "")
                expr_zh = translate_expression(expr_raw)
                fitness = row.get("fitness_score", 0.0)
                sl_raw = row.get("semantic_label", "")
                sl_zh = translate_semantic_label(sl_raw)
                sd_raw = row.get("semantic_description", "")
                sd_zh = translate_semantic_desc(sd_raw)

                st.markdown(f"""
                <div style="background:#1e293b; border-radius:10px; padding:14px; border:1px solid #334155; border-left:3px solid #f59e0b;">
                    <div style="color:#f59e0b; font-size:1.1rem; font-weight:700; margin-bottom:6px;">🧬 {gid}</div>
                    <div style="color:#94a3b8; font-size:0.85rem;">来源因子: <span style="color:#e2e8f0;">{sf}({sf_zh})</span></div>
                    <div style="color:#94a3b8; font-size:0.85rem;">基因类型: <span style="color:#e2e8f0;">{gt_zh}</span></div>
                    <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">表达式: <span style="color:#fbbf24; font-size:0.8rem;">{expr_zh}</span></div>
                    <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">适应度: <span style="color:#34d399; font-weight:700;">{fitness:.4f}</span></div>
                    <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">语义标签: <span style="color:#c084fc;">{sl_zh}</span></div>
                    <div style="color:#64748b; font-size:0.78rem; margin-top:4px;">{sd_zh}</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("暂无胚胎数据")
else:
    st.info("暂无基因数据")

st.divider()

# ===== 物种 Top N =====
st.subheader("物种概览")

# 策略类型 → 因子组映射
STRATEGY_FACTOR_MAP = {
    "Guardian": {"groups": ["BOLL", "VOL", "ADTM", "DMI"], "label": "反转防守因子", "desc": "超跌反弹、低波动、底部放量"},
    "Hunter": {"groups": ["MACD", "RSI", "KDJ", "CCI", "DXQR"], "label": "动量突破因子", "desc": "强势突破、趋势加速、动量持续"},
    "Citizen": {"groups": ["MACD", "RSI", "KDJ", "DXQR", "ZLCC", "CCI"], "label": "量价共振因子", "desc": "成交量放大、资金流入、量价配合"},
    "Explorer": {"groups": ["DMI", "DXQR", "ZLCC", "RSI", "KDJ", "CCI", "ADTM", "VOL", "BOLL", "MACD"], "label": "全量因子"},
}

# Regime亲和性映射
REGIME_AFFINITY = {
    "Guardian": {"regimes": ["bear", "range", "panic"], "label": "熊市/震荡/恐慌", "desc": "在市场下跌和震荡中表现稳健，偏好低波动防御性股票"},
    "Hunter": {"regimes": ["bull", "euphoria"], "label": "牛市/狂热", "desc": "在市场上涨中捕捉超额收益，偏好高弹性突破性股票"},
    "Citizen": {"regimes": ["bull", "bear", "range"], "label": "牛市/熊市/震荡", "desc": "根据市场状态灵活调整，综合多因子信号选股"},
    "Explorer": {"regimes": ["range", "euphoria"], "label": "震荡/狂热", "desc": "尝试新因子组合和事件驱动策略"},
}
REGIME_ZH = {"bull": "牛市", "bear": "熊市", "range": "震荡", "volatile": "高波动", "euphoria": "狂热", "panic": "恐慌"}

# 因子组中文名
FACTOR_ZH = {
    "DMI": "趋向指标", "DXQR": "多空强弱", "ZLCC": "主力持仓",
    "RSI": "相对强弱", "KDJ": "随机指标", "CCI": "商品通道",
    "ADTM": "动态动量", "VOL": "成交量", "BOLL": "布林带", "MACD": "指数平滑异同",
}

# 构建物种→预测日志映射
species_pred_map = {}
if not pred_log.is_empty() and "species_weights" in pred_log.columns:
    for lr in pred_log.iter_rows(named=True):
        sw_str = lr.get("species_weights", "{}")
        try:
            sw = json.loads(sw_str) if isinstance(sw_str, str) else sw_str
        except (json.JSONDecodeError, TypeError):
            sw = {}
        for sid, weight in sw.items():
            if sid not in species_pred_map:
                species_pred_map[sid] = []
            species_pred_map[sid].append(weight)

if not species_df.is_empty():
    for row in species_df.iter_rows(named=True):
        sid = row.get("species_id", "")
        sname = row.get("species_name", "")
        stype = row.get("strategy_type", "")
        stype_zh = STRATEGY_TYPE_ZH.get(stype, stype)
        is_active = row.get("active", False)
        active_zh = "✅ 活跃" if is_active else "❌ 休眠"
        sd_raw = row.get("semantic_description", "")
        semantic_label = row.get("semantic_label", "")

        # 成员数
        member_count = 0
        if sd_raw:
            m_match = re.search(r"with (\d+) members", sd_raw)
            if m_match:
                member_count = int(m_match.group(1))

        # 因子偏好
        factor_info = STRATEGY_FACTOR_MAP.get(stype, {"groups": [], "label": "未知"})
        factor_groups = factor_info["groups"]
        factor_label = factor_info["label"]
        factor_desc = factor_info.get("desc", "")
        factor_names = "、".join(factor_groups)

        # Regime亲和性
        affinity = REGIME_AFFINITY.get(stype, {})
        regime_label = affinity.get("label", "") if affinity else ""

        # 预测参与
        pred_weights = species_pred_map.get(sid, [])
        avg_weight = sum(pred_weights) / len(pred_weights) if pred_weights else 0
        n_pred_days = len(pred_weights)

        st.markdown(f"""
        <div style="background:#1e293b; border-radius:10px; padding:16px; border:1px solid #334155; margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span style="color:#60a5fa; font-size:1.15rem; font-weight:700;">{sid}</span>
                    <span style="color:#94a3b8; font-size:0.9rem; margin-left:10px;">{sname}</span>
                </div>
                <div>
                    <span style="color:#94a3b8; font-size:0.85rem;">策略类型: </span>
                    <span style="color:#f59e0b; font-weight:600;">{stype_zh}</span>
                    <span style="margin-left:12px;">{active_zh}</span>
                </div>
            </div>
            <div style="color:#94a3b8; font-size:0.85rem; margin-top:8px;">
                成员数: <span style="color:#34d399;">{member_count}</span>
                &nbsp;|&nbsp; 语义标签: <span style="color:#c084fc;">{semantic_label or '-'}</span>
                &nbsp;|&nbsp; 因子偏好: <span style="color:#60a5fa;">{factor_label}({factor_names})</span>
                {"（" + factor_desc + "）" if factor_desc else ""}
            </div>
            <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">
                Regime亲和性: <span style="color:#f59e0b;">{regime_label}</span>
                &nbsp;|&nbsp; 预测天数: <span style="color:#60a5fa;">{n_pred_days}</span>
                &nbsp;|&nbsp; 平均权重: <span style="color:#c084fc;">{avg_weight:.3f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("暂无物种数据")

st.divider()

# ===== 基因类型分布 =====
st.subheader("基因类型分布")

if not genome_df.is_empty() and "genome_type" in genome_df.columns:
    type_counts = (
        genome_df.group_by("genome_type")
        .len()
        .sort("len", descending=True)
    )
    rows = []
    for r in type_counts.iter_rows(named=True):
        gt = r["genome_type"]
        gt_zh = GENOME_TYPE_ZH.get(gt, gt)
        rows.append({"类型": gt_zh, "数量": r["len"]})
    st.dataframe(pl.DataFrame(rows), hide_index=True, use_container_width=True)
else:
    st.info("暂无基因类型数据")

st.divider()

# ===== 因子来源分布 =====
st.subheader("因子来源分布")

if not genome_df.is_empty() and "source_factor" in genome_df.columns:
    sf_counts = (
        genome_df.group_by("source_factor")
        .len()
        .sort("len", descending=True)
    )
    rows = []
    for r in sf_counts.iter_rows(named=True):
        sf = r["source_factor"]
        sf_zh = SOURCE_FACTOR_ZH.get(sf, sf)
        rows.append({"因子": f"{sf}({sf_zh})", "数量": r["len"]})
    st.dataframe(pl.DataFrame(rows), hide_index=True, use_container_width=True)
else:
    st.info("暂无因子来源数据")
