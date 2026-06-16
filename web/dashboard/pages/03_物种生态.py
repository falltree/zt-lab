"""物种生态 - ACOS 2.1-7 物种详情与生态位画像"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import re

import streamlit as st
import polars as pl

from components.data_loader import (
    load_species_registry, load_genome_registry, load_prediction_log,
    load_allocation_history,
)
from components.theme import apply_dark_theme

st.set_page_config(page_title="物种生态", page_icon="🧬", layout="wide")
apply_dark_theme()

# ===== 常量映射 =====
STRATEGY_TYPE_LABELS = {
    "Guardian": "守护者-反转防守",
    "Hunter": "猎手-动量突破",
    "Citizen": "公民-量价共振",
    "Explorer": "探索者",
    "Balanced": "均衡",
}
STRATEGY_TYPE_COLORS = {
    "Guardian": "#10b981",
    "Hunter": "#ef4444",
    "Citizen": "#60a5fa",
    "Explorer": "#f59e0b",
    "Balanced": "#a78bfa",
}
STRATEGY_TYPE_EMOJI = {
    "Guardian": "🛡️",
    "Hunter": "🏹",
    "Citizen": "🏛️",
    "Explorer": "🧭",
    "Balanced": "⚖️",
}

# 策略类型 → 因子组映射
STRATEGY_FACTOR_MAP = {
    "Guardian": {
        "groups": ["BOLL", "VOL", "ADTM", "DMI"],
        "label": "反转防守因子",
        "desc": "超跌反弹、低波动、底部放量",
    },
    "Hunter": {
        "groups": ["MACD", "RSI", "KDJ", "CCI", "DXQR"],
        "label": "动量突破因子",
        "desc": "强势突破、趋势加速、动量持续",
    },
    "Citizen": {
        "groups": ["MACD", "RSI", "KDJ", "DXQR", "ZLCC", "CCI"],
        "label": "量价共振因子",
        "desc": "成交量放大、资金流入、量价配合",
    },
    "Explorer": {
        "groups": ["DMI", "DXQR", "ZLCC", "RSI", "KDJ", "CCI", "ADTM", "VOL", "BOLL", "MACD"],
        "label": "全量因子",
    },
}

# Regime亲和性映射
REGIME_AFFINITY = {
    "Guardian": {"regimes": ["bear", "range", "panic"], "label": "熊市/震荡/恐慌", "desc": "在市场下跌和震荡中表现稳健，偏好低波动防御性股票"},
    "Hunter": {"regimes": ["bull", "euphoria"], "label": "牛市/狂热", "desc": "在市场上涨中捕捉超额收益，偏好高弹性突破性股票"},
    "Citizen": {"regimes": ["bull", "bear", "range"], "label": "牛市/熊市/震荡", "desc": "根据市场状态灵活调整，综合多因子信号选股"},
    "Explorer": {"regimes": ["range", "euphoria"], "label": "震荡/狂热", "desc": "尝试新因子组合和事件驱动策略"},
}
REGIME_ZH = {"bull": "牛市", "bear": "熊市", "range": "震荡", "volatile": "高波动", "euphoria": "狂热", "panic": "恐慌"}

# 因子组语义
FACTOR_SEMANTICS = {
    "DMI": {
        "name": "趋向指标",
        "desc": "衡量趋势方向和强度",
        "factors": "pdi(上升)、mdi(下降)、adx(趋势强度)",
    },
    "DXQR": {
        "name": "多空强弱",
        "desc": "量化多空力量对比",
        "factors": "qd(强多)、sd(强空)、zd(涨跌)",
    },
    "ZLCC": {
        "name": "主力持仓",
        "desc": "追踪主力资金流向",
        "factors": "zl1/zl2/zl3/zl6/zl12为不同周期主力线",
    },
    "RSI": {
        "name": "相对强弱",
        "desc": "衡量超买超卖状态",
        "factors": "rsi1/rsi2/rsi3为不同周期",
    },
    "KDJ": {
        "name": "随机指标",
        "desc": "捕捉短期买卖信号",
        "factors": "k(快线)、d(慢线)、j(方向线)",
    },
    "CCI": {
        "name": "商品通道",
        "desc": "衡量价格偏离统计平均的程度",
        "factors": "cci",
    },
    "ADTM": {
        "name": "动态动量",
        "desc": "衡量价格变化的加速度",
        "factors": "adtm",
    },
    "VOL": {
        "name": "成交量",
        "desc": "量价关系分析",
        "factors": "vol(量)、mavol5/mavol35(均量)",
    },
    "BOLL": {
        "name": "布林带",
        "desc": "衡量价格波动区间",
        "factors": "ub(上轨)、lb(下轨)、mb(中轨)、band_width(带宽)、bb(位置)",
    },
    "MACD": {
        "name": "指数平滑异同",
        "desc": "趋势跟踪指标",
        "factors": "dif(差离值)、dea(信号线)、macd(柱状)",
    },
}

# ===== 加载数据 =====
species_df = load_species_registry()
genome_df = load_genome_registry()
pred_log_df = load_prediction_log()
alloc_df = load_allocation_history()

if species_df.is_empty():
    st.warning("暂无物种数据，请先运行 `th civilization v2-species discover`")
    st.stop()

# ===== 概览指标 =====
st.title("🧬 物种生态")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("物种总数", f"{species_df.height}")
with col2:
    active_count = species_df.filter(pl.col("active") == True).height if "active" in species_df.columns else 0
    st.metric("活跃物种", f"{active_count}")
with col3:
    strategy_types = species_df["strategy_type"].unique().to_list() if "strategy_type" in species_df.columns else []
    st.metric("策略类型", f"{len(strategy_types)}")
with col4:
    st.metric("预测记录", f"{pred_log_df.height}")

st.divider()

# ===== 构建物种→预测日志映射 =====
species_pred_map = {}  # species_id -> [(date, weight, niche_signature), ...]
if not pred_log_df.is_empty() and "species_weights" in pred_log_df.columns:
    for row in pred_log_df.iter_rows(named=True):
        date_val = str(row.get("date", ""))
        niche_sig = row.get("niche_signature", "")
        sw_str = row.get("species_weights", "{}")
        try:
            sw = json.loads(sw_str) if isinstance(sw_str, str) else sw_str
        except (json.JSONDecodeError, TypeError):
            sw = {}
        for sid, weight in sw.items():
            if sid not in species_pred_map:
                species_pred_map[sid] = []
            species_pred_map[sid].append({
                "date": date_val,
                "weight": weight,
                "niche_signature": niche_sig,
            })

# ===== 辅助函数：提取成员数 =====
def _extract_member_count(desc):
    if not desc:
        return 0
    m = re.search(r"with (\d+) members", desc)
    return int(m.group(1)) if m else 0

# ===== 渲染每个活跃物种的详细卡片 =====
active_species = species_df.filter(pl.col("active") == True) if "active" in species_df.columns else species_df

for idx, row in enumerate(active_species.iter_rows(named=True)):
    sid = row.get("species_id", "")
    sname = row.get("species_name", "")
    stype = row.get("strategy_type", "")
    type_label = STRATEGY_TYPE_LABELS.get(stype, stype)
    type_color = STRATEGY_TYPE_COLORS.get(stype, "#94a3b8")
    type_emoji = STRATEGY_TYPE_EMOJI.get(stype, "🔬")

    # 卡片容器
    with st.container():
        st.markdown(
            f'<div style="background:linear-gradient(135deg,{type_color}22,{type_color}08);'
            f'border:1px solid {type_color}44;border-radius:12px;padding:20px;margin-bottom:8px;">',
            unsafe_allow_html=True,
        )

        # 标题行
        header_col1, header_col2, header_col3 = st.columns([3, 2, 1])
        with header_col1:
            st.markdown(f"### {type_emoji} {sid} — {sname}")
        with header_col2:
            st.markdown(
                f"**策略类型**: <span style='color:{type_color};font-weight:700;font-size:1.1em;'>{type_label}</span>",
                unsafe_allow_html=True,
            )
        with header_col3:
            is_active = row.get("active", False)
            active_label = "🟢 活跃" if is_active else "🔴 休眠"
            st.markdown(f"**状态**: {active_label}")

        # 语义标签 + 语义描述
        semantic_label = row.get("semantic_label", "")
        sem_desc = row.get("semantic_description", "")
        if semantic_label:
            st.markdown(f"**语义标签**: `{semantic_label}`")
        if sem_desc:
            translated = re.sub(
                r"Species (SP_\d+) with (\d+) members",
                r"\1 物种，包含\2个成员",
                sem_desc,
            )
            st.markdown(f"**语义描述**: {translated}")

        # 成员数 + 出生日期
        member_count = _extract_member_count(sem_desc)
        birth = row.get("birth_date", "")
        m1, m2 = st.columns(2)
        with m1:
            st.metric("成员数", f"{member_count}")
        with m2:
            st.metric("出生日期", f"{birth}")

        # 因子偏好
        st.markdown("---")
        factor_info = STRATEGY_FACTOR_MAP.get(stype, {"groups": [], "label": "未知"})
        factor_groups = factor_info["groups"]
        factor_label = factor_info["label"]

        st.markdown(f"**因子偏好** — {factor_label}")
        factor_desc = factor_info.get("desc", "")
        if factor_desc:
            st.caption(f"策略特征: {factor_desc}")
        factor_cols = st.columns(len(factor_groups) if factor_groups else 1)
        for fi, fg in enumerate(factor_groups):
            with factor_cols[fi]:
                sem = FACTOR_SEMANTICS.get(fg, {})
                fname = sem.get("name", fg)
                fdesc = sem.get("desc", "")
                ffactors = sem.get("factors", "")
                st.markdown(
                    f"**{fg}** ({fname})\n\n"
                    f"{fdesc}\n\n"
                    f"`{ffactors}`"
                )

        # Regime亲和性
        st.markdown("---")
        affinity = REGIME_AFFINITY.get(stype, {})
        if affinity:
            regime_labels = "、".join([REGIME_ZH.get(r, r) for r in affinity.get("regimes", [])])
            regime_desc = affinity.get("desc", "")
            st.markdown(
                f"**Regime亲和性**: <span style='color:{type_color};font-weight:600;'>{affinity.get('label', '')}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"适用市场: {regime_labels} — {regime_desc}")

        # 预测参与
        pred_entries = species_pred_map.get(sid, [])
        avg_weight = 0
        n_pred_days = 0
        if pred_entries:
            avg_weight = sum(p["weight"] for p in pred_entries) / len(pred_entries)
            n_pred_days = len(pred_entries)

        st.markdown("---")
        pm1, pm2 = st.columns(2)
        with pm1:
            st.metric("预测参与天数", f"{n_pred_days}")
        with pm2:
            st.metric("平均预测权重", f"{avg_weight:.3f}")

        # 生态位归属
        if pred_entries:
            st.markdown("---")
            st.markdown("**生态位归属**（最近10条）")
            pred_entries_sorted = sorted(pred_entries, key=lambda x: x["date"], reverse=True)[:10]
            niche_rows = []
            for pe in pred_entries_sorted:
                niche_rows.append({
                    "日期": pe["date"],
                    "权重": f"{pe['weight']:.4f}",
                    "生态位签名": pe["niche_signature"],
                })
            if niche_rows:
                niche_table = pl.DataFrame(niche_rows)
                st.dataframe(niche_table, hide_index=True, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # 卡片间距
    if idx < active_species.height - 1:
        st.write("")

# ===== 底部汇总表 =====
st.divider()
st.subheader("物种汇总")

summary_rows = []
for row in species_df.iter_rows(named=True):
    sid = row.get("species_id", "")
    stype = row.get("strategy_type", "")
    type_label = STRATEGY_TYPE_LABELS.get(stype, stype)
    is_active = row.get("active", False)
    sem_desc = row.get("semantic_description", "")
    member_count = _extract_member_count(sem_desc)

    pred_entries = species_pred_map.get(sid, [])
    avg_weight = sum(p["weight"] for p in pred_entries) / len(pred_entries) if pred_entries else 0
    n_pred_days = len(pred_entries)

    summary_rows.append({
        "物种ID": sid,
        "策略类型": type_label,
        "成员数": member_count,
        "预测天数": n_pred_days,
        "平均权重": round(avg_weight, 4),
        "活跃": "是" if is_active else "否",
    })

if summary_rows:
    summary_df = pl.DataFrame(summary_rows)
    st.dataframe(summary_df, hide_index=True, use_container_width=True)
