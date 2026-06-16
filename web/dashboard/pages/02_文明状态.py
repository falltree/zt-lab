"""文明状态 - ACOS 文明总览"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import re
from collections import Counter

import streamlit as st
import polars as pl

from components.data_loader import (
    load_species_registry, load_genome_registry, load_embryo_pool,
    load_niche_registry, load_allocation_history, load_prediction_log,
    load_system_state, load_reality_slice_library,
)
from components.charts import allocation_timeline
from components.theme import apply_dark_theme

st.set_page_config(page_title="文明状态", page_icon="🏛️", layout="wide")
apply_dark_theme()

st.title("🏛️ 文明状态总览")

# ===== 翻译映射 =====
GENOME_TYPE_LABELS = {
    "primitive": "原始因子",
    "derived": "衍生因子",
    "event": "事件",
    "combo_event": "组合事件",
    "single_event": "单事件",
}

SEMANTIC_LABEL_MAP = {
    "Volatility Compression": "波动率压缩",
    "Bearish Momentum": "看跌动量",
    "Smart Money Bearish": "主力看空",
    "Momentum Bounce": "动量反弹",
    "Oversold Bounce": "超卖反弹",
    "Trend Recovery": "趋势恢复",
    "Bullish Momentum": "看涨动量",
    "Smart Money Bullish": "主力看多",
    "Breakout": "突破",
    "Squeeze": "挤压",
    "Recovering": "恢复中",
    "Bearish": "看跌",
    "Bullish": "看涨",
    "Oversold": "超卖",
    "Overbought": "超买",
    "Normal": "正常",
    "Aligned Down": "同步下行",
    "Aligned Up": "同步上行",
    "Bounce": "反弹",
    "Ranging": "震荡",
}

SPECIES_TYPE_LABELS = {
    "Guardian": "守护者-反转防守",
    "Hunter": "猎手-动量突破",
    "Citizen": "公民-量价共振",
    "Explorer": "探索者",
    "Balanced": "均衡",
}

SPECIES_TYPE_COLORS = {
    "Guardian": "#10b981",
    "Hunter": "#ef4444",
    "Citizen": "#60a5fa",
    "Explorer": "#f59e0b",
    "Balanced": "#a78bfa",
}

NICHE_REGIME_MAP = {
    "range": "震荡",
    "bear": "熊市",
    "bull": "牛市",
    "volatile": "高波动",
    "euphoria": "狂热",
    "panic": "恐慌",
}

NICHE_DOMINANCE_MAP = {
    "single_dominant": "单优势",
    "dual_dominant": "双优势",
    "mixed": "混合",
}

NICHE_STYLE_MAP = {
    "growth": "成长",
    "microcap": "微盘",
    "neutral": "中性",
    "value": "价值",
}


def translate_semantic(text):
    """翻译语义标签/描述"""
    if not text or not isinstance(text, str):
        return text
    return SEMANTIC_LABEL_MAP.get(text, text)


def translate_niche_signature(sig):
    """翻译生态位签名为中文，格式如 'range|single_dominant|growth'"""
    if not sig or not isinstance(sig, str):
        return sig
    parts = sig.split("|")
    translated = []
    for p in parts:
        p = p.strip()
        if p in NICHE_REGIME_MAP:
            translated.append(NICHE_REGIME_MAP[p])
        elif p in NICHE_DOMINANCE_MAP:
            translated.append(NICHE_DOMINANCE_MAP[p])
        elif p in NICHE_STYLE_MAP:
            translated.append(NICHE_STYLE_MAP[p])
        else:
            translated.append(p)
    return " | ".join(translated)


# ===== 加载数据 =====
species_df = load_species_registry()
genome_df = load_genome_registry()
embryo_df = load_embryo_pool()
niche_df = load_niche_registry()
alloc_df = load_allocation_history()
pred_log = load_prediction_log()
state = load_system_state()
reality_lib = load_reality_slice_library()

# ===== 文明概览 =====
st.subheader("文明概览")
col1, col2, col3, col4, col5, col6 = st.columns(6)
with col1:
    st.metric("基因组数", f"{genome_df.height}")
with col2:
    active_genes = 0
    if not genome_df.is_empty() and "status" in genome_df.columns:
        active_genes = genome_df.filter(pl.col("status") == "active").height
    elif not genome_df.is_empty():
        active_genes = genome_df.height
    st.metric("活跃基因数", f"{active_genes}")
with col3:
    st.metric("物种数", f"{species_df.height}")
with col4:
    active_species = 0
    if not species_df.is_empty() and "active" in species_df.columns:
        active_species = species_df.filter(pl.col("active") == True).height
    st.metric("活跃物种数", f"{active_species}")
with col5:
    n_pred = pred_log.height if not pred_log.is_empty() else 0
    st.metric("预测天数", f"{n_pred}")
with col6:
    market_regime = "未知"
    if not pred_log.is_empty() and "market_regime" in pred_log.columns:
        latest_regime = pred_log.sort("date", descending=True).head(1)
        if not latest_regime.is_empty():
            raw_regime = str(latest_regime["market_regime"][0])
            regime_map = {
                "bull": "牛市", "bear": "熊市", "range": "震荡",
                "volatile": "高波动", "euphoria": "狂热", "panic": "恐慌",
            }
            market_regime = regime_map.get(raw_regime, raw_regime)
    st.metric("市场状态", market_regime)

st.divider()

# ===== 基因池 Top10 =====
st.subheader("基因池 Top10")
if not genome_df.is_empty():
    score_col = "fitness_score" if "fitness_score" in genome_df.columns else "performance_score"
    type_col = "genome_type" if "genome_type" in genome_df.columns else "factor_type"

    if score_col in genome_df.columns:
        top_genomes = genome_df.sort(score_col, descending=True).head(10)

        # 构建展示列
        display_cols = [c for c in [
            "genome_id", "source_factor", type_col, "expression",
            score_col, "semantic_label", "semantic_description",
        ] if c in top_genomes.columns]

        show_df = top_genomes.select(display_cols)

        # 翻译列名和内容
        rename_map = {}
        if "genome_id" in show_df.columns:
            rename_map["genome_id"] = "基因ID"
        if "source_factor" in show_df.columns:
            rename_map["source_factor"] = "来源因子"
        if type_col in show_df.columns:
            rename_map[type_col] = "基因类型"
        if "expression" in show_df.columns:
            rename_map["expression"] = "表达式"
        if score_col in show_df.columns:
            rename_map[score_col] = "适应度"
        if "semantic_label" in show_df.columns:
            rename_map["semantic_label"] = "语义标签"
        if "semantic_description" in show_df.columns:
            rename_map["semantic_description"] = "语义描述"

        show_df = show_df.rename(rename_map)

        # 翻译基因类型
        if "基因类型" in show_df.columns:
            show_df = show_df.with_columns(
                pl.col("基因类型").map_elements(
                    lambda x: GENOME_TYPE_LABELS.get(x, x) if x else x,
                    return_dtype=pl.Utf8,
                )
            )

        # 翻译语义标签和描述
        if "语义标签" in show_df.columns:
            show_df = show_df.with_columns(
                pl.col("语义标签").map_elements(
                    translate_semantic, return_dtype=pl.Utf8,
                )
            )
        if "语义描述" in show_df.columns:
            show_df = show_df.with_columns(
                pl.col("语义描述").map_elements(
                    translate_semantic, return_dtype=pl.Utf8,
                )
            )

        st.dataframe(show_df, hide_index=True, use_container_width=True)
    else:
        st.info("基因组数据中无适应度列")
else:
    st.info("基因池为空，请运行 `th civilization v2-genome build`")

st.divider()

# ===== 物种状态 =====
st.subheader("物种状态")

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
        active = row.get("active", False)
        birth_date = row.get("birth_date", "")
        semantic_label = row.get("semantic_label", "")
        semantic_desc = row.get("semantic_description", "")

        type_label = SPECIES_TYPE_LABELS.get(stype, stype)
        type_color = SPECIES_TYPE_COLORS.get(stype, "#94a3b8")
        status_icon = "🟢" if active else "🔴"

        with st.expander(f"{status_icon} {sid} — {sname}（{type_label}）", expanded=False):
            # 基本信息
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("物种ID", sid)
            with c2:
                st.metric("策略类型", type_label)
            with c3:
                st.metric("是否活跃", "是" if active else "否")

            # 成员数 + 语义标签
            member_count = 0
            if semantic_desc:
                m_match = re.search(r"with (\d+) members", semantic_desc)
                if m_match:
                    member_count = int(m_match.group(1))

            mc1, mc2 = st.columns(2)
            with mc1:
                st.metric("成员数", f"{member_count}")
            with mc2:
                st.metric("语义标签", semantic_label if semantic_label else "-")

            # 因子偏好
            factor_info = STRATEGY_FACTOR_MAP.get(stype, {"groups": [], "label": "未知"})
            factor_groups = factor_info["groups"]
            factor_label = factor_info["label"]
            factor_desc = factor_info.get("desc", "")
            factor_names = "、".join([f"{fg}({FACTOR_ZH.get(fg, fg)})" for fg in factor_groups])
            desc_text = f"（{factor_desc}）" if factor_desc else ""
            st.markdown(f"**因子偏好** — {factor_label}{desc_text}: {factor_names}")

            # Regime亲和性
            affinity = REGIME_AFFINITY.get(stype, {})
            if affinity:
                regime_labels = "、".join([REGIME_ZH.get(r, r) for r in affinity.get("regimes", [])])
                st.markdown(f"**Regime亲和性**: {affinity.get('label', '')} — {affinity.get('desc', '')}")

            # 预测参与
            pred_weights = species_pred_map.get(sid, [])
            avg_weight = sum(pred_weights) / len(pred_weights) if pred_weights else 0
            n_pred_days = len(pred_weights)
            pc1, pc2 = st.columns(2)
            with pc1:
                st.metric("预测参与天数", f"{n_pred_days}")
            with pc2:
                st.metric("平均预测权重", f"{avg_weight:.3f}")

            # 出生日期
            if birth_date:
                st.metric("出生日期", str(birth_date))
else:
    st.info("物种为空，请运行 `th civilization v2-species discover`")

st.divider()

# ===== 生态位概况 =====
st.subheader("生态位概况")

# 从 prediction_log 解析 niche_signature
if not pred_log.is_empty() and "niche_signature" in pred_log.columns:
    # 获取最新的生态位签名
    sorted_log = pred_log.sort("date", descending=True)
    latest_sig = str(sorted_log["niche_signature"][0]) if not sorted_log.is_empty() else ""
    latest_date = str(sorted_log["date"][0]) if not sorted_log.is_empty() else ""

    if latest_sig:
        translated_latest = translate_niche_signature(latest_sig)
        st.markdown(f"**最新生态位**（{latest_date}）：:blue[{translated_latest}]")

    # 统计生态位签名出现次数
    sig_counts = Counter()
    for sig in pred_log["niche_signature"].drop_nulls().to_list():
        sig_str = str(sig)
        if sig_str:
            sig_counts[sig_str] += 1

    if sig_counts:
        # 构建表格数据
        niche_rows = []
        for sig, count in sig_counts.most_common(20):
            translated = translate_niche_signature(sig)
            niche_rows.append({
                "生态位签名": translated,
                "原始签名": sig,
                "出现次数": count,
            })
        niche_table = pl.DataFrame(niche_rows)
        st.dataframe(niche_table, hide_index=True, use_container_width=True)
elif not niche_df.is_empty():
    # 回退到 niche_registry
    if "niche_signature" in niche_df.columns:
        sig_counts = niche_df.group_by("niche_signature").len().sort("len", descending=True)
        display_cols = [c for c in ["niche_signature", "len"] if c in sig_counts.columns]
        show_df = sig_counts.select(display_cols).rename({
            "niche_signature": "生态位签名",
            "len": "数量",
        })
        # 翻译签名
        if "生态位签名" in show_df.columns:
            show_df = show_df.with_columns(
                pl.col("生态位签名").map_elements(
                    translate_niche_signature, return_dtype=pl.Utf8,
                )
            )
        st.dataframe(show_df, hide_index=True, use_container_width=True)
    else:
        st.info("生态位数据中无签名信息")
else:
    st.info("生态位为空，请运行 `th civilization v2-niche discover`")

st.divider()

# ===== 策略分配时间线 =====
st.subheader("策略分配时间线")
if not alloc_df.is_empty():
    fig = allocation_timeline(alloc_df)

    # 翻译图例
    legend_map = {
        "Guardian": "守护者-反转防守",
        "Hunter": "猎手-动量突破",
        "Citizen": "公民-量价共振",
        "Explorer": "探索者",
    }
    for trace in fig.data:
        if trace.name in legend_map:
            trace.name = legend_map[trace.name]

    st.plotly_chart(fig, use_container_width=True)

    # 最新分配详情
    latest = alloc_df.sort("date", descending=True).head(1)
    if not latest.is_empty():
        row = {col: latest[col][0] for col in latest.columns}
        niche_sig = row.get("niche_signature", "")
        translated_niche = translate_niche_signature(niche_sig) if niche_sig else ""
        confidence = row.get("confidence", 0)
        st.write(f"**最新调度**（{row.get('date', '')}）：生态位={translated_niche}，置信度={confidence:.3f}" if confidence else f"**最新调度**（{row.get('date', '')}）：生态位={translated_niche}")

        # 策略分配
        alloc = row.get("strategy_allocation", "{}")
        if isinstance(alloc, str):
            alloc = json.loads(alloc)
        if alloc:
            alloc_display = {}
            for k, v in alloc.items():
                label = SPECIES_TYPE_LABELS.get(k, k)
                alloc_display[label] = f"{v:.2%}"
            st.write("策略权重:", alloc_display)
else:
    st.info("暂无调度历史")
