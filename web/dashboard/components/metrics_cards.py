"""metrics_cards - 指标卡片标签映射"""

# 市场状态标签
REGIME_LABELS = {
    # Behavioral Regime
    "risk_on": "风险偏好",
    "risk_off": "风险规避",
    "neutral": "中性",
    "volatile": "高波动",
    "crisis": "危机",
    # Legacy Regime
    "bull": "牛市",
    "bear": "熊市",
    "range": "震荡",
    "euphoria": "狂热",
    "panic": "恐慌",
    "sideways": "横盘",
    "unknown": "未知",
}

# 风险偏好标签
RISK_LABELS = {
    "risk_on": "风险偏好",
    "neutral": "中性",
    "risk_off": "风险规避",
    "unknown": "未知",
}

# 策略标签
STRATEGY_LABELS = {
    "aggressive": "进攻",
    "defensive": "防御",
    "stable": "稳健",
    "balanced": "均衡",
}

# 物种策略类型标签
SPECIES_TYPE_LABELS = {
    "Guardian": "守护者-反转防守",
    "Hunter": "猎手-动量突破",
    "Citizen": "公民-量价共振",
    "Explorer": "探索者",
    "Balanced": "均衡",
    # ACOS 2.1 物种
    "SP_HUNTER": "猎手因子-动量突破",
    "SP_BREAKOUT": "突破先锋-事件驱动",
    "SP_REVERSAL": "反转猎手-超卖反弹",
    "SP_CITIZEN": "量价公民-量价共振",
}

# 物种策略类型颜色
SPECIES_TYPE_COLORS = {
    "Guardian": "#10b981",
    "Hunter": "#ef4444",
    "Citizen": "#60a5fa",
    "Explorer": "#f59e0b",
    "Balanced": "#a78bfa",
    # ACOS 2.1 物种
    "SP_HUNTER": "#ef4444",
    "SP_BREAKOUT": "#f59e0b",
    "SP_REVERSAL": "#10b981",
    "SP_CITIZEN": "#60a5fa",
}

# 基因组类型标签
GENOME_TYPE_LABELS = {
    "primitive": "原始因子",
    "single_event": "单事件",
    "combo_event": "组合事件",
}

# 生态位Regime颜色
NICHE_REGIME_COLORS = {
    # Behavioral Regime
    "Risk_on": "#10b981", "Risk_off": "#ef4444", "Neutral": "#60a5fa",
    "Volatile": "#8b5cf6", "Crisis": "#f97316",
    # Legacy Regime
    "Bull": "#10b981", "Bear": "#ef4444", "Range": "#60a5fa",
    "Euphoria": "#f59e0b", "Panic": "#f97316",
}
