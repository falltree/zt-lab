import polars as pl
from core.logger import Logger

logger = Logger.get_logger("behavior_semantics", "trainhub")


class BehaviorSemanticsEngine:
    """ACOS 2.1-5 Behavior Semantics Engine.

    Rule-based naming of combo events. Maps event signatures to market
    semantics for interpretability in live trading.
    """

    def __init__(self):
        self._rules = self._build_rules()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign_semantics(self, combo_registry_df: pl.DataFrame) -> pl.DataFrame:
        """Add semantic_label and semantic_description columns to combo registry.

        Parameters
        ----------
        combo_registry_df : pl.DataFrame
            Must contain an ``event_signature`` column (comma-separated event
            states, e.g. ``"RSI_BOUNCE,VOL_SURGE,BOLL_EXPANDING"``).

        Returns
        -------
        pl.DataFrame
            Input frame with two new string columns appended.
        """
        if "event_signature" not in combo_registry_df.columns:
            logger.error("combo_registry_df missing 'event_signature' column")
            raise ValueError("combo_registry_df must contain 'event_signature' column")

        labels = []
        descriptions = []

        for sig in combo_registry_df["event_signature"].to_list():
            label, desc = self.match_rule(sig)
            if label is None:
                label, desc = self.generate_auto_label(sig)
            labels.append(label)
            descriptions.append(desc)

        result = combo_registry_df.with_columns([
            pl.Series("semantic_label", labels),
            pl.Series("semantic_description", descriptions),
        ])

        matched = sum(1 for l in labels if not l.startswith("Combo"))
        logger.info(
            f"Semantics assigned: {matched}/{len(labels)} matched rules, "
            f"{len(labels) - matched} auto-labeled"
        )
        return result

    def match_rule(self, event_signature: str) -> tuple[str, str]:
        """Match a single signature against known rules.

        Returns ``(label, description)`` on match, or ``(None, None)`` if no
        rule matches.
        """
        events = set(e.strip() for e in event_signature.split(","))
        for rule in self._rules:
            if set(rule["pattern"]).issubset(events):
                return rule["label"], rule["description"]
        return None, None

    def get_rules(self) -> list[dict]:
        """Return all semantic rules (ordered by priority)."""
        return list(self._rules)

    def generate_auto_label(self, event_signature: str) -> tuple[str, str]:
        """Auto-generate a descriptive label for unmatched signatures.

        Constructs a label from the component events, e.g.
        ``"RSI_BOUNCE+VOL_SURGE"`` → ``"Combo: RSI_BOUNCE + VOL_SURGE"``.
        """
        events = [e.strip() for e in event_signature.split(",") if e.strip()]
        short = " + ".join(events)
        label = f"Combo: {short}"
        description = f"Unmatched combination of {len(events)} events: {short}"
        return label, description

    # ------------------------------------------------------------------
    # Rule definitions
    # ------------------------------------------------------------------

    @staticmethod
    def _build_rules() -> list[dict]:
        """Build the 23 semantic rules, sorted by descending priority."""

        raw = [
            # priority, pattern, label, description
            (1, ["RSI_BOUNCE", "VOL_SURGE", "BOLL_EXPANDING"],
             "Accumulation Breakout", "吸筹突破"),
            (2, ["ADX_WEAKENING", "VOL_DRY", "BOLL_SQUEEZE"],
             "Volatility Compression", "波动压缩"),
            (3, ["RSI_OVERBOUGHT", "VOL_CLIMAX", "ADTM_EXHAUSTING"],
             "Blow-off Top", "顶部爆发"),
            (4, ["RSI_OVERSOLD", "VOL_DRY"],
             "Selling Exhaustion", "卖盘枯竭"),
            (5, ["ADTM_RECOVERING", "VOL_SURGE"],
             "Momentum Awakening", "动量觉醒"),
            (6, ["MACD_POSITIVE", "RSI_BOUNCE"],
             "Trend Confirmation", "趋势确认"),
            (7, ["BOLL_SQUEEZE", "ADX_RANGING"],
             "Consolidation", "整理蓄势"),
            (8, ["VOL_SURGE", "BOLL_EXPANDING", "KDJ_OVERSOLD"],
             "Panic Reversal", "恐慌反转"),
            (9, ["ADTM_BULLISH", "RSI_NEUTRAL"],
             "Steady Strength", "稳健走强"),
            (10, ["ZLCC_POSITIVE", "VOL_NORMAL"],
             "Quiet Accumulation", "静默吸筹"),
            (11, ["RSI_COLLAPSE", "VOL_DECLINE"],
             "Trend Breakdown", "趋势破位"),
            (12, ["DXQR_RISING", "BOLL_EXPANDING"],
             "Directional Expansion", "方向性扩张"),
            (13, ["KDJ_OVERBOUGHT", "ADTM_EXHAUSTING"],
             "Overextension", "过度延伸"),
            (14, ["CCI_OVERBOUGHT", "VOL_CLIMAX"],
             "Euphoric Peak", "狂热顶峰"),
            (15, ["CCI_OVERSOLD", "VOL_DRY"],
             "Capitulation Bottom", "投降底部"),
            (16, ["MACD_NEGATIVE", "RSI_OVERBOUGHT"],
             "Bearish Divergence", "看跌背离"),
            (17, ["ZLCC_NEGATIVE", "ADTM_BEARISH"],
             "Deep Weakness", "深度弱势"),
            (18, ["VOL_SURGE", "ADTM_RECOVERING", "RSI_BOUNCE"],
             "V-Shaped Reversal", "V型反转"),
            (19, ["BOLL_WIDE", "VOL_DECLINE"],
             "Volatility Contraction", "波动收缩"),
            (20, ["DXQR_FALLING", "ADTM_EXHAUSTING"],
             "Momentum Collapse", "动量崩溃"),
            (21, ["KDJ_OVERSOLD", "CCI_OVERSOLD"],
             "Double Oversold", "双重超卖"),
            (22, ["ZLCC_POSITIVE", "ADTM_BULLISH", "MACD_POSITIVE"],
             "Full Alignment", "全面共振"),
            (23, ["BOLL_NORMALIZING", "VOL_NORMAL"],
             "Mean Reversion", "均值回归"),
        ]

        rules = []
        for priority, pattern, label, description in raw:
            rules.append({
                "name": label.lower().replace(" ", "_"),
                "pattern": pattern,
                "label": label,
                "description": f"{label} / {description}",
                "priority": priority,
            })

        # Sort by priority ascending (lower number = higher priority)
        rules.sort(key=lambda r: r["priority"])
        return rules
