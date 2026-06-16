import polars as pl
from typing import List, Callable
from trainer.alpha_templates import AlphaTemplates
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_semantic_generator')


class AlphaSemanticGenerator:
    """
    语义驱动Alpha生成器 - 使用模板生成有意义的Alpha

    核心特性：
    - 基于交易逻辑模板生成Alpha
    - 自动去重
    - 支持自定义模板扩展
    """

    def __init__(self, templates: List[Callable] = None):
        if templates is None:
            self.templates = AlphaTemplates.get_all_templates()
        else:
            self.templates = templates

    def generate(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        使用语义模板生成Alpha

        Args:
            df: 包含事件和因子的DataFrame

        Returns:
            添加了Alpha列的DataFrame
        """
        logger.info("Generating semantic alphas...")

        exprs = []
        existing_cols = set(df.columns)

        for tpl in self.templates:
            try:
                tpl_exprs = tpl(df)
                exprs.extend(tpl_exprs)
            except Exception as e:
                logger.error(f"Failed to apply template: {e}")
                continue

        # 去重：移除已存在的列
        new_exprs = []
        for expr in exprs:
            try:
                name = expr.meta.output_name()
                if name not in existing_cols:
                    new_exprs.append(expr)
            except Exception as e:
                logger.debug(f"Failed to get expr name: {e}")

        logger.info(f"Generated {len(new_exprs)} semantic alphas (after dedup)")

        if new_exprs:
            df = df.with_columns(new_exprs)

        return df

    def add_template(self, template: Callable):
        """添加自定义模板"""
        self.templates.append(template)
        logger.info(f"Added custom template")

    def set_templates(self, templates: List[Callable]):
        """设置模板列表"""
        self.templates = templates
        logger.info(f"Set {len(templates)} templates")

    def get_alpha_list(self, df: pl.DataFrame) -> List[str]:
        """获取生成的Alpha列表"""
        return [c for c in df.columns if c.startswith("a_")]

    def get_template_summary(self) -> str:
        """生成模板摘要"""
        lines = []
        lines.append("=" * 60)
        lines.append("Alpha Semantic Templates")
        lines.append("=" * 60)

        template_names = [
            "Trend Continuation",
            "Mean Reversion",
            "Breakout",
            "Momentum"
        ]

        for i, tpl in enumerate(self.templates):
            name = template_names[i] if i < len(template_names) else f"Custom {i}"
            lines.append(f"  {i+1}. {name}")

        lines.append("=" * 60)

        return "\n".join(lines)
