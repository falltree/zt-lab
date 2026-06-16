import polars as pl
from typing import Dict, Callable, Optional
from utils.logger import AlphaLogger

logger = AlphaLogger('event_registry')


class EventRegistry:
    """
    事件注册系统 - 支持自定义事件 + 自动注册

    核心功能：
    - 动态注册事件表达式
    - 批量构建事件列
    - 支持事件依赖关系
    """

    def __init__(self):
        self.events: Dict[str, pl.Expr] = {}
        self.event_groups: Dict[str, list] = {}

    def register(self, name: str, expr: pl.Expr, group: Optional[str] = None):
        """
        注册事件

        Args:
            name: 事件名称（建议以ev_开头）
            expr: Polars表达式
            group: 事件分组（如 'trend', 'reversion', 'breakout'）
        """
        if name in self.events:
            logger.warning(f"Event {name} already exists, overwriting")

        self.events[name] = expr

        if group:
            if group not in self.event_groups:
                self.event_groups[group] = []
            self.event_groups[group].append(name)

        logger.info(f"Registered event: {name}")

    def register_group(self, group_name: str, events: Dict[str, pl.Expr]):
        """
        批量注册事件组

        Args:
            group_name: 组名
            events: 事件字典 {name: expr}
        """
        for name, expr in events.items():
            self.register(name, expr, group=group_name)

    def build(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        根据注册的事件构建DataFrame

        Args:
            df: 输入DataFrame

        Returns:
            添加了所有事件列的DataFrame
        """
        logger.info(f"Building {len(self.events)} events...")

        new_exprs = []
        existing_cols = set(df.columns)

        for name, expr in self.events.items():
            if name not in existing_cols:
                new_exprs.append(expr.alias(name))
            else:
                logger.debug(f"Column {name} already exists, skipping")

        if new_exprs:
            df = df.with_columns(new_exprs)

        logger.info(f"Built {len(new_exprs)} new events")
        return df

    def get_event_list(self) -> list:
        """获取所有事件名称"""
        return list(self.events.keys())

    def get_group_events(self, group_name: str) -> list:
        """获取指定组的事件"""
        return self.event_groups.get(group_name, [])

    def get_event_groups(self) -> list:
        """获取所有事件组"""
        return list(self.event_groups.keys())

    def clear(self):
        """清空所有注册的事件"""
        self.events = {}
        self.event_groups = {}
        logger.info("Event registry cleared")

    def validate_events(self, df: pl.DataFrame) -> list:
        """
        验证事件所需的列是否存在

        Args:
            df: 数据

        Returns:
            缺失的列名列表
        """
        required_cols = set()

        for name, expr in self.events.items():
            col_deps = self._extract_column_dependencies(expr)
            required_cols.update(col_deps)

        available_cols = set(df.columns)
        missing_cols = required_cols - available_cols

        if missing_cols:
            logger.warning(f"Missing columns for events: {missing_cols}")

        return list(missing_cols)

    def _extract_column_dependencies(self, expr: pl.Expr) -> set:
        """提取表达式依赖的列"""
        deps = set()
        try:
            # 简单提取列名
            expr_str = str(expr)
            import re
            matches = re.findall(r"pl\.col\(['\"]([^'\"]+)['\"]\)", expr_str)
            deps.update(matches)
        except Exception as e:
            logger.debug(f"Failed to extract dependencies: {e}")

        return deps

    def __len__(self):
        return len(self.events)

    def __repr__(self):
        return f"EventRegistry({len(self.events)} events)"
