"""col_sort_component — 自建拖拽排序 Streamlit 组件注册模块

必须放在独立模块中 declare_component (Streamlit 页面脚本的帧没有关联模块对象,
在页面内直接调用会抛 RuntimeError: module is None)。

前端实现: 同目录 col_sort/index.html (零依赖, 原生 HTML5 drag & drop,
直接实现 streamlit 组件通信协议: streamlit:render / setComponentReady /
setFrameHeight / setComponentValue)。

用法:
    from components.col_sort_component import col_sort as _col_sort
    new_order = _col_sort(items=[{"key": k, "label": label} for k in order],
                          default=order, key="col_sort_v0")
    # 返回新顺序的 key 列表 (前端未交互时返回 default)
"""
import os

import streamlit.components.v1 as components

_HERE = os.path.dirname(os.path.abspath(__file__))

col_sort = components.declare_component(
    "pa_col_sort_v12",
    path=os.path.join(_HERE, "col_sort"),
)
