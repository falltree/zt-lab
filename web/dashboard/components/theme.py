"""theme - Streamlit暗色主题配置"""
import streamlit as st


def apply_dark_theme():
    """应用暗色主题样式"""
    st.markdown("""
    <style>
    /* 全局暗色 */
    .stApp {
        background-color: #0f172a;
        color: #e2e8f0;
    }
    /* 侧边栏 */
    [data-testid="stSidebar"] {
        background-color: #1e293b;
    }
    /* 标题 */
    h1, h2, h3 {
        color: #f1f5f9 !important;
    }
    /* 指标卡片 */
    [data-testid="stMetricValue"] {
        color: #60a5fa;
        font-size: 1.8rem;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }
    /* 数据框 */
    .stDataFrame {
        background-color: #1e293b;
    }
    /* 按钮 */
    .stButton button {
        background-color: #334155;
        color: #e2e8f0;
        border: 1px solid #475569;
    }
    .stButton button:hover {
        background-color: #475569;
        border-color: #60a5fa;
    }
    /* 选择框 */
    .stSelectbox label {
        color: #cbd5e1;
    }
    /* 分隔线 */
    hr {
        border-color: #334155;
    }
    /* 信息框 */
    .stAlert {
        background-color: #1e293b;
    }
    /* Tab */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b;
        color: #94a3b8;
        border-radius: 6px 6px 0 0;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #334155;
        color: #60a5fa;
    }
    </style>
    """, unsafe_allow_html=True)
