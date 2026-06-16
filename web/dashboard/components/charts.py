"""charts - Plotly图表生成器"""
import plotly.graph_objects as go
import polars as pl


def ic_bar_chart(df: pl.DataFrame, ic_col: str = "avg_ic") -> go.Figure:
    """IC柱状图"""
    if df.is_empty() or ic_col not in df.columns:
        return go.Figure()

    ids = df["species_id"].to_list() if "species_id" in df.columns else [str(i) for i in range(df.height)]
    ics = df[ic_col].fill_null(0).to_list()

    colors = ["#10b981" if ic > 0 else "#ef4444" for ic in ics]

    fig = go.Figure(go.Bar(
        x=ids,
        y=ics,
        marker_color=colors,
    ))
    fig.update_layout(
        title="平均IC",
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=20, t=40, b=40),
        xaxis_title="物种",
        yaxis_title="IC",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
    )
    return fig


def icir_bar_chart(df: pl.DataFrame, icir_col: str = "icir") -> go.Figure:
    """ICIR柱状图"""
    if df.is_empty() or icir_col not in df.columns:
        return go.Figure()

    ids = df["species_id"].to_list() if "species_id" in df.columns else [str(i) for i in range(df.height)]
    icirs = df[icir_col].fill_null(0).to_list()

    colors = ["#3b82f6" if ir > 0 else "#f97316" for ir in icirs]

    fig = go.Figure(go.Bar(
        x=ids,
        y=icirs,
        marker_color=colors,
    ))
    fig.update_layout(
        title="ICIR",
        template="plotly_dark",
        height=350,
        margin=dict(l=40, r=20, t=40, b=40),
        xaxis_title="物种",
        yaxis_title="ICIR",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
    )
    return fig


def species_radar_chart(species_dict: dict) -> go.Figure:
    """物种雷达图"""
    categories = ["生存", "表现", "现实", "多样性"]
    values = [
        float(species_dict.get("survival_score", 0) or 0),
        float(species_dict.get("performance_score", 0) or 0),
        float(species_dict.get("reality_score", 0) or 0),
        0.5,  # diversity placeholder
    ]

    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        fillcolor="rgba(96, 165, 250, 0.3)",
        line=dict(color="#60a5fa", width=2),
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
            bgcolor="#1e293b",
        ),
        template="plotly_dark",
        height=350,
        showlegend=False,
        paper_bgcolor="#0f172a",
    )
    return fig


def genome_type_pie(df: pl.DataFrame) -> go.Figure:
    """基因组类型饼图"""
    if df.is_empty():
        return go.Figure()

    type_col = "genome_type" if "genome_type" in df.columns else "factor_type"
    if type_col not in df.columns:
        return go.Figure()

    counts = df.group_by(type_col).len().sort("len", descending=True)

    fig = go.Figure(go.Pie(
        labels=counts[type_col].to_list(),
        values=counts["len"].to_list(),
        hole=0.4,
        marker_colors=["#60a5fa", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899"],
    ))
    fig.update_layout(
        title="基因组类型分布",
        template="plotly_dark",
        height=350,
        paper_bgcolor="#0f172a",
    )
    return fig


def niche_heatmap(niche_df: pl.DataFrame) -> go.Figure:
    """生态位热力图 (Regime × Theme)"""
    if niche_df.is_empty():
        return go.Figure()

    if "regime" not in niche_df.columns or "theme" not in niche_df.columns:
        return go.Figure()

    # 构建pivot
    pivot = niche_df.group_by(["regime", "theme"]).agg(
        pl.col("n_species").sum().alias("total_species")
    )

    regimes = sorted(pivot["regime"].unique().to_list())
    themes = sorted(pivot["theme"].unique().to_list())

    z = [[0] * len(themes) for _ in regimes]
    for row in pivot.iter_rows(named=True):
        ri = regimes.index(row["regime"]) if row["regime"] in regimes else -1
        ti = themes.index(row["theme"]) if row["theme"] in themes else -1
        if ri >= 0 and ti >= 0:
            z[ri][ti] = row["total_species"]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=themes,
        y=regimes,
        colorscale="Blues",
        text=z,
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title="生态位热力图 (Regime × Theme)",
        template="plotly_dark",
        height=400,
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
    )
    return fig


def allocation_timeline(alloc_df: pl.DataFrame) -> go.Figure:
    """策略分配时间线"""
    if alloc_df.is_empty():
        return go.Figure()

    import json

    dates = alloc_df["date"].to_list()
    strategies = ["Citizen", "Guardian", "Hunter", "Explorer"]

    data = {s: [] for s in strategies}
    for row in alloc_df.iter_rows(named=True):
        alloc = row.get("strategy_allocation", "{}")
        if isinstance(alloc, str):
            alloc = json.loads(alloc)
        for s in strategies:
            data[s].append(alloc.get(s, 0))

    fig = go.Figure()
    colors = {"Citizen": "#60a5fa", "Guardian": "#10b981", "Hunter": "#ef4444", "Explorer": "#f59e0b"}
    for s in strategies:
        if any(v > 0 for v in data[s]):
            fig.add_trace(go.Scatter(
                x=dates, y=data[s], name=s,
                mode="lines+markers",
                line=dict(color=colors.get(s, "#94a3b8"), width=2),
            ))

    fig.update_layout(
        title="策略分配时间线",
        template="plotly_dark",
        height=350,
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        yaxis_title="权重",
        xaxis_title="日期",
    )
    return fig
