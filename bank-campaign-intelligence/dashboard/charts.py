"""Plotly figure builders. Every figure is drawn from the real dataset."""
import pandas as pd
import plotly.express as px

from bank_campaign import config
from bank_campaign import dashboard_data as dd
from dashboard import theme


def deposit_distribution(df: pd.DataFrame):
    counts = dd.category_counts(df, config.TARGET_COLUMN)
    fig = px.pie(
        counts, names=config.TARGET_COLUMN, values="count", hole=0.58,
        color=config.TARGET_COLUMN, color_discrete_map=theme.TARGET_COLORS,
    )
    fig.update_traces(
        textinfo="percent+label", textfont_size=13, sort=False,
        hovertemplate="<b>%{label}</b><br>%{value:,} customers (%{percent})<extra></extra>",
        marker=dict(line=dict(color="#FFFFFF", width=2)),
    )
    return theme.style_figure(fig, height=340)


def _horizontal_bar(df: pd.DataFrame, column: str, height: int):
    counts = dd.category_counts(df, column).sort_values("count", ascending=True)
    fig = px.bar(counts, x="count", y=column, orientation="h", custom_data=["percent"])
    fig.update_traces(
        marker_color=theme.NAVY_MID,
        hovertemplate="<b>%{y}</b><br>%{x:,} customers (%{customdata[0]}%)<extra></extra>",
    )
    fig.update_layout(xaxis_title="Customers", yaxis_title=None)
    return theme.style_figure(fig, height=height)


def job_distribution(df: pd.DataFrame):
    return _horizontal_bar(df, "job", height=420)


def education_distribution(df: pd.DataFrame):
    counts = dd.category_counts(df, "education")
    fig = px.bar(counts, x="education", y="count", custom_data=["percent"],
                 color="education", color_discrete_sequence=theme.CATEGORY_PALETTE)
    fig.update_traces(hovertemplate="<b>%{x}</b><br>%{y:,} customers (%{customdata[0]}%)<extra></extra>")
    fig.update_layout(xaxis_title=None, yaxis_title="Customers")
    return theme.style_figure(fig, height=340)


def marital_distribution(df: pd.DataFrame):
    counts = dd.category_counts(df, "marital")
    fig = px.pie(counts, names="marital", values="count", hole=0.58,
                 color_discrete_sequence=[theme.NAVY, theme.BLUE, theme.SKY])
    fig.update_traces(
        textinfo="percent+label", sort=False,
        hovertemplate="<b>%{label}</b><br>%{value:,} customers (%{percent})<extra></extra>",
        marker=dict(line=dict(color="#FFFFFF", width=2)),
    )
    return theme.style_figure(fig, height=340)


def age_distribution(df: pd.DataFrame):
    fig = px.histogram(df, x="age", nbins=30)
    fig.update_traces(marker_color=theme.BLUE, marker_line_color="#FFFFFF", marker_line_width=1,
                      hovertemplate="Age %{x}<br>%{y:,} customers<extra></extra>")
    fig.update_layout(xaxis_title="Age (years)", yaxis_title="Customers", bargap=0.02)
    return theme.style_figure(fig, height=340)


# ------------------------------------------------------------------ Phase 5
def model_comparison_chart(table: pd.DataFrame):
    """Grouped bar chart: one group per metric, one bar per model."""
    long = table.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                 color_discrete_sequence=[theme.SKY, theme.BLUE, theme.NAVY])
    fig.update_traces(hovertemplate="<b>%{fullData.name}</b><br>%{x}: %{y:.4f}<extra></extra>")
    fig.update_layout(xaxis_title=None, yaxis_title="Score (test set)", yaxis_range=[0, 1])
    return theme.style_figure(fig, height=380, legend=True)


def feature_importance_chart(by_feature: pd.DataFrame):
    data = by_feature.sort_values("importance", ascending=True)
    fig = px.bar(data, x="importance", y="original", orientation="h")
    fig.update_traces(marker_color=theme.BLUE,
                      hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>")
    fig.update_layout(xaxis_title="Importance (share of total)", yaxis_title=None)
    return theme.style_figure(fig, height=460)


# ------------------------------------------------------------------ Phase 6
def subscription_rate_chart(rates: pd.DataFrame, feature: str):
    fig = px.bar(rates, x="group", y="rate_pct", custom_data=["customers", "subscribed"])
    fig.update_traces(
        marker_color=theme.BLUE,
        hovertemplate="<b>%{x}</b><br>Subscription rate: %{y:.1f}%<br>"
                      "%{customdata[1]:,} of %{customdata[0]:,} customers<extra></extra>")
    fig.update_layout(xaxis_title=feature.capitalize(), yaxis_title="Subscription rate (%)")
    fig.update_xaxes(type="category")
    return theme.style_figure(fig, height=380)
