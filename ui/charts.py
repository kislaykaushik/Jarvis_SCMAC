"""Altair chart helpers (theme-aware, presentation-ready)."""
import altair as alt
import pandas as pd
import streamlit as st

from ui.theme import ACCENT, current_theme

RED, GREEN, AMBER, PURPLE, GREY = "#EF4444", "#10B981", "#F59E0B", "#A855F7", "#9CA3AF"


def _ink():
    return "#E5E7EB" if current_theme() == "dark" else "#374151"


def _show(chart, height):
    st.altair_chart(chart.properties(height=height), theme="streamlit", use_container_width=True)


def forecast(df: pd.DataFrame, title: str = "", color: str = ACCENT, height: int = 230, scale: float = 1e5,
             unit: str = "₹ L"):
    """df: month, actual, forecast, lo, hi (from IntelligenceEngine.forecast_frame)."""
    d = df.copy()
    for c in ("actual", "forecast", "lo", "hi"):
        d[c] = d[c] / scale
    base = alt.Chart(d).encode(x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True)))
    band = base.mark_area(opacity=0.18, color=color).encode(
        y=alt.Y("lo:Q", title=unit), y2="hi:Q",
        tooltip=[alt.Tooltip("month"), alt.Tooltip("lo:Q", format=",.2f", title="P10"),
                 alt.Tooltip("hi:Q", format=",.2f", title="P90")])
    act = base.mark_line(point=True, color=color, strokeWidth=2.5).encode(
        y="actual:Q", tooltip=[alt.Tooltip("month"), alt.Tooltip("actual:Q", format=",.2f")])
    fc = base.mark_line(point=True, color=color, strokeDash=[6, 4], strokeWidth=2.5).encode(
        y="forecast:Q", tooltip=[alt.Tooltip("month"), alt.Tooltip("forecast:Q", format=",.2f")])
    _show((band + act + fc).properties(title=title), height)


def drivers(items, height: int = 210):
    """Attrition drivers: diverging bars (red raises risk, green lowers)."""
    d = pd.DataFrame(items)
    if d.empty:
        return
    d["colour"] = d["impact"].map(lambda v: RED if v > 0 else GREEN)
    bars = alt.Chart(d).mark_bar(cornerRadius=3).encode(
        x=alt.X("impact:Q", title="effect on churn log-odds"),
        y=alt.Y("factor:N", sort=alt.EncodingSortField("impact", op="sum", order="descending"), title=None,
                axis=alt.Axis(labelLimit=240)),
        color=alt.Color("colour:N", scale=None),
        tooltip=["factor", alt.Tooltip("value:Q", format=",.1f"), "direction", alt.Tooltip("impact:Q", format=".2f")])
    _show(bars, height)


def grouped(d: pd.DataFrame, cat: str, series: str, value: str, height: int = 260, fmt: str = ",.1f",
            colors=(GREY, RED, ACCENT)):
    """Grouped horizontal bars, e.g. metric x (baseline, scenario, +NBA)."""
    order = list(dict.fromkeys(d[series]))
    ch = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y(f"{cat}:N", title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset(f"{series}:N", sort=order),
        x=alt.X(f"{value}:Q", title=None),
        color=alt.Color(f"{series}:N", sort=order, scale=alt.Scale(domain=order, range=list(colors)[:len(order)]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[cat, series, alt.Tooltip(f"{value}:Q", format=fmt)])
    _show(ch, height)


def histogram(values: pd.Series, title: str, color: str = ACCENT, height: int = 200, scale: float = 1e5,
              unit: str = "₹ L"):
    d = pd.DataFrame({"v": values / scale})
    ch = alt.Chart(d).mark_bar(color=color, opacity=0.85, cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("v:Q", bin=alt.Bin(maxbins=30), title=unit), y=alt.Y("count():Q", title="paths"))
    _show(ch.properties(title=title), height)


def risk_matrix(t: pd.DataFrame, height: int = 360):
    """Attrition probability vs annual profit, bubble = relationship value, colour = segment."""
    d = t[["customer_id", "name", "segment", "attrition_prob", "annual_profit", "total_relationship_value"]].copy()
    d["annual_profit_k"] = d["annual_profit"] / 1000
    d["trv_l"] = d["total_relationship_value"] / 1e5
    ch = alt.Chart(d).mark_circle(opacity=0.6, stroke=None).encode(
        x=alt.X("attrition_prob:Q", title="attrition probability (3m)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("annual_profit_k:Q", title="annual profit (₹ '000)", scale=alt.Scale(type="symlog")),
        size=alt.Size("trv_l:Q", legend=None, scale=alt.Scale(range=[10, 400])),
        color=alt.Color("segment:N", legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=["Mass", "Mass Affluent", "Affluent", "HNI"],
                                        range=[GREY, ACCENT, PURPLE, AMBER])),
        tooltip=["customer_id", "name", "segment", alt.Tooltip("attrition_prob:Q", format=".0%"),
                 alt.Tooltip("annual_profit:Q", format=",.0f"), alt.Tooltip("trv_l:Q", format=",.1f", title="TRV ₹L")])
    rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color=RED).encode(x="x:Q")
    _show(ch + rule, height)


def bars(d: pd.DataFrame, cat: str, value: str, height: int = 240, fmt: str = ",.1f", signed: bool = True):
    """Signed horizontal bars (red negative / green positive) with value labels."""
    d = d.copy()
    d["colour"] = d[value].map(lambda v: GREEN if v >= 0 else RED) if signed else ACCENT
    b = alt.Chart(d).mark_bar(cornerRadius=3).encode(
        y=alt.Y(f"{cat}:N", title=None, sort="-x", axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{value}:Q", title=None), color=alt.Color("colour:N", scale=None),
        tooltip=[cat, alt.Tooltip(f"{value}:Q", format=fmt)])
    txt = b.mark_text(align="left", dx=4, color=_ink(), fontSize=11).encode(text=alt.Text(f"{value}:Q", format=fmt))
    _show(b + txt, height)
