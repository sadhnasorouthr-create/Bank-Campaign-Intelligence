"""Small reusable UI building blocks."""
from html import escape
from typing import Optional

import streamlit as st


def hero(title: str, text: str, tag: str = "") -> None:
    tag_html = f'<span class="tag">{escape(tag)}</span><br>' if tag else ""
    st.markdown(
        f'<div class="hero">{tag_html}<h1>{escape(title)}</h1><p>{escape(text)}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="sec-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="sec-title">{escape(title)}</div>{sub}', unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", alt: bool = False, small: bool = False) -> None:
    cls = "kpi alt" if alt else "kpi"
    vcls = "kpi-value small" if small else "kpi-value"
    sub_html = f'<div class="kpi-sub">{escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="{cls}"><div class="kpi-label">{escape(label)}</div>'
        f'<div class="{vcls}">{escape(str(value))}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def note(text: str, warning: bool = False) -> None:
    cls = "warn" if warning else "note"
    st.markdown(f'<div class="{cls}">{escape(text)}</div>', unsafe_allow_html=True)


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


def fmt_metric(value: Optional[float]) -> str:
    """Show a saved metric to 4 decimals, or 'Not available' if it is missing."""
    return "Not available" if value is None else f"{value:.4f}"
