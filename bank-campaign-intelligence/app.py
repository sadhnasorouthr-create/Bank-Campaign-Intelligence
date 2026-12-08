"""Bank Campaign Intelligence System - Streamlit entry point.

Run from the project root:  streamlit run app.py
"""
import dashboard.bootstrap  # noqa: F401  (must come first: makes src/ importable)

import streamlit as st

st.set_page_config(
    page_title="Bank Campaign Intelligence System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard import navigation, theme  # noqa: E402
from dashboard.views import (  # noqa: E402
    bulk_prediction, data_visualization, home, model_performance, single_prediction)


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown('<div class="sb-brand">🏦 Bank Campaign<br>Intelligence</div>'
                    '<div class="sb-sub">Term-deposit analytics</div>', unsafe_allow_html=True)
        st.markdown('<div class="sb-label">Navigation</div>', unsafe_allow_html=True)
        page = st.radio("Navigation", navigation.PAGES, label_visibility="collapsed", key="page")
        st.markdown("---")
        st.markdown('<div class="sb-foot">Final · Educational prototype<br>Built on the Phase 1 model</div>',
                    unsafe_allow_html=True)
    return page


def main() -> None:
    theme.inject_css()
    page = render_sidebar()
    views = {
        navigation.HOME: home.render,
        navigation.SINGLE: single_prediction.render,
        navigation.BULK: bulk_prediction.render,
        navigation.VIZ: data_visualization.render,
        navigation.PERFORMANCE: model_performance.render,
        navigation.IMPORTANCE: model_performance.render_importance,
    }
    views[page]()


main()
