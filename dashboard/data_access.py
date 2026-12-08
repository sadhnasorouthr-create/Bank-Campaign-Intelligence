"""Cached loaders. All data comes from the real Phase 1 files on disk."""
import dashboard.bootstrap  # noqa: F401  (adds src/ to sys.path)

import streamlit as st

from bank_campaign import dashboard_data as dd


@st.cache_data(show_spinner=False)
def get_dataset():
    return dd.load_dashboard_dataset()


@st.cache_data(show_spinner=False)
def get_metadata() -> dict:
    return dd.load_model_metadata()


@st.cache_data(show_spinner=False)
def get_comparison():
    return dd.load_model_comparison()
