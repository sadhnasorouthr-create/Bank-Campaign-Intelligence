"""Data Visualization page: subscription rate for any model input feature."""
import dashboard.bootstrap  # noqa: F401

import streamlit as st

from bank_campaign import config
from bank_campaign import dashboard_data as dd
from dashboard import charts, components, data_access


def render() -> None:
    components.hero("Data Visualization",
                    "Explore how the subscription rate changes across the customer attributes.",
                    tag="Exploration")
    try:
        df = data_access.get_dataset()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the dataset: {exc}")
        return

    overall = dd.dataset_summary(df)["yes_rate_pct"]
    components.section("Subscription rate by feature", "Computed from data/raw/bank.csv")
    feature = st.selectbox("Choose a feature", config.FEATURE_COLUMNS, key="viz_feature")
    rates = dd.subscription_rate_by_feature(df, feature)

    st.plotly_chart(charts.subscription_rate_chart(rates, feature), config={"displayModeBar": False})
    kind = "numeric ranges (equal-sized groups)" if feature in config.NUMERIC_FEATURES else "categories"
    st.caption(f"Each bar is the share of customers who subscribed (deposit = yes) in that group of {kind}. "
               f"Overall subscription rate in the dataset: {overall}%.")

    table = rates.rename(columns={"group": feature.capitalize(), "customers": "Customers",
                                  "subscribed": "Subscribed", "rate_pct": "Rate (%)"})
    st.dataframe(table, hide_index=True)
