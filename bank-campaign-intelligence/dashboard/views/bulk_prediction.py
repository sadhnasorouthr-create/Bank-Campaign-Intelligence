"""Bulk Customer Prediction page: upload CSV -> validate -> predict -> download."""
import dashboard.bootstrap  # noqa: F401  (adds src/ to sys.path)

import streamlit as st

from bank_campaign import bulk_predict
from dashboard import components
from dashboard.views.single_prediction import get_predictor


def render() -> None:
    components.hero("Bulk Customer Prediction",
                    "Upload a CSV of customers and predict term-deposit subscription for every row.",
                    tag="Random Forest model")

    try:
        predictor = get_predictor()
    except Exception as exc:
        st.error(f"Could not load the saved model: {exc}")
        return

    st.markdown("**Required columns:** " + ", ".join(f"`{c}`" for c in predictor.feature_names))
    st.caption("A `duration` column is not needed. If present, it is ignored by the model.")

    uploaded = st.file_uploader("Upload customer CSV", type=["csv"], key="bulk_upload")
    if uploaded is None:
        st.info("Upload a CSV file to get started.")
        return

    try:
        df = bulk_predict.read_csv(uploaded)
        result = bulk_predict.predict_bulk(df, predictor)
    except bulk_predict.BulkInputError as exc:
        st.error(str(exc))
        return

    summary = bulk_predict.summarize(result)
    st.success(f"Predictions generated for {summary['total']:,} customers.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total customers", f"{summary['total']:,}")
    c2.metric("Predicted Yes", f"{summary['yes']:,}", f"{summary['yes_percent']}%", delta_color="off")
    c3.metric("Predicted No", f"{summary['no']:,}")

    st.dataframe(result)
    st.download_button("Download CSV", result.to_csv(index=False).encode("utf-8"),
                       file_name="bulk_predictions.csv", mime="text/csv")
