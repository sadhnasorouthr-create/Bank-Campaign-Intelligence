"""Model Performance page (Phase 5): model comparison + Random Forest feature importance."""
import dashboard.bootstrap  # noqa: F401

import streamlit as st

from bank_campaign import dashboard_data as dd
from dashboard import charts, components, data_access
from dashboard.views.single_prediction import get_predictor

TITLE = "Model Performance"


def render() -> None:
    components.hero(TITLE, "How the three candidate models compare, and what drives the Random Forest.",
                    tag="Evaluation")
    _comparison_section()
    _importance_section()


def render_importance() -> None:
    """Feature Importance sidebar page: just the importance section."""
    components.hero("Feature Importance", "Which customer attributes the saved Random Forest relies on most.",
                    tag="Random Forest")
    _importance_section()


def _comparison_section() -> None:
    components.section("Model comparison", "Held-out test set · from reports/model_comparison.csv")
    comparison = data_access.get_comparison()
    if comparison is None:
        st.error("reports/model_comparison.csv was not found. Run `python scripts/train_model.py` first.")
        return

    table = dd.performance_table(comparison)
    st.dataframe(table.round(4), hide_index=True)
    st.caption("Precision, recall and F1-score are for the positive class (customer subscribes = yes).")
    st.plotly_chart(charts.model_comparison_chart(table),
                    config={"displayModeBar": False})

    selected = comparison.loc[comparison["selected"].astype(bool), "model"]
    if len(selected):
        components.note(f"Selected model: {selected.iloc[0]} (best cross-validated F1 on the training split).")


def _importance_section() -> None:
    components.section("Feature importance (Random Forest)", "Read from the saved model in models/best_model.joblib")
    st.markdown(
        "**What is feature importance?** It shows how much each customer attribute helped the "
        "Random Forest make its predictions. A higher score means the model relied on that attribute "
        "more. The scores add up to 1 (100%). It shows what the model uses, not that an attribute "
        "*causes* a customer to subscribe."
    )
    try:
        importance = dd.feature_importance(get_predictor().pipeline)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read feature importance from the saved model: {exc}")
        return

    by_feature = dd.importance_by_original_feature(importance)
    st.markdown("**Importance of each input feature**")
    st.caption("Categories of one attribute (e.g. every month) are added together.")
    st.plotly_chart(charts.feature_importance_chart(by_feature),
                    config={"displayModeBar": False})

    top = by_feature.iloc[0]
    st.caption(f"Most important feature: {top['original']} ({top['importance']:.1%} of total importance).")

    st.markdown("**Top 10 individual encoded features**")
    top10 = importance.head(10)[["feature", "importance"]].rename(
        columns={"feature": "Encoded feature", "importance": "Importance"})
    st.dataframe(top10.round(4), hide_index=True)
