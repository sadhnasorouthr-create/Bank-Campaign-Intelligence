"""Home Dashboard - the fully implemented Phase 2 page."""
import dashboard.bootstrap  # noqa: F401

import streamlit as st

from bank_campaign import config
from bank_campaign import dashboard_data as dd
from dashboard import charts, components, data_access

PROJECT_TITLE = "Bank Campaign Intelligence System"
INTRO = (
    "Analytics for a bank's term-deposit marketing campaign. This dashboard summarises the real "
    "campaign dataset and the machine-learning model trained on it to estimate which customers "
    "are likely to subscribe to a term deposit."
)


def _load():
    try:
        return data_access.get_dataset(), data_access.get_metadata()
    except FileNotFoundError as exc:
        st.error(f"Required project file is missing: {exc}")
        st.stop()
    except Exception as exc:  # noqa: BLE001 - show a readable message instead of a traceback
        st.error(f"Could not load project data: {exc}")
        st.stop()


def render() -> None:
    df, metadata = _load()
    summary = dd.dataset_summary(df)
    overview = dd.model_overview(metadata)

    components.hero(PROJECT_TITLE, INTRO, tag="Home Dashboard")

    # ------------------------------------------------------------ dataset KPIs
    components.section("Dataset overview", "Computed from data/raw/bank.csv")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        components.kpi_card("Total records", components.fmt_int(summary["n_records"]),
                            f"{summary['n_columns']} columns in the raw file")
    with c2:
        components.kpi_card("Input features", str(summary["n_features"]),
                            "Used by the model", alt=True)
    with c3:
        components.kpi_card("Numerical features", str(summary["n_numeric"]),
                            ", ".join(config.NUMERIC_FEATURES))
    with c4:
        components.kpi_card("Categorical features", str(summary["n_categorical"]),
                            ", ".join(config.CATEGORICAL_FEATURES), alt=True)
    st.write("")
    components.note(
        "Excluded from the model: " + ", ".join(summary["excluded_features"])
        + " (known only after a call ends, so using it would leak the outcome)."
    )

    # ----------------------------------------------------------- target classes
    components.section("Target class distribution", "Deposit subscription outcome across all records")
    t1, t2, t3 = st.columns(3)
    tc = summary["target_counts"]
    with t1:
        components.kpi_card("Subscribed (yes)", components.fmt_int(tc["yes"]),
                            f"{summary['yes_rate_pct']}% of customers", alt=True)
    with t2:
        components.kpi_card("Not subscribed (no)", components.fmt_int(tc["no"]),
                            f"{summary['no_rate_pct']}% of customers")
    with t3:
        components.kpi_card("Subscription rate", f"{summary['yes_rate_pct']}%",
                            "Share of 'yes' in the dataset", alt=True)

    # ---------------------------------------------------------- model metrics
    components.section("Selected model", "Read from models/model_metadata.json")
    m1, m2 = st.columns([1, 2])
    with m1:
        components.kpi_card("Model currently selected", overview["model_name"] or "Not available",
                            _selection_text(overview), small=True)
    with m2:
        if overview["test_rows"]:
            st.caption(f"Evaluation metrics on the held-out test set ({components.fmt_int(overview['test_rows'])} rows). "
                       "Precision, recall and F1 are for the positive class (yes).")
        a, b, c, d, e = st.columns(5)
        with a:
            components.kpi_card("Accuracy", components.fmt_metric(overview["accuracy"]), small=True)
        with b:
            components.kpi_card("Precision", components.fmt_metric(overview["precision"]), small=True, alt=True)
        with c:
            components.kpi_card("Recall", components.fmt_metric(overview["recall"]), small=True)
        with d:
            components.kpi_card("F1 score", components.fmt_metric(overview["f1"]), small=True, alt=True)
        with e:
            components.kpi_card("ROC-AUC", components.fmt_metric(overview["roc_auc"]), small=True)

    cv = overview["cv_scores"] or {}
    if overview["model_name"] in cv:
        st.caption(f"Cross-validated F1 on the training split used for model selection: "
                   f"{cv[overview['model_name']]:.4f}")

    # ------------------------------------------------------------------ charts
    components.section("Customer insights", "Interactive charts drawn from the real dataset")
    left, right = st.columns(2)
    with left:
        st.markdown("**Deposit subscription distribution**")
        st.plotly_chart(charts.deposit_distribution(df),
                        config={"displayModeBar": False})
    with right:
        st.markdown("**Age distribution**")
        st.plotly_chart(charts.age_distribution(df),
                        config={"displayModeBar": False})
        ages = dd.age_summary(df)
        st.caption(f"Range {ages['min']}-{ages['max']} years · mean {ages['mean']} · median {ages['median']:g}")

    st.markdown("**Customer job distribution**")
    st.plotly_chart(charts.job_distribution(df),
                    config={"displayModeBar": False})

    left, right = st.columns(2)
    with left:
        st.markdown("**Education distribution**")
        st.plotly_chart(charts.education_distribution(df),
                        config={"displayModeBar": False})
    with right:
        st.markdown("**Marital status distribution**")
        st.plotly_chart(charts.marital_distribution(df),
                        config={"displayModeBar": False})


def _selection_text(overview: dict) -> str:
    if overview["selection_method"] and overview["selection_metric"]:
        return f"Chosen by {overview['selection_metric']} · {overview['selection_method']}"
    return ""
