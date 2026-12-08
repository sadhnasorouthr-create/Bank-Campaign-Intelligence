"""Single Customer Prediction page: simple form -> saved Random Forest -> Yes/No."""
import dashboard.bootstrap  # noqa: F401  (adds src/ to sys.path)

import streamlit as st

from bank_campaign.predict import BankCampaignPredictor
from dashboard import components

# Sensible starting values for the form (all within the training ranges).
NUMERIC_DEFAULTS = {"age": 40, "balance": 1000, "day": 15, "campaign": 1, "pdays": -1, "previous": 0}
NUMERIC_HELP = {
    "day": "Day of month of the last contact",
    "campaign": "Number of contacts in this campaign",
    "pdays": "Days since previous campaign contact (-1 = never contacted)",
    "previous": "Number of contacts before this campaign",
}


@st.cache_resource(show_spinner=False)
def get_predictor() -> BankCampaignPredictor:
    return BankCampaignPredictor()


def render() -> None:
    components.hero("Single Customer Prediction",
                    "Enter one customer's details to predict whether they will subscribe to a term deposit.",
                    tag="Random Forest model")

    try:
        predictor = get_predictor()
    except Exception as exc:  # missing/corrupt model file
        st.error(f"Could not load the saved model: {exc}")
        return

    schema = predictor.schema
    numeric = schema["numeric_features"]
    categorical = schema["categorical_features"]

    with st.form("single_customer_form"):
        values = {}
        cols = st.columns(3)
        for i, name in enumerate(numeric):
            info = numeric[name]
            with cols[i % 3]:
                values[name] = st.number_input(
                    name.capitalize(), min_value=int(info["min"]), max_value=int(info["max"]),
                    value=NUMERIC_DEFAULTS.get(name, int(info["min"])), step=1,
                    help=NUMERIC_HELP.get(name), key=f"single_{name}")
        cols = st.columns(3)
        for i, name in enumerate(categorical):
            with cols[i % 3]:
                values[name] = st.selectbox(name.capitalize(), categorical[name], key=f"single_{name}")
        submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            result = predictor.predict(values).iloc[0]
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return
        label = "Yes" if result["prediction_label"] == "yes" else "No"
        prob = float(result["subscription_probability"])
        if label == "Yes":
            st.success(f"Prediction: **Yes** — this customer is likely to subscribe to a term deposit "
                       f"(probability {prob:.1%}).")
        else:
            st.warning(f"Prediction: **No** — this customer is unlikely to subscribe to a term deposit "
                       f"(probability of Yes {prob:.1%}).")
