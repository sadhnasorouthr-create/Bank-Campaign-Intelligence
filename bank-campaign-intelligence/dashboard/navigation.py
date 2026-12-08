"""Navigation registry (no Streamlit import, so it is easy to test)."""

HOME = "Home Dashboard"
SINGLE = "Single Customer Prediction"
BULK = "Bulk Customer Prediction"
VIZ = "Data Visualization"
PERFORMANCE = "Model Performance"
IMPORTANCE = "Feature Importance"

PAGES = [HOME, SINGLE, BULK, VIZ, PERFORMANCE, IMPORTANCE]

# All six pages are implemented (Home: Phase 2, Single: 3, Bulk: 4, Model Performance and
# Feature Importance: 5, Data Visualization: 6). No placeholder pages remain.
IMPLEMENTED = set(PAGES)
PLACEHOLDERS = {}
