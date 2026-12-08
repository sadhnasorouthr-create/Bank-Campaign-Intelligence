"""Print and save the data quality report. Usage: python scripts/inspect_data.py"""
import _bootstrap  # noqa: F401
import json

from bank_campaign import config
from bank_campaign.data_loader import build_data_quality_report, load_raw_data, validate_raw_data
from bank_campaign.utils import save_json

if __name__ == "__main__":
    df = load_raw_data()
    validate_raw_data(df)
    report = build_data_quality_report(df)
    save_json(report, config.REPORTS_DIR / "data_quality_report.json")
    brief = {k: report[k] for k in ["n_rows", "n_columns", "columns", "dtypes", "total_missing_values",
                                    "duplicate_rows", "target_distribution", "target_distribution_pct",
                                    "pdays_minus_one_count"]}
    print(json.dumps(brief, indent=2))
