"""Train, evaluate and save the best model. Usage: python scripts/train_model.py"""
import _bootstrap  # noqa: F401
import pandas as pd

from bank_campaign.train import run_training

if __name__ == "__main__":
    out = run_training()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\n=== Model comparison (CV on train split, metrics on held-out test split) ===")
    print(out["comparison"].to_string(index=False))
    print(f"\nSelected model: {out['best_model']}")
