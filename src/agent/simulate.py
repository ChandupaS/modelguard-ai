from pathlib import Path
import numpy as np
import pandas as pd

HOLDOUT_PATH = Path("data/production/holdout_pool.csv")
PROD_DIR = Path("data/production")


def main() -> None:
    rng = np.random.default_rng(42)
    df = pd.read_csv(HOLDOUT_PATH)

    # Batch 01: Healthy unseen production data
    batch_01 = df.sample(n=450, random_state=1).reset_index(drop=True)
    batch_01.to_csv(PROD_DIR / "batch_01_healthy.csv", index=False)

    # Batch 02: Data quality issues (missing values + unexpected categories)
    batch_02 = df.sample(n=450, random_state=2).reset_index(drop=True)
    miss_idx = batch_02.sample(frac=0.20, random_state=2).index
    batch_02.loc[miss_idx, "MonthlyCharges"] = np.nan
    batch_02.loc[batch_02.sample(frac=0.10, random_state=3).index, "TotalCharges"] = np.nan
    bad_cat_idx = batch_02.sample(frac=0.08, random_state=4).index
    batch_02.loc[bad_cat_idx, "Contract"] = "Unknown_Legacy_Plan"
    batch_02.to_csv(PROD_DIR / "batch_02_data_quality.csv", index=False)

    # Batch 03: Data drift (UNLABELLED — simulates before ground-truth arrives)
    batch_03 = df.sample(n=450, random_state=3).reset_index(drop=True)
    batch_03["MonthlyCharges"] = (batch_03["MonthlyCharges"] * 1.35 + 15).round(2)
    batch_03["tenure"] = np.clip(batch_03["tenure"] * 0.45, 0, 72).astype(int)
    batch_03["Contract"] = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=len(batch_03),
        p=[0.85, 0.10, 0.05],
    )
    batch_03 = batch_03.drop(columns=["Churn"])
    batch_03.to_csv(PROD_DIR / "batch_03_data_drift.csv", index=False)

    # Batch 04: Concept drift (features look normal, relationship to Churn flips)
    batch_04 = df.sample(n=450, random_state=4).reset_index(drop=True)
    flip_mask = rng.random(len(batch_04)) < 0.60
    batch_04.loc[flip_mask, "Churn"] = 1 - batch_04.loc[flip_mask, "Churn"]
    batch_04.to_csv(PROD_DIR / "batch_04_concept_drift.csv", index=False)

    print("Created 4 simulated production batches in data/production/:")
    for name in [
        "batch_01_healthy.csv",
        "batch_02_data_quality.csv",
        "batch_03_data_drift.csv",
        "batch_04_concept_drift.csv",
    ]:
        print(f" - {name}")


if __name__ == "__main__":
    main()