import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_PATH = Path("data/raw/telco_churn.csv")
REF_DIR = Path("data/reference")
PROD_DIR = Path("data/production")
MODEL_DIR = Path("models")


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Real-world quirk: TotalCharges has blank strings for tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"], errors="ignore")
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)
    return df


def build_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main() -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    PROD_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean(RAW_PATH)
    target_col = "Churn"

    # 70% reference (train + internal eval), 30% holdout (simulated production)
    ref_df, holdout_df = train_test_split(
        df, test_size=0.30, stratify=df[target_col], random_state=42
    )

    # Save holdout pool for Phase 2 batch simulation
    holdout_df.to_csv(PROD_DIR / "holdout_pool.csv", index=False)

    # Split reference 80/20 so baseline metrics are measured honestly
    X_ref = ref_df.drop(columns=[target_col])
    y_ref = ref_df[target_col]
    X_train, X_val, y_train, y_val = train_test_split(
        X_ref, y_ref, test_size=0.20, stratify=y_ref, random_state=42
    )

    numeric_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    pipeline = build_pipeline(numeric_cols, categorical_cols)
    pipeline.fit(X_train, y_train)

    # Evaluate on validation split
    y_pred = pipeline.predict(X_val)
    y_proba = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "model": "RandomForestClassifier",
        "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
        "precision": round(float(precision_score(y_val, y_pred)), 4),
        "recall": round(float(recall_score(y_val, y_pred)), 4),
        "f1": round(float(f1_score(y_val, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_val, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_val, y_pred).tolist(),
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "holdout_rows": len(holdout_df),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
    }

    # Save model artifact and metrics
    joblib.dump(pipeline, MODEL_DIR / "churn_pipeline.joblib")
    with open(MODEL_DIR / "baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save reference dataset WITH baseline predictions for Evidently drift checks
    ref_with_preds = ref_df.copy()
    ref_with_preds["prediction"] = pipeline.predict(X_ref)
    ref_with_preds["prediction_proba"] = pipeline.predict_proba(X_ref)[:, 1]
    ref_with_preds.to_csv(REF_DIR / "reference.csv", index=False)

    print("Phase 1 complete!")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()