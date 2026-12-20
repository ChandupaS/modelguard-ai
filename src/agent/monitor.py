import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

# Evidently imports (compatible with v0.4.x / v0.5.x / v0.6.x / v0.7.x)
try:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report
    EVIDENTLY_LEGACY = True
except ImportError:
    from evidently import Report
    from evidently.presets import DataDriftPreset
    EVIDENTLY_LEGACY = False

REF_PATH = Path("data/reference/reference.csv")
MODEL_PATH = Path("models/churn_pipeline.joblib")
BASELINE_METRICS_PATH = Path("models/baseline_metrics.json")
REPORTS_DIR = Path("reports")
TARGET_COL = "Churn"


def _load_artifacts() -> tuple[pd.DataFrame, Any, dict[str, Any]]:
    ref_df = pd.read_csv(REF_PATH)
    pipeline = joblib.load(MODEL_PATH)
    with open(BASELINE_METRICS_PATH) as f:
        baseline = json.load(f)
    return ref_df, pipeline, baseline


def check_data_quality(batch_path: str | Path) -> dict[str, Any]:
    """Check missing values, duplicates, and unexpected categorical values."""
    ref_df, _, baseline = _load_artifacts()
    df = pd.read_csv(batch_path)
    feature_cols = baseline["numeric_features"] + baseline["categorical_features"]

    missing_pct = {
        col: round(float(df[col].isna().mean() * 100), 2)
        for col in feature_cols
        if col in df.columns and df[col].isna().mean() > 0
    }
    missing_cols_schema = [col for col in feature_cols if col not in df.columns]

    unexpected_categories: dict[str, list[str]] = {}
    for col in baseline["categorical_features"]:
        if col in df.columns and col in ref_df.columns:
            ref_vals = set(ref_df[col].dropna().astype(str).unique())
            cur_vals = set(df[col].dropna().astype(str).unique())
            extra = sorted(cur_vals - ref_vals)
            if extra:
                unexpected_categories[col] = extra

    duplicate_rows = int(df.duplicated().sum())
    has_issues = bool(missing_pct or missing_cols_schema or unexpected_categories or duplicate_rows > 0)

    return {
        "rows": len(df),
        "has_quality_issues": has_issues,
        "missing_values_pct": missing_pct,
        "missing_schema_columns": missing_cols_schema,
        "unexpected_categories": unexpected_categories,
        "duplicate_rows": duplicate_rows,
    }


def check_data_drift(batch_path: str | Path, save_html: bool = True) -> dict[str, Any]:
    """Compare incoming batch features against reference data using Evidently."""
    ref_df, _, baseline = _load_artifacts()
    cur_df = pd.read_csv(batch_path)
    feature_cols = [
        c for c in (baseline["numeric_features"] + baseline["categorical_features"])
        if c in ref_df.columns and c in cur_df.columns
    ]

    report = Report(metrics=[DataDriftPreset()])
    if EVIDENTLY_LEGACY:
        report.run(reference_data=ref_df[feature_cols], current_data=cur_df[feature_cols])
        result = report.as_dict()
        drift_summary = result["metrics"][0]["result"]
        share_drifted = round(float(drift_summary["share_of_drifted_columns"]), 4)
        dataset_drift = bool(drift_summary["dataset_drift"])

        drift_by_col = result["metrics"][1]["result"]["drift_by_columns"]
        drifted_features = [
            {
                "feature": col,
                "drift_score": round(float(info["drift_score"]), 4),
                "stattest": info.get("stattest_name", ""),
            }
            for col, info in drift_by_col.items()
            if info.get("drift_detected")
        ]
        html_target = report
    else:

        snapshot = report.run(cur_df[feature_cols], ref_df[feature_cols])
        result = snapshot.dict()
        drifted_features = []
        share_drifted = 0.0
        dataset_drift = False

        for metric in result.get("metrics", []):
            metric_id = str(metric.get("metric_id", ""))
            metric_name = str(metric.get("metric_name", ""))
            val = metric.get("value")
            config = metric.get("config", {})

            if "DriftedColumnsCount" in metric_id or "DriftedColumnsCount" in metric_name:
                if isinstance(val, dict):
                    share_drifted = round(float(val.get("share", 0.0)), 4)
                    count = val.get("count", 0)
                    dataset_drift = count >= 3 or share_drifted >= 0.25
            elif "ValueDrift" in metric_id or "ValueDrift" in metric_name:
                col_name = config.get("column") or (
                    metric_id.split("column=")[-1].rstrip(")") if "column=" in metric_id else metric_id
                )
                threshold = float(config.get("threshold", 0.05))
                method = str(config.get("method", "")).lower()
                if isinstance(val, (int, float)):
                    # Distance metrics drift when score >= threshold; p-value tests drift when score < threshold
                    if any(k in method for k in ("jensen", "wasserstein", "psi", "hellinger", "kl")):
                        is_drifted = val >= threshold
                    else:
                        is_drifted = val < threshold
                    if is_drifted:
                        drifted_features.append({
                            "feature": col_name,
                            "drift_score": round(float(val), 4),
                            "method": config.get("method", ""),
                        })
        html_target = snapshot

    drifted_features.sort(key=lambda x: x["drift_score"], reverse=True)
    html_path = None
    if save_html:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORTS_DIR / f"{Path(batch_path).stem}_drift.html"
        html_target.save_html(str(out))
        html_path = str(out)

    return {
        "dataset_drift_detected": dataset_drift,
        "share_of_drifted_features": share_drifted,
        "num_drifted_features": len(drifted_features),
        "drifted_features": drifted_features[:10],
        "report_html": html_path,
    }


def evaluate_performance(batch_path: str | Path) -> dict[str, Any]:
    """Evaluate classification metrics vs baseline if Churn labels exist."""
    _, pipeline, baseline = _load_artifacts()
    df = pd.read_csv(batch_path)

    if TARGET_COL not in df.columns:
        return {
            "status": "labels_unavailable",
            "message": "No 'Churn' ground-truth column in this batch. Performance cannot be verified yet.",
        }

    feature_cols = baseline["numeric_features"] + baseline["categorical_features"]
    X = df[feature_cols]
    y_true = df[TARGET_COL].astype(int)

    y_pred = pipeline.predict(X)
    y_proba = pipeline.predict_proba(X)[:, 1]

    f1 = round(float(f1_score(y_true, y_pred)), 4)
    roc_auc = round(float(roc_auc_score(y_true, y_proba)), 4)
    f1_delta = round(f1 - baseline["f1"], 4)
    roc_auc_delta = round(roc_auc - baseline["roc_auc"], 4)

    degraded = f1_delta <= -0.05 or roc_auc_delta <= -0.05

    return {
        "status": "degraded" if degraded else "healthy",
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": f1,
        "roc_auc": roc_auc,
        "baseline_f1": baseline["f1"],
        "baseline_roc_auc": baseline["roc_auc"],
        "f1_delta": f1_delta,
        "roc_auc_delta": roc_auc_delta,
    }


def run_all_checks(batch_path: str | Path) -> dict[str, Any]:
    return {
        "batch": Path(batch_path).name,
        "data_quality": check_data_quality(batch_path),
        "data_drift": check_data_drift(batch_path),
        "performance": evaluate_performance(batch_path),
    }


if __name__ == "__main__":
    for batch_name in [
        "batch_01_healthy.csv",
        "batch_02_data_quality.csv",
        "batch_03_data_drift.csv",
        "batch_04_concept_drift.csv",
    ]:
        path = Path("data/production") / batch_name
        print(f"\n=== {batch_name} ===")
        print(json.dumps(run_all_checks(path), indent=2))