"""
Save a deployment-ready artifact that bundles the trained model together
with all preprocessing parameters (imputation values, scaler params,
feature names).

HOW TO USE
----------
Copy the contents of this file into a new cell at the **end** of the
training notebook (after the model has been trained and all preprocessing
variables are in scope), then run the cell.

Required variables in the notebook scope
-----------------------------------------
- best_model_final : trained model (e.g. LGBMRegressor)
- best_name        : str, model name (e.g. "LightGBM")
- X_train_final    : final feature DataFrame (64 columns after OHE)
- scaler           : fitted StandardScaler
- num_impute_values: pd.Series of numeric medians (from X_train)
- cat_impute_values: dict of categorical imputation values (from X_train)
- num_cols         : list of 9 numeric column names
- cat_cols         : list of 3 categorical column names
- project_root     : Path to the project root
"""

import joblib
from pathlib import Path

# --------------- artifact assembly ---------------

deployment_artifact = {
    "model": best_model_final,
    "model_name": best_name,
    "feature_names": list(X_train_final.columns),
    "num_cols": list(num_cols),
    "cat_cols": list(cat_cols),
    "scaler_mean": dict(zip(num_cols, scaler.mean_)),
    "scaler_scale": dict(zip(num_cols, scaler.scale_)),
    "num_impute_values": dict(num_impute_values),
    "cat_impute_values": dict(cat_impute_values),
}

# --------------- save into deployment/model/ ---------------

out_dir = project_root / "deployment" / "model"
out_dir.mkdir(parents=True, exist_ok=True)

out_path = out_dir / "deployment_artifact.joblib"
joblib.dump(deployment_artifact, out_path)

print(f"Deployment artifact saved to: {out_path}")
print(f"  model type       : {type(best_model_final).__name__}")
print(f"  model name       : {best_name}")
print(f"  feature count    : {len(deployment_artifact['feature_names'])}")
print(f"  numeric columns  : {deployment_artifact['num_cols']}")
print(f"  categorical cols : {deployment_artifact['cat_cols']}")
