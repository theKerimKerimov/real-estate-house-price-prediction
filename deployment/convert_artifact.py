"""Convert a notebook-trained model artifact into a deployment-ready artifact
that includes all preprocessing parameters in a unified format.

Source: models/best_model_final.joblib (model + scaler + impute values)

Run from the project root:
    python deployment/convert_artifact.py
"""

import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DST_DIR = Path(__file__).resolve().parent / "model"
DST_PATH = DST_DIR / "deployment_artifact.joblib"

CANDIDATES = [
    PROJECT_ROOT / "models" / "best_model_final.joblib",
]

NUM_COLS = [
    "sqft_num",
    "beds_num",
    "baths_num",
    "stories_num",
    "lotsize_sqft",
    "house_age",
    "avg_school_rating",
    "avg_school_distance",
    "sqft_per_room",
]

CAT_COLS = [
    "state",
    "property_type_main",
    "status_norm",
]

FALLBACK_SCALER_MEAN = {
    "sqft_num": 2394.8906546509393,
    "beds_num": 3.431872330109262,
    "baths_num": 2.8157175579538705,
    "stories_num": 1.9046565402395903,
    "lotsize_sqft": 13990.538079935797,
    "house_age": 36.522901497228744,
    "avg_school_rating": 5.274964800160718,
    "avg_school_distance": 2.839961,
    "sqft_per_room": 376.403692,
}

FALLBACK_SCALER_SCALE = {
    "sqft_num": 3482.2779669957713,
    "beds_num": 1.1567525467533766,
    "baths_num": 1.291355476951218,
    "stories_num": 2.012291331896787,
    "lotsize_sqft": 837965.5493326082,
    "house_age": 31.412349926984106,
    "avg_school_rating": 1.3229424735956161,
    "avg_school_distance": 6.141062,
    "sqft_per_room": 835.078646,
}

FALLBACK_NUM_IMPUTE = {
    "sqft_num": 1839.0,
    "beds_num": 3.0,
    "baths_num": 2.5,
    "stories_num": 2.0,
    "lotsize_sqft": 4748.0,
    "house_age": 34.0,
    "avg_school_rating": 5.0,
    "avg_school_distance": 1.763333,
    "sqft_per_room": 337.166667,
}

FALLBACK_CAT_IMPUTE = {
    "state": "Unknown",
    "property_type_main": "Unknown",
    "status_norm": "Unknown",
}


def _find_source() -> Path:
    for p in CANDIDATES:
        if p.exists():
            return p
    names = "\n  ".join(str(c) for c in CANDIDATES)
    print(f"ERROR: no source artifact found. Checked:\n  {names}", file=sys.stderr)
    sys.exit(1)


def _extract_scaler_params(src: dict) -> tuple[dict, dict]:
    """Extract mean/scale from a fitted StandardScaler or use fallbacks."""
    scaler = src.get("scaler")
    if scaler is not None:
        mean = dict(zip(NUM_COLS, scaler.mean_))
        scale = dict(zip(NUM_COLS, scaler.scale_))
        print("  scaler params : extracted from fitted StandardScaler")
        return mean, scale

    if "scaler_mean" in src and "scaler_scale" in src:
        print("  scaler params : found in artifact")
        return src["scaler_mean"], src["scaler_scale"]

    print("  scaler params : using hardcoded fallback values")
    return FALLBACK_SCALER_MEAN, FALLBACK_SCALER_SCALE


def _extract_impute(src: dict) -> tuple[dict, dict]:
    num = src.get("num_impute_values", FALLBACK_NUM_IMPUTE)
    cat = src.get("cat_impute_values", FALLBACK_CAT_IMPUTE)
    found = "num_impute_values" in src
    print(f"  impute params : {'from artifact' if found else 'hardcoded fallback'}")
    return num, cat


def main() -> None:
    src_path = _find_source()
    print(f"Loading: {src_path}")
    src = joblib.load(src_path)

    model = src["model"]
    feature_names = src["feature_names"]
    model_name = src.get("model_name", type(model).__name__)

    print(f"  model         : {model_name} ({type(model).__name__})")
    print(f"  feature count : {len(feature_names)}")

    scaler_mean, scaler_scale = _extract_scaler_params(src)
    num_impute, cat_impute = _extract_impute(src)

    deployment_artifact = {
        "model": model,
        "feature_names": feature_names,
        "num_cols": src.get("num_cols", NUM_COLS),
        "cat_cols": src.get("cat_cols", CAT_COLS),
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "num_impute_values": num_impute,
        "cat_impute_values": cat_impute,
    }

    DST_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployment_artifact, DST_PATH)

    size_mb = DST_PATH.stat().st_size / 1024 / 1024
    print(f"\nDeployment artifact saved: {DST_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
