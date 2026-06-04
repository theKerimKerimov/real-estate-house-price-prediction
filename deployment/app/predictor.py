"""Full preprocessing pipeline that mirrors the training notebook, then
runs model inference.  Accepts raw records identical to the source CSV."""

from __future__ import annotations

import ast
import re

import joblib
import numpy as np
import pandas as pd

REFERENCE_YEAR = 2019


# ---------------------------------------------------------------------------
# Cleaning helpers (ported 1-to-1 from the notebook)
# ---------------------------------------------------------------------------

def _to_number(value: str | None) -> float | None:
    """'1,947 sqft' / '3 Beds' / '3.5' → float."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    cleaned = re.sub(r"[^0-9.]", "", str(value).lower())
    if cleaned == "":
        return np.nan
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def _normalize_status(value: str | None) -> str:
    if value is None or pd.isna(value):
        return "unknown"
    text = str(value).strip().lower()
    if text in ("nan", "", "none"):
        return "unknown"
    if text.startswith("coming soon"):
        return "coming_soon"
    if "recently sold" in text:
        return "sold"
    if "pre-foreclosure" in text or "pre foreclosure" in text:
        return "foreclosure"
    if "foreclosure" in text or "foreclosed" in text:
        return "foreclosure"
    if "auction" in text:
        return "auction"
    if text.startswith("pending ") or text == "pending" or text.startswith("pending w"):
        return "pending"
    if "under contract" in text or "option pending" in text:
        return "under_contract"
    if "contingent" in text:
        return "contingent"
    if text in ("for sale", "active", "a active", "new construction"):
        return "active"
    return "unknown"


def _normalize_property_type(value: str | None) -> str:
    if value is None or pd.isna(value):
        return "other"
    text = str(value).strip().lower()
    if text in ("nan", "", "none", "unknown", "miscellaneous", "other"):
        return "other"
    if text in ("lot/land", "land"):
        return "land"
    if "mobile" in text or "manufactured" in text or "mfd" in text:
        return "mobile_manufactured"
    if "multi-family" in text or "multi family" in text or "multiple occupancy" in text:
        return "multi_family"
    if "condo" in text or "townhouse" in text or "apartment" in text:
        return "apartment_condo_townhouse"
    if "co-op" in text or "coop" in text or "cooperative" in text:
        return "apartment_condo_townhouse"
    if "single-family" in text or "single family" in text:
        return "single_family"
    if text == "singlefamilyresidence":
        return "single_family"
    if text in ("farms/ranches",):
        return "single_family"
    return "other"



def _has_fireplace(value: str | None) -> int:
    if value is None or pd.isna(value):
        return 0
    text = str(value).strip().lower()
    if text in ("", "nan", "none", "no", "n/a"):
        return 0
    return 1


def _pool_flag(val: str | None) -> bool:
    if val is None or pd.isna(val):
        return False
    t = str(val).strip().lower()
    return t in ("yes", "y", "true", "1")


def _has_pool(private_pool: str | None, private_pool_2: str | None) -> int:
    return int(_pool_flag(private_pool) or _pool_flag(private_pool_2))


# ---------------------------------------------------------------------------
# homeFacts / schools parsing
# ---------------------------------------------------------------------------

def _safe_literal_eval(value: str | None) -> dict | list:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, (dict, list)):
        return value
    try:
        return ast.literal_eval(value)
    except Exception:
        return {}


def _extract_fact(d: dict, label: str) -> str | None:
    for item in d.get("atAGlanceFacts", []):
        if item.get("factLabel") == label:
            v = item.get("factValue")
            return v if v else None
    return None


def _has_fact_feature(value: str | None) -> int:
    if value is None:
        return 0
    text = str(value).strip().lower()
    if text in ("", "nan", "none", "no", "no data"):
        return 0
    return 1


def _parse_homefacts(raw: str | None) -> dict:
    d = _safe_literal_eval(raw) if not isinstance(raw, dict) else raw

    year_str = _extract_fact(d, "Year built")
    year_built = pd.to_numeric(year_str, errors="coerce") if year_str else np.nan
    house_age = REFERENCE_YEAR - year_built if not np.isnan(year_built) else np.nan

    lot_str = _extract_fact(d, "lotsize")
    lotsize_sqft = np.nan
    if lot_str:
        m = re.search(r"([\d,\.]+)", str(lot_str))
        if m:
            try:
                lotsize_sqft = float(m.group(1).replace(",", ""))
            except ValueError:
                pass

    has_heating = _has_fact_feature(_extract_fact(d, "Heating"))
    has_cooling = _has_fact_feature(_extract_fact(d, "Cooling"))
    has_parking = _has_fact_feature(_extract_fact(d, "Parking"))

    return {
        "house_age": house_age,
        "lotsize_sqft": lotsize_sqft,
        "has_heating": has_heating,
        "has_cooling": has_cooling,
        "has_parking": has_parking,
    }


def _parse_schools(raw: str | None) -> dict:
    schools = _safe_literal_eval(raw) if not isinstance(raw, list) else raw
    if not isinstance(schools, list):
        schools = []

    all_ratings: list[float] = []
    all_distances: list[float] = []
    for school in schools:
        for r in school.get("rating", []):
            num_str = str(r).split("/")[0]
            if num_str.lower() in ("none", "nan", "nr", ""):
                continue
            try:
                all_ratings.append(float(num_str))
            except ValueError:
                continue
        for d in school.get("data", {}).get("Distance", []):
            raw_d = str(d).replace("mi", "").strip()
            try:
                all_distances.append(float(raw_d))
            except ValueError:
                continue

    avg_rating = float(np.mean(all_ratings)) if all_ratings else np.nan
    avg_distance = float(np.mean(all_distances)) if all_distances else np.nan
    return {"avg_school_rating": avg_rating, "avg_school_distance": avg_distance}


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class Predictor:
    """Loads a deployment artifact and reproduces the full notebook
    preprocessing pipeline on raw CSV-like records."""

    def __init__(self, artifact_path: str) -> None:
        artifact = joblib.load(artifact_path)

        self.model = artifact["model"]
        self.feature_names: list[str] = artifact["feature_names"]
        self.num_cols: list[str] = artifact["num_cols"]
        self.cat_cols: list[str] = artifact["cat_cols"]

        self._scaler_mean: dict[str, float] = artifact["scaler_mean"]
        self._scaler_scale: dict[str, float] = artifact["scaler_scale"]
        self._num_impute: dict[str, float] = artifact["num_impute_values"]
        self._cat_impute: dict[str, str] = artifact["cat_impute_values"]

    # ----- feature engineering (raw → model-ready columns) -----

    @staticmethod
    def _engineer_features(items: list[dict]) -> pd.DataFrame:
        rows: list[dict] = []
        for item in items:
            hf = _parse_homefacts(item.get("homeFacts"))
            sc = _parse_schools(item.get("schools"))
            pt = _normalize_property_type(item.get("propertyType"))

            sqft_num = _to_number(item.get("sqft"))
            beds_num = _to_number(item.get("beds"))
            baths_num = _to_number(item.get("baths"))
            house_age = hf["house_age"]

            total_rooms = (beds_num or 0) + (baths_num or 0)
            sqft_per_room = (
                sqft_num / total_rooms
                if sqft_num is not None
                and not np.isnan(sqft_num)
                and total_rooms > 0
                else np.nan
            )

            is_new = (
                int(house_age < 2)
                if house_age is not None and not np.isnan(house_age)
                else 0
            )

            rows.append(
                {
                    "sqft_num": sqft_num,
                    "beds_num": beds_num,
                    "baths_num": baths_num,
                    "stories_num": _to_number(item.get("stories")),
                    "lotsize_sqft": hf["lotsize_sqft"],
                    "house_age": house_age,
                    "avg_school_rating": sc["avg_school_rating"],
                    "avg_school_distance": sc["avg_school_distance"],
                    "sqft_per_room": sqft_per_room,
                    "is_single_family": int(pt == "single_family"),
                    "has_fireplace": _has_fireplace(item.get("fireplace")),
                    "has_pool": _has_pool(
                        item.get("private_pool") or item.get("private pool"),
                        item.get("PrivatePool"),
                    ),
                    "has_heating": hf["has_heating"],
                    "has_cooling": hf["has_cooling"],
                    "has_parking": hf["has_parking"],
                    "is_new_construction": is_new,
                    "state": item.get("state"),
                    "property_type_main": pt,
                    "status_norm": _normalize_status(item.get("status")),
                }
            )
        return pd.DataFrame(rows)

    # ----- imputation / scaling / encoding -----

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
                self._num_impute[col]
            )
        for col in self.cat_cols:
            df[col] = df[col].fillna(self._cat_impute[col])
        return df

    def _scale(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.num_cols:
            df[col] = (df[col] - self._scaler_mean[col]) / self._scaler_scale[col]
        return df

    def _encode_and_align(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_dummies = pd.get_dummies(
            df[self.cat_cols], prefix=self.cat_cols, drop_first=False
        )
        num_df = df.drop(columns=self.cat_cols)
        final = pd.concat([num_df, cat_dummies], axis=1)
        return final.reindex(columns=self.feature_names, fill_value=0)

    # ----- public API -----

    def preprocess(self, items: list[dict]) -> pd.DataFrame:
        df = self._engineer_features(items)
        df = self._impute(df)
        df = self._scale(df)
        return self._encode_and_align(df)

    def predict(self, items: list[dict]) -> list[dict]:
        X = self.preprocess(items)
        y_log = self.model.predict(X)
        y_price = np.expm1(y_log)
        y_price = np.maximum(y_price, 0)

        return [
            {
                "predicted_price": round(float(p), 2),
                "predicted_log_price": round(float(l), 6),
            }
            for p, l in zip(y_price, y_log)
        ]
