"""
Verification script: compares the deployment preprocessing against the
notebook logic on real rows from data.csv.

Run from the project root:
    python deployment/test_preprocessing.py
"""

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── make deployment package importable ──────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.predictor import (
    _to_number,
    _normalize_status,
    _normalize_property_type,
    _has_fireplace,
    _has_pool,
    _parse_homefacts,
    _parse_schools,
    Predictor,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "data.csv"
REFERENCE_YEAR = 2019

# ============================================================================
# 1. NOTEBOOK REFERENCE IMPLEMENTATIONS (verbatim copies from notebook cells)
# ============================================================================

def nb_to_number_from_string(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.lower()
        .str.replace(r"[^0-9.]", "", regex=True)
    )
    cleaned = cleaned.replace("", pd.NA)
    return pd.to_numeric(cleaned, errors="coerce")


def nb_normalize_status(value):
    if pd.isna(value):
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


def nb_normalize_property_type(value):
    if pd.isna(value):
        return "other"
    text = str(value).strip().lower()
    if text in ("nan", "", "none", "unknown", "miscellaneous", "other"):
        return "other"
    if text in ("lot/land", "land"):
        return "land"
    if "mobile" in text or "manufactured" in text or "mfd" in text:
        return "mobile_manufactured"
    if "multi-family" in text or "multi family" in text:
        return "multi_family"
    if "multiple occupancy" in text:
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


def nb_has_fireplace_flag(value):
    if pd.isna(value):
        return 0
    text = str(value).strip().lower()
    if text in ("", "nan", "none", "no", "n/a"):
        return 0
    return 1


def nb_pool_cell_to_bool(text):
    if text is None or pd.isna(text):
        return False
    t = str(text).strip().lower()
    if t in ("yes", "y", "true", "1"):
        return True
    if t in ("no", "none", "nan", "", "n/a"):
        return False
    return False


def nb_to_dict_safe(value):
    if pd.isna(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        return ast.literal_eval(value)
    except Exception:
        return {}


def nb_extract_from_at_a_glance(d, label, default=np.nan):
    facts = d.get("atAGlanceFacts", [])
    for item in facts:
        if item.get("factLabel") == label:
            return item.get("factValue", default)
    return default


def nb_parse_rating_list(rating_list):
    result = []
    for r in rating_list or []:
        raw = str(r).split("/")[0]
        if raw.lower() in ("none", "nan", ""):
            continue
        try:
            result.append(float(raw))
        except ValueError:
            continue
    return result


def nb_aggregate_schools(entry):
    schools = entry or []
    all_ratings = []
    all_distances = []
    for school in schools:
        ratings = nb_parse_rating_list(school.get("rating", []))
        all_ratings.extend(ratings)
        for d in school.get("data", {}).get("Distance", []):
            raw = str(d).replace("mi", "").strip()
            try:
                all_distances.append(float(raw))
            except ValueError:
                continue
    avg_rating = float(np.mean(all_ratings)) if all_ratings else np.nan
    avg_distance = float(np.mean(all_distances)) if all_distances else np.nan
    return avg_rating, avg_distance


def nb_to_schools_list(value):
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    try:
        return ast.literal_eval(value)
    except Exception:
        return []


# ============================================================================
# 2. NOTEBOOK-STYLE FULL PIPELINE (on a DataFrame chunk)
# ============================================================================

def notebook_pipeline(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the notebook's feature engineering on raw CSV rows."""
    df = df_raw.copy()

    # Numeric columns
    df["sqft_num"] = nb_to_number_from_string(df["sqft"])
    df["beds_num"] = nb_to_number_from_string(df["beds"])
    df["baths_num"] = nb_to_number_from_string(df["baths"])
    df["stories_num"] = nb_to_number_from_string(df["stories"])

    # Property type
    df["property_type_main"] = df["propertyType"].apply(nb_normalize_property_type)
    df["is_single_family"] = (df["property_type_main"] == "single_family").astype(int)

    # Status
    df["status_norm"] = df["status"].apply(nb_normalize_status)

    # Fireplace
    df["has_fireplace"] = df["fireplace"].apply(nb_has_fireplace_flag)

    # Pool
    pool_cols = ["private pool", "PrivatePool"]
    pool_raw = (
        df[pool_cols]
        .astype(str)
        .apply(lambda col: col.str.strip().str.lower())
    )
    has_pool_series = pool_raw.applymap(nb_pool_cell_to_bool)
    df["has_pool"] = has_pool_series.any(axis=1).astype(int)

    # homeFacts
    homefacts_dict = df["homeFacts"].apply(nb_to_dict_safe)
    df["year_built_raw"] = homefacts_dict.apply(
        lambda d: nb_extract_from_at_a_glance(d, "Year built")
    )
    df["year_built"] = pd.to_numeric(df["year_built_raw"], errors="coerce")
    df["house_age"] = REFERENCE_YEAR - df["year_built"]
    df["lotsize_raw"] = homefacts_dict.apply(
        lambda d: nb_extract_from_at_a_glance(d, "lotsize")
    )
    df["lotsize_sqft"] = (
        df["lotsize_raw"]
        .astype(str)
        .str.extract(r"([\d,\.]+)", expand=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    def _nb_has_fact_feature(value):
        if pd.isna(value):
            return 0
        text = str(value).strip().lower()
        if text in ("", "nan", "none", "no", "no data"):
            return 0
        return 1

    df["heating_raw"] = homefacts_dict.apply(
        lambda d: nb_extract_from_at_a_glance(d, "Heating")
    )
    df["cooling_raw"] = homefacts_dict.apply(
        lambda d: nb_extract_from_at_a_glance(d, "Cooling")
    )
    df["parking_raw"] = homefacts_dict.apply(
        lambda d: nb_extract_from_at_a_glance(d, "Parking")
    )
    df["has_heating"] = df["heating_raw"].apply(_nb_has_fact_feature)
    df["has_cooling"] = df["cooling_raw"].apply(_nb_has_fact_feature)
    df["has_parking"] = df["parking_raw"].apply(_nb_has_fact_feature)

    # schools
    schools_list = df["schools"].apply(nb_to_schools_list)
    school_results = schools_list.apply(nb_aggregate_schools)
    df["avg_school_rating"] = school_results.apply(lambda x: x[0])
    df["avg_school_distance"] = school_results.apply(lambda x: x[1])

    # Derived features
    total_rooms = (df["beds_num"].fillna(0) + df["baths_num"].fillna(0)).replace(0, np.nan)
    df["sqft_per_room"] = df["sqft_num"] / total_rooms
    df["is_new_construction"] = (df["house_age"] < 2).astype(int)
    df.loc[df["house_age"].isna(), "is_new_construction"] = 0

    result_cols = [
        "sqft_num", "beds_num", "baths_num", "stories_num",
        "lotsize_sqft", "house_age", "avg_school_rating",
        "avg_school_distance", "sqft_per_room",
        "is_single_family", "has_fireplace", "has_pool",
        "has_heating", "has_cooling", "has_parking",
        "is_new_construction",
        "state", "property_type_main", "status_norm",
    ]
    return df[result_cols].reset_index(drop=True)


# ============================================================================
# 3. DEPLOYMENT-STYLE PIPELINE (on same raw rows)
# ============================================================================

def deployment_pipeline(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Run the deployment _engineer_features on the same raw CSV rows."""
    items = []
    for _, row in df_raw.iterrows():
        items.append({
            "status": row.get("status"),
            "private pool": row.get("private pool"),
            "propertyType": row.get("propertyType"),
            "baths": row.get("baths"),
            "homeFacts": row.get("homeFacts"),
            "fireplace": row.get("fireplace"),
            "schools": row.get("schools"),
            "sqft": row.get("sqft"),
            "beds": row.get("beds"),
            "state": row.get("state"),
            "stories": row.get("stories"),
            "PrivatePool": row.get("PrivatePool"),
        })
    return Predictor._engineer_features(items)


# ============================================================================
# 4. UNIT TESTS for individual functions
# ============================================================================

def test_to_number():
    cases = [
        ("2900", 2900.0),
        ("1,947 sqft", 1947.0),
        ("3 Beds", 3.0),
        ("3.5", 3.5),
        ("4 Baths", 4.0),
        ("2.0", 2.0),
        (None, np.nan),
        ("", np.nan),
        ("nan", np.nan),
    ]
    print("  _to_number:")
    for inp, expected in cases:
        result = _to_number(inp)
        if pd.isna(expected):
            ok = pd.isna(result)
        else:
            ok = abs(result - expected) < 1e-9
        status = "OK" if ok else f"FAIL (got {result})"
        print(f"    {repr(inp):>20} -> {status}")


def test_normalize_status():
    cases = [
        ("Active", "active"),
        ("for sale", "active"),
        ("a active", "active"),
        ("new construction", "active"),
        ("coming soon - 03/15", "coming_soon"),
        ("recently sold (jan 2019)", "sold"),
        ("pre-foreclosure / auction", "foreclosure"),
        ("foreclosure", "foreclosure"),
        ("auction", "auction"),
        ("pending", "pending"),
        ("pending with backup offers", "pending"),
        ("under contract", "under_contract"),
        ("contingent", "contingent"),
        (None, "unknown"),
        ("", "unknown"),
    ]
    print("  _normalize_status:")
    all_ok = True
    for inp, expected in cases:
        result = _normalize_status(inp)
        nb_result = nb_normalize_status(inp)
        ok = result == expected and result == nb_result
        if not ok:
            all_ok = False
            print(f"    {repr(inp):>40} -> deploy={result}, notebook={nb_result}, expected={expected}  FAIL")
    if all_ok:
        print(f"    All {len(cases)} cases OK")


def test_normalize_property_type():
    cases = [
        ("Single Family Home", "single_family"),
        ("single-family home", "single_family"),
        ("Apartment / Condo / Townhouse", "apartment_condo_townhouse"),
        ("Multi-Family Home", "multi_family"),
        ("Mobile / Manufactured", "mobile_manufactured"),
        ("Lot/Land", "land"),
        ("Farms/Ranches", "single_family"),
        (None, "other"),
        ("", "other"),
        ("Co-op", "apartment_condo_townhouse"),
    ]
    print("  _normalize_property_type:")
    all_ok = True
    for inp, expected in cases:
        result = _normalize_property_type(inp)
        nb_result = nb_normalize_property_type(inp)
        ok = result == expected and result == nb_result
        if not ok:
            all_ok = False
            print(f"    {repr(inp):>40} -> deploy={result}, notebook={nb_result}, expected={expected}  FAIL")
    if all_ok:
        print(f"    All {len(cases)} cases OK")


def test_has_fireplace():
    cases = [
        ("Gas Logs", 1), ("yes", 1), ("Wood Burning", 1),
        ("no", 0), (None, 0), ("", 0), ("none", 0), ("nan", 0),
    ]
    print("  _has_fireplace:")
    all_ok = True
    for inp, expected in cases:
        result = _has_fireplace(inp)
        nb_result = nb_has_fireplace_flag(inp) if inp is not None else nb_has_fireplace_flag(np.nan)
        ok = result == expected and result == nb_result
        if not ok:
            all_ok = False
            print(f"    {repr(inp):>20} -> deploy={result}, notebook={nb_result}, expected={expected}  FAIL")
    if all_ok:
        print(f"    All {len(cases)} cases OK")


def test_has_pool():
    cases = [
        (("yes", None), 1),
        ((None, "yes"), 1),
        (("yes", "yes"), 1),
        ((None, None), 0),
        (("no", "no"), 0),
        (("nan", "nan"), 0),
    ]
    print("  _has_pool:")
    all_ok = True
    for (p1, p2), expected in cases:
        result = _has_pool(p1, p2)
        ok = result == expected
        if not ok:
            all_ok = False
            print(f"    ({repr(p1)}, {repr(p2)}) -> {result}, expected {expected}  FAIL")
    if all_ok:
        print(f"    All {len(cases)} cases OK")


def test_parse_homefacts():
    raw = (
        "{'atAGlanceFacts': ["
        "{'factValue': '2005', 'factLabel': 'Year built'}, "
        "{'factValue': '', 'factLabel': 'Remodeled year'}, "
        "{'factValue': '8,626 sqft', 'factLabel': 'lotsize'}, "
        "{'factValue': 'Forced Air', 'factLabel': 'Heating'}, "
        "{'factValue': 'Central', 'factLabel': 'Cooling'}, "
        "{'factValue': 'Attached Garage', 'factLabel': 'Parking'}, "
        "{'factValue': '$159/sqft', 'factLabel': 'Price/sqft'}"
        "]}"
    )
    result = _parse_homefacts(raw)
    print("  _parse_homefacts:")
    ok_age = abs(result["house_age"] - 14.0) < 1e-9
    ok_lot = abs(result["lotsize_sqft"] - 8626.0) < 1e-9
    ok_heat = result["has_heating"] == 1
    ok_cool = result["has_cooling"] == 1
    ok_park = result["has_parking"] == 1
    print(f"    house_age: {result['house_age']} (expected 14.0) {'OK' if ok_age else 'FAIL'}")
    print(f"    lotsize_sqft: {result['lotsize_sqft']} (expected 8626.0) {'OK' if ok_lot else 'FAIL'}")
    print(f"    has_heating: {result['has_heating']} (expected 1) {'OK' if ok_heat else 'FAIL'}")
    print(f"    has_cooling: {result['has_cooling']} (expected 1) {'OK' if ok_cool else 'FAIL'}")
    print(f"    has_parking: {result['has_parking']} (expected 1) {'OK' if ok_park else 'FAIL'}")

    result_none = _parse_homefacts(None)
    ok_none = (
        pd.isna(result_none["house_age"])
        and pd.isna(result_none["lotsize_sqft"])
        and result_none["has_heating"] == 0
        and result_none["has_cooling"] == 0
        and result_none["has_parking"] == 0
    )
    print(f"    None input: {'OK' if ok_none else 'FAIL'}")


def test_parse_schools():
    raw = "[{'rating': ['4', '4', '7', 'NR', '4', '7', 'NR'], 'data': {'Distance': ['1.2mi', '2.5mi']}}]"
    result = _parse_schools(raw)
    ratings = [4, 4, 7, 4, 7]
    expected_avg = float(np.mean(ratings))
    expected_dist = float(np.mean([1.2, 2.5]))
    print("  _parse_schools:")
    ok = abs(result["avg_school_rating"] - expected_avg) < 1e-9
    print(f"    avg_school_rating: {result['avg_school_rating']:.4f} (expected {expected_avg:.4f}) {'OK' if ok else 'FAIL'}")
    ok_dist = abs(result["avg_school_distance"] - expected_dist) < 1e-9
    print(f"    avg_school_distance: {result['avg_school_distance']:.4f} (expected {expected_dist:.4f}) {'OK' if ok_dist else 'FAIL'}")

    raw2 = "[{'rating': ['4/10', 'None/10', '8/10'], 'data': {}}]"
    result2 = _parse_schools(raw2)
    expected2 = float(np.mean([4, 8]))
    ok2 = abs(result2["avg_school_rating"] - expected2) < 1e-9
    print(f"    slash format: {result2['avg_school_rating']:.4f} (expected {expected2:.4f}) {'OK' if ok2 else 'FAIL'}")
    ok_dist_nan = pd.isna(result2["avg_school_distance"])
    print(f"    no distance data: {'OK' if ok_dist_nan else 'FAIL'}")

    result_none = _parse_schools(None)
    ok_none = pd.isna(result_none["avg_school_rating"]) and pd.isna(result_none["avg_school_distance"])
    print(f"    None input: {'OK' if ok_none else 'FAIL'}")


# ============================================================================
# 5. END-TO-END: compare notebook vs deployment on real CSV rows
# ============================================================================

def test_end_to_end(n_rows=500):
    if not DATA_PATH.exists():
        print(f"\n  SKIP end-to-end: {DATA_PATH} not found")
        return

    df_raw = pd.read_csv(DATA_PATH, nrows=n_rows)
    print(f"\n  End-to-end comparison on {len(df_raw)} real CSV rows:")

    nb_result = notebook_pipeline(df_raw)
    dp_result = deployment_pipeline(df_raw)

    assert list(nb_result.columns) == list(dp_result.columns), (
        f"Column mismatch!\n  notebook: {list(nb_result.columns)}\n  deploy:   {list(dp_result.columns)}"
    )

    all_ok = True
    for col in nb_result.columns:
        nb_col = nb_result[col]
        dp_col = dp_result[col]

        if nb_col.dtype in (np.float64, np.float32, float):
            both_nan = nb_col.isna() & dp_col.isna()
            neither_nan = nb_col.notna() & dp_col.notna()
            nan_mismatch = nb_col.isna() != dp_col.isna()
            if nan_mismatch.any():
                n_bad = nan_mismatch.sum()
                all_ok = False
                print(f"    {col:>25}: NaN pattern differs in {n_bad} rows  FAIL")
                continue
            if neither_nan.any():
                max_diff = (nb_col[neither_nan] - dp_col[neither_nan]).abs().max()
                if max_diff > 1e-9:
                    all_ok = False
                    print(f"    {col:>25}: max numeric diff = {max_diff:.2e}  FAIL")
                    continue
            print(f"    {col:>25}: OK (numeric, max_diff~0)")
        else:
            mismatches = nb_col.fillna("__NA__") != dp_col.fillna("__NA__")
            if mismatches.any():
                n_bad = mismatches.sum()
                all_ok = False
                idx = mismatches.idxmax()
                print(f"    {col:>25}: {n_bad} mismatches  FAIL  (first at row {idx}: nb={nb_col[idx]!r}, dp={dp_col[idx]!r})")
            else:
                print(f"    {col:>25}: OK (categorical, 0 mismatches)")

    if all_ok:
        print("  [PASS] All columns match perfectly.")
    else:
        print("  [FAIL] Some columns differ -- see details above.")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("UNIT TESTS")
    print("=" * 60)
    test_to_number()
    test_normalize_status()
    test_normalize_property_type()
    test_has_fireplace()
    test_has_pool()
    test_parse_homefacts()
    test_parse_schools()

    print("\n" + "=" * 60)
    print("END-TO-END PIPELINE COMPARISON")
    print("=" * 60)
    test_end_to_end(n_rows=10000)

    print("\nDone.")
