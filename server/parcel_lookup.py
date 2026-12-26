import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path(__file__).parent.parent / "data"
PREDICTIONS_PATH = DATA_DIR / "predictions.parquet"
META_PATH = DATA_DIR / "predictions_meta.json"

ARCHETYPES = ["adu", "duplex", "3_4_unit", "5plus"]

# Parcel-level (identical across an apn's 4 archetype rows).
CONTEXT_COLS = [
    "zone",
    "nucleus_use_cd",
    "situs_community",
    "situs_zip",
    "lot_sqft",
    "existing_units",
    "coastal_zone",
    "in_coastal_overlay",
    "coastal_deferred_certification",
    "adu_eligible",
    "sb9_eligible",
]
CAPACITY_COLS = [
    "cap_base",
    "cap_adu",
    "cap_jadu",
    "cap_sb9",
    "cap_total",
    "delta_units",
    "cap_adu_bonus_max",
    "delta_units_with_bonus",
]
# Archetype-level (varies per apn x archetype row).
# Maps source Parquet column -> response key (permit_fee -> permit_fee_usd
# matches models.ArchetypePrediction; a plain column-name loop would silently
# drop the fee since Pydantic ignores unrecognized kwargs).
PREDICTION_COLS = {
    "median_days": "median_days",
    "prob_issued_180d": "prob_issued_180d",
    "prob_issued_365d": "prob_issued_365d",
    "permit_fee": "permit_fee_usd",
    "owes_dif": "owes_dif",
}


def _clean(value: Any) -> Any:
    """Converts pandas/NumPy missing sentinels and blank fixed-width strings to
    None, and NumPy scalars to native Python types, so responses are valid JSON."""
    if pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if hasattr(value, "item"):
        return value.item()
    return value


# Memory is what decides where this can be hosted (see DEPLOYMENT.md): read
# naively, pandas makes a Python object of every string, and the server peaked
# above 1.6 GB. Instead, string columns are read as Arrow dictionaries, which
# arrive as categoricals without that intermediate, and whole-number floats
# become float32 (all far below 2**24, so exact). lot_sqft and permit_fee have
# fractions and stay float64. Together with keeping a single copy of the
# frame, this keeps the process under the 512 MB of free hosting tiers.
STRING_COLS = ["apn", "archetype", "zone", "nucleus_use_cd", "situs_community", "situs_zip", "coastal_zone"]
FLOAT32_COLS = CAPACITY_COLS + ["median_days"]


def _strip_categories(col: pd.Series) -> pd.Series:
    """str.strip on a categorical's categories rather than its 1.5M values,
    merging any categories that become equal."""
    stripped = pd.Index(col.cat.categories.str.strip())
    unique = stripped.unique()
    remap = np.append(unique.get_indexer(stripped), -1)  # -1 keeps missing values missing
    return pd.Series(pd.Categorical.from_codes(remap[col.cat.codes], unique), index=col.index)


def _load() -> pd.DataFrame:
    # Column by column, so peak memory is the frame plus one Arrow column
    # rather than the frame plus the whole table.
    columns = {}
    for name in pq.read_schema(PREDICTIONS_PATH).names:
        table = pq.read_table(PREDICTIONS_PATH, columns=[name], read_dictionary=STRING_COLS)
        columns[name] = table.column(0).to_pandas()
        if name in FLOAT32_COLS:
            columns[name] = columns[name].astype("float32")
        del table
        pa.default_memory_pool().release_unused()
    df = pd.DataFrame(columns, copy=False)
    del columns

    df["situs_community"] = _strip_categories(df["situs_community"])
    for col in STRING_COLS:
        # Arrow keeps encounter order; sorted categories make code order match
        # string order, which get_all_apns and the lookup below rely on.
        df[col] = df[col].cat.reorder_categories(df[col].cat.categories.sort_values())

    # The export is already sorted this way; sorting copies the whole frame,
    # so only do it if a regenerated file isn't.
    keys = df["apn"].cat.codes.to_numpy().astype(np.int64) * 8 + df["archetype"].cat.codes.to_numpy()
    if not (np.diff(keys) >= 0).all():
        df = df.sort_values(["apn", "archetype"], ignore_index=True)
    return df


# One frame serves both /search (vectorized filters) and /parcel-detail. Sorted
# by apn, an apn's 4 rows are contiguous, so a lookup is a binary search over
# the apn category codes instead of a second, indexed copy of the frame.
_df = _load()
_apns = _df["apn"].cat.categories
_apn_codes = _df["apn"].cat.codes.to_numpy()

with open(META_PATH, encoding="utf-8") as f:
    MODEL_INFO: dict[str, Any] = json.load(f)


def get_dataframe() -> pd.DataFrame:
    """Full predictions frame (one row per apn x archetype), for /search to filter."""
    return _df


def get_parcel(apn: str) -> Optional[dict[str, Any]]:
    """Merged parcel context + capacity + all 4 archetypes' predictions for one apn."""
    code = _apns.get_indexer([apn])[0]
    if code < 0:
        return None
    start, end = np.searchsorted(_apn_codes, [code, code + 1])
    rows = _df.iloc[start:end]

    first = rows.iloc[0]
    context = {col: _clean(first[col]) for col in CONTEXT_COLS}
    capacity = {col: _clean(first[col]) for col in CAPACITY_COLS}
    predictions = {
        row["archetype"]: {key: _clean(row[col]) for col, key in PREDICTION_COLS.items()}
        for _, row in rows.iterrows()
    }
    return {"apn": apn, "parcel": context, "capacity": capacity, "predictions": predictions}


def get_all_apns() -> list[str]:
    return list(_apns)


def iter_all_parcels():
    """Yields one merged parcel dict per apn. Callers needing a bounded export
    should itertools.islice this rather than materializing all 393,755 parcels."""
    for apn in get_all_apns():
        yield get_parcel(apn)
