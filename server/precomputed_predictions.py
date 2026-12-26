from typing import Optional

import numpy as np
import pandas as pd

import parcel_lookup
from models import ParcelMatch

DAYS_PER_MONTH = 30.44  # same day/month convention as the housing-capacity pipeline


def filter_parcels(
    archetype: str,
    budget_usd: float,
    timeframe_months: float,
    community: Optional[str] = None,
    limit: int = 200,
) -> list[ParcelMatch]:
    """Filters the real predictions frame in place. budget_usd is matched against
    permit_fee (a fee floor, not full construction cost — see data/README.md)."""
    df = parcel_lookup.get_dataframe()
    mask = (
        (df["archetype"] == archetype)
        & (df["permit_fee"] <= budget_usd)
        & (df["median_days"] <= timeframe_months * DAYS_PER_MONTH)
    )
    if community:
        mask &= df["situs_community"] == community.strip()

    # Sort row numbers by fee and copy only the rows returned. df[mask] would
    # copy every column of every match first: a ~100 MB spike for a broad
    # query, which a 512 MB host can't absorb.
    rows = np.flatnonzero(mask.to_numpy())
    fees = df["permit_fee"].to_numpy()[rows]
    top = rows[np.argsort(fees, kind="quicksort")[:limit]]
    matches = df.iloc[top][["apn", "archetype", "median_days", "permit_fee", "prob_issued_365d"]]

    return [
        ParcelMatch(
            apn=row.apn,
            archetype=row.archetype,
            median_days=row.median_days,
            permit_fee_usd=row.permit_fee,
            prob_issued_365d=None if pd.isna(row.prob_issued_365d) else float(row.prob_issued_365d),
        )
        for row in matches.itertuples(index=False)
    ]
