"""Raw-to-canonical transformation functions (SRS Section 5).

The functions here are deliberately pure and reusable so both
``scripts/prepare_data.py`` and the automated tests exercise the same code.
The raw source file is never modified or overwritten.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CRITICAL_RAW_COLUMNS,
    DATASET_SOURCE_URL,
    PIPELINE_VERSION,
    PROCESSED_COLUMNS,
    TARGET_ALIASES,
)
from src.distance import haversine_km, is_valid_latitude, is_valid_longitude

CANONICAL_TARGET = "delivery_time_min"

# Raw target values in the published dataset are written as "(min) 24".
# Stripping that unit prefix is a deterministic text normalisation, not a
# value change: the numeric content of the field is preserved exactly.
_TARGET_PREFIX_RE = re.compile(r"^\(?\s*min\s*\)?\s*", flags=re.IGNORECASE)


class SchemaError(ValueError):
    """Raised when the raw file does not satisfy the SRS Section 4.2 contract."""


@dataclass
class PreprocessingResult:
    """Outcome of a preprocessing run."""

    processed: pd.DataFrame
    source_rows: int
    rejection_counts: dict[str, int] = field(default_factory=dict)

    @property
    def processed_rows(self) -> int:
        return int(len(self.processed))

    @property
    def rejected_rows(self) -> int:
        return int(sum(self.rejection_counts.values()))


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def sha256_of_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_from_bytes(member_name: str, payload: bytes) -> pd.DataFrame:
    """Build a data frame from raw file bytes, dispatching on the extension."""
    suffix = Path(member_name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=True)
    if suffix in {".json", ".txt"}:
        records = json.loads(payload.decode("utf-8"))
        if not isinstance(records, list):
            raise SchemaError(
                f"{member_name}: expected a JSON array of delivery records, "
                f"found {type(records).__name__}."
            )
        return pd.DataFrame(records)
    raise SchemaError(
        f"Unsupported raw file type '{suffix}' in {member_name}. Provide the "
        "dataset as .csv or as a .json/.txt array of delivery records."
    )


def _data_members(archive: zipfile.ZipFile) -> list[str]:
    """Return the data files inside a raw archive, ignoring packaging noise."""
    members = []
    for info in archive.infolist():
        name = info.filename
        if info.is_dir():
            continue
        if name.startswith("__MACOSX/") or Path(name).name.startswith("."):
            continue
        members.append(name)
    return members


def load_raw_dataframe(path: str | Path) -> pd.DataFrame:
    """Load the raw delivery dataset without modifying the source file.

    The approved Kaggle download is distributed as a records container.  Three
    equivalent forms of the same 20-field schema are accepted:

    * the downloaded ``.zip`` archive exactly as it comes from the source,
      holding a single data member;
    * an extracted ``.csv`` file;
    * an extracted ``.json`` / ``.txt`` file holding a JSON array of records.

    The file is only ever opened for reading.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")

    if path.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(path) as archive:
                members = _data_members(archive)
                if len(members) != 1:
                    raise SchemaError(
                        f"{path.name}: expected exactly one data file inside the "
                        f"archive, found {len(members)}: {sorted(members)}. "
                        "Extract the delivery dataset and pass that file directly."
                    )
                payload = archive.read(members[0])
        except zipfile.BadZipFile as exc:
            raise SchemaError(f"{path.name} is not a readable ZIP archive.") from exc
        return _frame_from_bytes(members[0], payload)

    return _frame_from_bytes(path.name, path.read_bytes())


# ---------------------------------------------------------------------------
# Transformation steps
# ---------------------------------------------------------------------------
def normalise_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace from column labels (SRS 5.2 step 2)."""
    out = frame.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def resolve_target_column(columns) -> str:
    """Return the raw column that holds the delivery-time target."""
    available = {str(c).strip() for c in columns}
    for alias in TARGET_ALIASES:
        if alias in available:
            return alias
    raise SchemaError(
        "No approved delivery-time target column found. Expected one of: "
        + ", ".join(repr(a) for a in TARGET_ALIASES)
        + f". Columns present: {sorted(available)}"
    )


def check_critical_columns(frame: pd.DataFrame) -> str:
    """Validate the raw schema; return the resolved target column name.

    Raises ``SchemaError`` naming every missing critical column so the CLI can
    fail with an actionable message instead of guessing (SRS ING-03).
    """
    present = set(frame.columns)
    missing = [c for c in CRITICAL_RAW_COLUMNS if c not in present]
    if missing:
        raise SchemaError(
            "Raw file is missing required column(s): " + ", ".join(missing)
        )
    return resolve_target_column(frame.columns)


def _clean_target_text(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.str.replace(_TARGET_PREFIX_RE, "", regex=True).str.strip()


def preprocess(frame: pd.DataFrame) -> PreprocessingResult:
    """Run the deterministic preprocessing sequence of SRS Section 5.2."""
    source_rows = int(len(frame))
    rejections: dict[str, int] = {
        "missing_critical_value": 0,
        "invalid_gps": 0,
        "invalid_target": 0,
        "invalid_distance": 0,
        "exact_duplicate_rows": 0,
        "duplicate_id_conflict": 0,
    }

    work = normalise_column_names(frame)
    target_column = check_critical_columns(work)

    # Step 3 - traceability back to the raw row (1-based, after the header).
    work = work.reset_index(drop=True)
    work["source_row_number"] = np.arange(1, len(work) + 1, dtype="int64")

    # Step 7a - exact duplicate raw rows: keep the first occurrence.
    payload_columns = [c for c in work.columns if c != "source_row_number"]
    duplicate_mask = work.duplicated(subset=payload_columns, keep="first")
    rejections["exact_duplicate_rows"] = int(duplicate_mask.sum())
    work = work.loc[~duplicate_mask].copy()

    # Step 4 - trim identifiers and target text; canonicalise the target alias.
    canonical = pd.DataFrame(index=work.index)
    canonical["delivery_id"] = work["ID"].astype("string").str.strip()
    canonical["source_row_number"] = work["source_row_number"].astype("int64")
    canonical["restaurant_latitude"] = work["Restaurant_latitude"]
    canonical["restaurant_longitude"] = work["Restaurant_longitude"]
    canonical["delivery_latitude"] = work["Delivery_location_latitude"]
    canonical["delivery_longitude"] = work["Delivery_location_longitude"]
    canonical[CANONICAL_TARGET] = _clean_target_text(work[target_column])

    # Step 5 - numeric coercion; unparsable values become missing.
    numeric_columns = [
        "restaurant_latitude",
        "restaurant_longitude",
        "delivery_latitude",
        "delivery_longitude",
        CANONICAL_TARGET,
    ]
    for column in numeric_columns:
        canonical[column] = pd.to_numeric(canonical[column], errors="coerce").astype(
            "float64"
        )

    # Missing critical values (blank id or unparsable coordinates).
    missing_mask = (
        canonical["delivery_id"].isna()
        | (canonical["delivery_id"].fillna("") == "")
        | canonical[
            [
                "restaurant_latitude",
                "restaurant_longitude",
                "delivery_latitude",
                "delivery_longitude",
            ]
        ].isna().any(axis=1)
    )
    rejections["missing_critical_value"] = int(missing_mask.sum())
    canonical = canonical.loc[~missing_mask].copy()

    # Step 6 - coordinate range validation, zero coordinates rejected.
    gps_valid = (
        is_valid_latitude(canonical["restaurant_latitude"].to_numpy())
        & is_valid_longitude(canonical["restaurant_longitude"].to_numpy())
        & is_valid_latitude(canonical["delivery_latitude"].to_numpy())
        & is_valid_longitude(canonical["delivery_longitude"].to_numpy())
    )
    rejections["invalid_gps"] = int((~gps_valid).sum())
    canonical = canonical.loc[gps_valid].copy()

    # Step 7b - duplicate delivery_id with conflicting critical values.
    conflict_columns = [
        "restaurant_latitude",
        "restaurant_longitude",
        "delivery_latitude",
        "delivery_longitude",
        CANONICAL_TARGET,
    ]
    if not canonical.empty:
        distinct_per_id = (
            canonical.drop_duplicates(subset=["delivery_id"] + conflict_columns)
            .groupby("delivery_id", dropna=False)
            .size()
        )
        conflicting_ids = set(distinct_per_id.index[distinct_per_id > 1])
        if conflicting_ids:
            conflict_mask = canonical["delivery_id"].isin(conflicting_ids)
            rejections["duplicate_id_conflict"] = int(conflict_mask.sum())
            canonical = canonical.loc[~conflict_mask].copy()
        # Non-conflicting repeats of the same id keep the first occurrence.
        repeat_mask = canonical.duplicated(subset=["delivery_id"], keep="first")
        if bool(repeat_mask.any()):
            rejections["exact_duplicate_rows"] += int(repeat_mask.sum())
            canonical = canonical.loc[~repeat_mask].copy()

    # Step 8 - Haversine distance.
    canonical["distance_km"] = haversine_km(
        canonical["restaurant_latitude"].to_numpy(),
        canonical["restaurant_longitude"].to_numpy(),
        canonical["delivery_latitude"].to_numpy(),
        canonical["delivery_longitude"].to_numpy(),
    )

    # Step 9 - reject missing, non-finite or non-positive distances.
    distance_valid = np.isfinite(canonical["distance_km"].to_numpy()) & (
        canonical["distance_km"].to_numpy() > 0.0
    )
    rejections["invalid_distance"] = int((~distance_valid).sum())
    canonical = canonical.loc[distance_valid].copy()

    # Step 10 - reject missing, non-finite or non-positive delivery times.
    target_valid = np.isfinite(canonical[CANONICAL_TARGET].to_numpy()) & (
        canonical[CANONICAL_TARGET].to_numpy() > 0.0
    )
    rejections["invalid_target"] = int((~target_valid).sum())
    canonical = canonical.loc[target_valid].copy()

    # Step 11 - exactly the canonical processed columns, in order.
    processed = canonical.loc[:, list(PROCESSED_COLUMNS)].reset_index(drop=True)
    processed["delivery_id"] = processed["delivery_id"].astype("string")

    return PreprocessingResult(
        processed=processed,
        source_rows=source_rows,
        rejection_counts=rejections,
    )


def write_processed_csv(frame: pd.DataFrame, path: str | Path) -> str:
    """Write the processed CSV without an index column and return its hash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return sha256_of_file(path)


def build_quality_report(
    result: PreprocessingResult,
    source_path: str | Path,
    source_sha256: str,
    processed_sha256: str,
) -> dict:
    """Assemble the data-quality report described in SRS Section 5.4."""
    return {
        "source_url": DATASET_SOURCE_URL,
        "source_filename": Path(source_path).name,
        "source_sha256": source_sha256,
        "processed_sha256": processed_sha256,
        "source_rows": result.source_rows,
        "processed_rows": result.processed_rows,
        "rejected_rows": result.rejected_rows,
        "rejection_counts": result.rejection_counts,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
    }


def write_quality_report(report: dict, path: str | Path) -> None:
    """Persist the data-quality report as formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
