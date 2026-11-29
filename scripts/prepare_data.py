"""CLI: transform the raw delivery dataset into the processed analytical CSV.

Usage:
    python scripts/prepare_data.py --input data/raw/<raw file> \
        --output data/processed/deliveries_clean.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data_processing import (  # noqa: E402
    SchemaError,
    build_quality_report,
    load_raw_dataframe,
    preprocess,
    sha256_of_file,
    write_processed_csv,
    write_quality_report,
)

LOGGER = logging.getLogger("dtps.prepare_data")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean the raw delivery dataset and derive distance_km."
    )
    parser.add_argument("--input", required=True, help="Path to the raw dataset file.")
    parser.add_argument(
        "--output",
        default=str(config.PROCESSED_DATA_PATH),
        help="Path of the processed CSV to write.",
    )
    parser.add_argument(
        "--report",
        default=str(config.DATA_QUALITY_PATH),
        help="Path of the data-quality JSON report to write.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    config.configure_logging()
    args = parse_args(argv)

    raw_path = Path(args.input)
    LOGGER.info("Reading raw dataset: %s", raw_path)

    try:
        source_sha256 = sha256_of_file(raw_path)  # hashed before transformation
        raw_frame = load_raw_dataframe(raw_path)
        result = preprocess(raw_frame)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except SchemaError as exc:
        print(f"SCHEMA ERROR: {exc}", file=sys.stderr)
        return 3

    if result.processed_rows == 0:
        print(
            "ERROR: preprocessing accepted 0 rows; processed file not written.",
            file=sys.stderr,
        )
        return 4

    processed_sha256 = write_processed_csv(result.processed, args.output)
    report = build_quality_report(
        result=result,
        source_path=raw_path,
        source_sha256=source_sha256,
        processed_sha256=processed_sha256,
    )
    write_quality_report(report, args.report)

    print("DTPS preprocessing complete")
    print(f"  source file        : {raw_path}")
    print(f"  source rows        : {result.source_rows}")
    print(f"  accepted rows      : {result.processed_rows}")
    print(f"  rejected rows      : {result.rejected_rows}")
    for reason, count in result.rejection_counts.items():
        print(f"      {reason:<24}: {count}")
    print(f"  processed CSV      : {args.output}")
    print(f"  quality report     : {args.report}")
    print(f"  source SHA-256     : {source_sha256}")
    print(f"  processed SHA-256  : {processed_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
