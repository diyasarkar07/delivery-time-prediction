"""CLI: create a consistent copy of the SQLite history file.

Uses the SQLite online backup API so the copy is safe even if another
connection is active (SRS DB-08).
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Back up the DTPS SQLite database.")
    parser.add_argument("--source", default=str(config.DB_PATH))
    parser.add_argument(
        "--dest",
        default="",
        help="Destination file. Defaults to a timestamped copy beside the source.",
    )
    args = parser.parse_args(argv)

    source = Path(args.source)
    if not source.exists():
        print(f"ERROR: database not found: {source}", file=sys.stderr)
        return 2

    if args.dest:
        destination = Path(args.dest)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = source.with_name(f"{source.stem}_backup_{stamp}.db")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(source) as src_conn, sqlite3.connect(destination) as dst_conn:
        src_conn.backup(dst_conn)

    print(f"Backup written: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
