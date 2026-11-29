"""CLI: create the SQLite schema and register the current model metadata."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src import database  # noqa: E402


def main() -> int:
    config.configure_logging()
    config.ensure_runtime_dirs()

    database.initialize_database()
    print(f"SQLite database ready: {config.DB_PATH}")
    print("Tables ensured: model_runs, predictions, app_events")

    if config.MODEL_METADATA_PATH.exists():
        with open(config.MODEL_METADATA_PATH, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        database.upsert_model_run(metadata)
        print(f"Registered model version: {metadata['model_version']}")
    else:
        print(
            "Model metadata not found; run scripts/train_model.py before "
            "starting the application.",
            file=sys.stderr,
        )
        return 1

    database.insert_event(
        event_type="STARTUP",
        severity="INFO",
        message="Database initialised by scripts/init_db.py.",
    )
    print(f"Stored predictions: {database.count_predictions()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
