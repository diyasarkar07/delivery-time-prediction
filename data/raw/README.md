# Raw dataset (`data/raw/`)

This folder holds the **immutable** raw source file. Nothing in the project
ever edits or overwrites it - `scripts/prepare_data.py` only reads it and
hashes it.

## Dataset used by this build

| Item | Value |
| --- | --- |
| Title | India Food Delivery Time Prediction |
| Canonical source | https://www.kaggle.com/datasets/changlechangsu/india-food-delivery-time-prediction |
| Licence note | The Kaggle listing states an MIT licence. |
| File in this folder | `archive.zip` (the download exactly as distributed) |
| Archive member | `India-Food-Delivery-Time-Prediction.txt` - a JSON array of 41,953 delivery records |
| Archive SHA-256 | `4887f65e0c8bd623a151202e96624095cc20579e8d889dd5ca5aa3bccd0e815e` |
| Member SHA-256 | `25a4d62cc3df0f26112461af81f7a2ad022ca39256f08f8ce94507fd580d2de5` |
| Rows | 41,953 |

The pipeline reads the dataset in any of three equivalent forms carrying the
same 20-field schema:

* the downloaded **`.zip`** archive as-is, holding a single data file
  (what this build uses - nothing has to be extracted by hand);
* an extracted **`.csv`**;
* an extracted **`.json`** / **`.txt`** JSON array.

All three produce a byte-identical processed CSV
(`7bbad66ea277056c669299dea3e1cab8f3cecad034f5ffe7b53abcc89d0dde23`), which is
covered by an automated test. The archive is only ever opened for reading; it
is never extracted into the repository or modified.

## How to re-acquire the file

1. Open the Kaggle dataset page above and sign in with a Kaggle account.
2. Download the dataset archive.
3. Place it in this folder as `archive.zip`. Do not extract it, and do not
   open it in Excel or any other editor - the pipeline reads the archive
   directly.
4. Re-run preprocessing and training so hashes and reports are regenerated:

   ```
   python scripts/prepare_data.py --input data/raw/archive.zip \
       --output data/processed/deliveries_clean.csv
   python scripts/train_model.py --data data/processed/deliveries_clean.csv
   ```

## Required raw fields

`ID`, `Restaurant_latitude`, `Restaurant_longitude`,
`Delivery_location_latitude`, `Delivery_location_longitude`, and the delivery
time target `Time_taken (min)` or `Time_taken(min)`.

If any of these is missing, `scripts/prepare_data.py` exits with a non-zero
status and names the missing column - it never guesses or writes a partial
processed file.

## Git policy

`.gitignore` excludes `data/raw/*.zip`, `*.csv`, `*.json` and `*.txt` so the
source data is not redistributed through this repository. Anyone cloning the project
re-downloads it using the instructions above.
