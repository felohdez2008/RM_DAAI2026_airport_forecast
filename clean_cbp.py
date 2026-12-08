"""
---------------------------------------------------------------------------------
-- Script name: clean_cbp.py
-- Description: Turn raw CBP Airport Wait Times files (https://awt.cbp.gov) into
--              one tidy hourly table.
-- Step of the pipeline: 1
------------------------------------ Inputs -------------------------------------
-- Raw CVS export files from CBP, in one folder, by default: data/raw
--  - One row = one airport terminal, one date, one hour. The hour is the hour the
--    FLIGHT ARRIVED, in the airport's local time. Passengers are counted in the
--    hour their flight arrived, not the hour they reached passport control.
--  - Hours with no arriving flight are not in the export at all.
--  - total passengers = passengers in the seven wait bands + excluded passengers.
--  - total passengers = US citizens + non-US citizens.
------------------------------------ Outputs ------------------------------------
-- Default output folder: data/processed
-- Files:
--  - cbp_clean.csv           one row per airport-terminal-hour that CBP reported
--  - cbp_hourly_grid.csv     the same data on a complete 24-hours-a-day grid
--  - cbp_quality_report.txt  counts for the data-quality part of the report
-------------------------------- Run Params -------------------------------------
-- input : relative folder to get the raw data.
-- output : relative folder to write the clean data.
-- airport : 3 letter code of a specific airport to run.
---------------------------------------------------------------------------------
"""
from pathlib import Path
import argparse
import pandas as pd

"""
---------------------------------------------------------------------------------
-- 1. Column name standardization and usage:
-- Before looking a name up here we lower-case it and remove spaces and
-- underscores, so "Flight Date", "FlightDate" and "flight_date" all become
-- "flightdate".
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
COLUMN_NAMES = {
    # where and when
    "airport": "airport",
    "airportcode": "airport",
    "airportname": "airport_name",
    "flightdate": "date",
    "hourrange": "hour_range",
    "iata": "airport",
    "name": "airport_name",
    "siteid": "site_id",
    "terminal": "terminal",
    "terminalname": "terminal",
    # passenger counts
    "excludedpassengercount": "passengers_excluded",
    "globalentrycount": "passengers_global_entry",
    "globalentrypassengercount": "passengers_global_entry",
    "nonusapassengercount": "passengers_non_us",
    "nonuscitizencount": "passengers_non_us",
    "totalpassengercount": "passengers_total",
    "totalpassengers": "passengers_total",
    "usapassengercount": "passengers_us",
    "uscitizencount": "passengers_us",
    # wait times in minutes
    "averagewait": "wait_avg",
    "avgwait": "wait_avg",
    "maxwait": "wait_max",
    "nonusapassengeraveragewait": "wait_non_us_avg",
    "nonusapassengermaxwait": "wait_non_us_max",
    "nonuscitizenavgwait": "wait_non_us_avg",
    "nonuscitizenmaxwait": "wait_non_us_max",
    "usapassengeraveragewait": "wait_us_avg",
    "usapassengermaxwait": "wait_us_max",
    "uscitizenavgwait": "wait_us_avg",
    "uscitizenmaxwait": "wait_us_max",
    # number of passengers processed within each wait band (minutes)
    "average015passengercount": "band_0_15",
    "average121passengercount": "band_121_plus",
    "average1630passengercount": "band_16_30",
    "average3145passengercount": "band_31_45",
    "average4660passengercount": "band_46_60",
    "average6190passengercount": "band_61_90",
    "average91120passengercount": "band_91_120",
    # flights and staffing
    "boothsused": "booths",
    "flightcount": "flights",
    # last updated information
    "lastupdated": "source_updated_at",
    "scrapedat": "source_updated_at",
}

# We rebuild the hour ourselves from hour_range
IGNORED_COLUMNS = {"hourofday"}

# A file must have these to count as a CBP wait-time table.
REQUIRED_COLUMNS = ["airport", "terminal", "date", "hour_range", "passengers_total"]

BAND_COLUMNS = ["band_0_15", "band_16_30", "band_31_45", "band_46_60",
                "band_61_90", "band_91_120", "band_121_plus"]

# Counts: in the hourly grid these become 0 in hours with no arriving flight.
COUNT_COLUMNS = ["passengers_total", "passengers_us", "passengers_non_us",
                 "passengers_global_entry", "passengers_excluded", "flights"] + BAND_COLUMNS

# Measured only when there were flights. In the hourly grid these stay empty.
WAIT_COLUMNS = ["wait_avg", "wait_max", "wait_us_avg", "wait_us_max",
                "wait_non_us_avg", "wait_non_us_max"]

NUMBER_COLUMNS = COUNT_COLUMNS + WAIT_COLUMNS + ["booths"]

ID_COLUMNS = ["airport", "airport_name", "terminal", "site_id"]

# One row is identified by these three columns.
KEY = ["airport", "terminal", "datetime"]

FINAL_COLUMNS = (["airport", "airport_name", "terminal", "site_id", "datetime", "date", "hour"]
                 + NUMBER_COLUMNS
                 + ["check_bands_add_up", "check_citizens_add_up", "source_updated_at", "source_file"])
"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 2. Reading the raw files.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def find_raw_files(input_folder : str) -> list:
    """
    Reads every .csv, .xlsx and .parquet file in the folder and its sub-folders.
    It can read those types of files because of the different data sources that
    can be analysed or procesed.    
    """
    files = [p for p in Path(input_folder).rglob("*")
             if p.suffix.lower() in (".csv", ".xlsx", ".parquet") and not p.name.startswith("~$")]
    return sorted(files)


def read_raw_file(path : str) -> pd.DataFrame:
    """
    Reads one file exactly as it is and transforms it into a Pandas DataFrame.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype = str, keep_default_na = False, na_values = [""], low_memory = False)
    if suffix == ".xlsx":
        return pd.read_excel(path)
    return pd.read_parquet(path)


def simplify(name : str) -> str:
    """
    Simplifies or standardizes the column names. It applies a lowercase function and
    replaces both spaces and underscores.
    """
    return str(name).lower().replace(" ", "").replace("_", "")


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 2. Parsing the file into the common layout.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def parse_dates(column):
    """
    Returns real dates, whatever the file used.
    Used because CSV exports from the CBP web write 2026-11-19, and Excel exports
    store the date as a plain number of days since 1899-12-30 , so those need
    their own conversion.
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        return column.dt.normalize()
    as_number = pd.to_numeric(column, errors = "coerce")
    is_excel_day_number = as_number.between(20000, 80000)
    from_text = pd.to_datetime(column.where(~is_excel_day_number), errors = "coerce")
    from_number = pd.to_datetime(as_number.where(is_excel_day_number),
                                 unit = "D", origin = "1899-12-30", errors = "coerce")
    return from_text.fillna(from_number).dt.normalize()


def to_numbers(column):
    """
    Transform text or mixed values to numbers.
    Returns (numbers, how many cells could not be read).
    """
    as_text = column.astype("string").str.strip().str.replace(",", "", regex=False)
    numbers = pd.to_numeric(as_text, errors="coerce")
    unreadable = int((numbers.isna() & as_text.notna() & (as_text != "")).sum())
    if (numbers.dropna() % 1 == 0).all():
        numbers = numbers.astype("Int64")
    return numbers, unreadable


def standardise(raw, source_file):
    """
    Renames columns, fixes types and builds the hourly timestamp for one raw file.
    Returns (table, notes). table is None if the file is not a CBP wait-time table.
    """
    notes = []
    new_names, unknown = {}, []
    for old_name in raw.columns:
        key = simplify(old_name)
        if key in COLUMN_NAMES:
            new_names[old_name] = COLUMN_NAMES[key]
        elif key not in IGNORED_COLUMNS:
            unknown.append(str(old_name))
    table = raw.rename(columns=new_names)[list(new_names.values())].copy()
    if unknown:
        notes.append(f"INFO: Columns not used: {', '.join(unknown)}")

    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        notes.append(f"INFO: Skipped, missing columns: {', '.join(missing)}")
        return None, notes

    for column in ID_COLUMNS + NUMBER_COLUMNS + ["source_updated_at"]:
        if column not in table.columns:
            table[column] = pd.NA

    # Text columns: remove spaces, airport codes in capital letters.
    for column in ID_COLUMNS + ["hour_range"]:
        table[column] = table[column].astype("string").str.strip()
    table["airport"] = table["airport"].str.upper()
    # Manage missing terminal names.
    table["terminal"] = table["terminal"].fillna("(no terminal name)")

    # Datetime columns.
    table["date"] = parse_dates(table["date"])
    hour_text = table["hour_range"].str.extract(r"^(\d{2})\d{2}\s*-\s*\d{4}$")[0]
    table["hour"] = pd.to_numeric(hour_text, errors="coerce")

    unusable = table["date"].isna() | table["hour"].isna() | ~table["hour"].between(0, 23)
    if unusable.any():
        notes.append(f"INFO: Dropped {int(unusable.sum())} rows with an unreadable date or hour")
        table = table[~unusable].copy()

    table["hour"] = table["hour"].astype("Int64")
    # Local airport time with no time-zone conversion, because that is how CBP reports it.
    table["datetime"] = table["date"] + pd.to_timedelta(table["hour"].astype(int), unit="h")

    # Numerical columns.
    for column in NUMBER_COLUMNS:
        table[column], unreadable = to_numbers(table[column])
        if unreadable:
            notes.append(f"INFO: {unreadable} unreadable numerical cells in {column} set to empty.")

    # Managing duplicates: keep the newest row when needed. CBP gives no time zone for LastUpdated, so is treated as a UTC.
    table["source_updated_at"] = pd.to_datetime(table["source_updated_at"], errors = "coerce", utc = True)
    table["source_file"] = source_file
    return table, notes


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 4. Managing duplicates.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def remove_duplicates(table):
    """
    Keeps one row per airport, terminal and hour.

    Exports with overlapping dates repeat rows, and the Hugging Face copy
    repeats what the official export has. When the same hour shows up more than
    once we keep the most complete row and, between equally complete rows, the
    one the source updated last.
    """
    is_repeat = table.duplicated(KEY, keep=False)
    different_totals = (table[is_repeat].groupby(KEY)["passengers_total"].nunique(dropna=False) > 1)
    stats = {"rows_before": len(table),
             "hours_seen_more_than_once": int(table[is_repeat].drop_duplicates(KEY).shape[0]),
             "of_which_totals_disagree": int(different_totals.sum())}

    table = table.copy()
    table["_filled_cells"] = table[NUMBER_COLUMNS + ["site_id"]].notna().sum(axis=1)
    table = (table.sort_values(KEY + ["_filled_cells", "source_updated_at"], na_position="first")
                  .drop_duplicates(KEY, keep="last")
                  .drop(columns="_filled_cells")
                  .reset_index(drop=True))
    stats["rows_after"] = len(table)
    return table, stats


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 5. Quality checks and rows flags.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def add_quality_checks(table):
    """
    Adds two True/False columns to use as quality markers.
    Empty means the source did not give enough to check.
    """
    table = table.copy()
    bands = table[BAND_COLUMNS]
    can_check = bands.notna().all(axis=1) & table["passengers_excluded"].notna()
    adds_up = bands.sum(axis=1) + table["passengers_excluded"] == table["passengers_total"]
    table["check_bands_add_up"] = adds_up.astype("boolean").where(can_check)

    can_check = table["passengers_us"].notna() & table["passengers_non_us"].notna()
    adds_up = table["passengers_us"] + table["passengers_non_us"] == table["passengers_total"]
    table["check_citizens_add_up"] = adds_up.astype("boolean").where(can_check)
    return table


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 6. Complete hourly grid.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def build_hourly_grid(clean):
    """
    Gives every terminal a row for every hour between its first and last date.

    CBP leaves out hours with no arriving flight. A forecasting model needs
    those hours too, as zeros. So for every day that has at least one reported
    hour, the missing hours get 0 passengers and 0 flights. Wait times and
    booths stay empty there, because nothing was measured.

    A day with no rows at all is different: there is no way of telling that
    "no flights" from "data missing", so those days stay empty and
    day_has_data is False.
    """
    pieces = []
    for (airport, terminal), group in clean.groupby(["airport", "terminal"], sort=True):
        number_of_days = (group["date"].max() - group["date"].min()).days + 1
        all_hours = pd.date_range(group["date"].min(), periods=number_of_days * 24, freq="h")
        grid = group.set_index("datetime").reindex(all_hours).rename_axis("datetime").reset_index()

        grid["reported_by_cbp"] = grid["airport"].notna()
        grid["airport"], grid["terminal"] = airport, terminal
        for column in ["airport_name", "site_id"]:
            known = group[column].dropna()
            grid[column] = known.iloc[0] if len(known) else pd.NA
        grid["date"] = grid["datetime"].dt.normalize()
        grid["hour"] = grid["datetime"].dt.hour.astype("Int64")

        grid["day_has_data"] = grid.groupby("date")["reported_by_cbp"].transform("any")
        fill_with_zero = grid["day_has_data"] & ~grid["reported_by_cbp"]
        for column in COUNT_COLUMNS:
            if group[column].notna().any():
                grid.loc[fill_with_zero, column] = 0
        pieces.append(grid)

    grid = pd.concat(pieces, ignore_index=True)
    return grid[FINAL_COLUMNS[:7] + ["reported_by_cbp", "day_has_data"] + NUMBER_COLUMNS]


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 7. Quality report.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def write_quality_report(path, file_notes, duplicate_stats, clean, grid):
    """
    Writes the quality report file for the data into a text file, and returns
    the lines as a list of strings.
    """

    lines = ["CBP AIRPORT WAIT TIMES: DATA QUALITY REPORT", ""]

    lines.append("FILES")
    for name, rows, notes in file_notes:
        lines.append(f"  {name} : {rows} rows read" + "".join(f"; {n}" for n in notes))

    lines += ["", "DUPLICATES",
              f"  rows read from all files:           {duplicate_stats['rows_before']}",
              f"  hours that appeared more than once: {duplicate_stats['hours_seen_more_than_once']}",
              f"  of those, total passengers differ:  {duplicate_stats['of_which_totals_disagree']}",
              f"  rows kept (one per terminal-hour):  {duplicate_stats['rows_after']}"]

    lines += ["", "CHECKS ON THE KEPT ROWS (failed / checked)"]
    for column, label in [("check_bands_add_up", "wait bands + excluded = total"),
                          ("check_citizens_add_up", "US + non-US = total")]:
        checked = clean[column].notna().sum()
        failed = (clean[column] == False).sum()
        lines.append(f"  {label}: {failed} / {checked}")
    for column in WAIT_COLUMNS[1::2]:
        average = column.replace("max", "avg")
        lines.append(f"  {column} below {average}: {int((clean[column] < clean[average]).sum())}")
    lines.append(f"  negative numbers: {int((clean[NUMBER_COLUMNS] < 0).sum().sum())}")
    lines.append(f"  rows with flights but 0 passengers: "
                 f"{int(((clean['flights'] > 0) & (clean['passengers_total'] == 0)).sum())}")

    lines += ["", "EMPTY CELLS PER COLUMN (kept rows)"]
    for column in NUMBER_COLUMNS + ["site_id", "source_updated_at"]:
        empty = int(clean[column].isna().sum())
        if empty:
            lines.append(f"  {column}: {empty}")

    lines += ["", "COVERAGE PER TERMINAL"]
    for (airport, terminal), group in grid.groupby(["airport", "terminal"], sort=True):
        days = group.groupby("date")["day_has_data"].first()
        reported = group["reported_by_cbp"]
        hours_on_data_days = int(group["day_has_data"].sum())
        lines += [f"  {airport} | {terminal}",
                  f"    first date {group['date'].min().date()}, last date {group['date'].max().date()}",
                  f"    days in range {len(days)}, days with no rows at all {int((~days).sum())}",
                  f"    hours reported by CBP {int(reported.sum())}, "
                  f"hours filled with zero {hours_on_data_days - int(reported.sum())}",
                  f"    passengers {int(group.loc[reported, 'passengers_total'].sum())}, "
                  f"flights {int(group.loc[reported, 'flights'].sum())}"]
        missing_days = [str(d.date()) for d in days.index[~days]]
        if missing_days:
            shown = ", ".join(missing_days[:20]) + (" ..." if len(missing_days) > 20 else "")
            lines.append(f"    days with no rows: {shown}")

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def save_csv(table, path):
    """
    Writes a table with correct formated dates and timestamps.
    """
    table = table.copy()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    table.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")


"""
----------------------------------- Code End ------------------------------------
---------------------------------------------------------------------------------
-- 8. Script's "main" definition: running the script with params.
---------------------------------------------------------------------------------
---------------------------------- Code Start -----------------------------------
"""
def main():
    parser = argparse.ArgumentParser(description="Clean CBP Airport Wait Times exports.")
    parser.add_argument("--input", default="data/raw", help="Folder with the raw files")
    parser.add_argument("--output", default="data/processed", help="Folder for the clean files")
    parser.add_argument("--airport", nargs="*", help="Keep only these airport codes, e.g. JFK MIA")
    args = parser.parse_args()

    files = find_raw_files(args.input)
    if not files:
        raise SystemExit(f"ERROR: No .csv, .xlsx or .parquet files found in {args.input}")

    tables, file_notes = [], []
    for path in files:
        raw = read_raw_file(path)
        table, notes = standardise(raw, source_file=path.name)
        file_notes.append((path.name, len(raw), notes))
        if table is not None:
            tables.append(table)
    if not tables:
        raise SystemExit("ERROR: None of the files looked like a CBP wait-time table. See the notes:\n"
                         + "\n".join(f"  {n}: {'; '.join(notes)}" for n, _, notes in file_notes))

    everything = pd.concat(tables, ignore_index=True)
    if args.airport:
        wanted = [code.upper() for code in args.airport]
        everything = everything[everything["airport"].isin(wanted)]
        if everything.empty:
            raise SystemExit(f"ERROR: No rows for airport(s) {wanted}.")

    clean, duplicate_stats = remove_duplicates(everything)
    clean = add_quality_checks(clean)
    clean = clean.sort_values(KEY).reset_index(drop=True)[FINAL_COLUMNS]
    grid = build_hourly_grid(clean)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(clean, output / "cbp_clean.csv")
    save_csv(grid, output / "cbp_hourly_grid.csv")
    report = write_quality_report(output / "cbp_quality_report.txt",
                                  file_notes, duplicate_stats, clean, grid)

    print("\n".join(report))
    print(f"INFO: Wrote 3 files to {output.resolve()}")


if __name__ == "__main__":
    main()
"""
----------------------------------- Code End ------------------------------------
---------------------------------- Script End -----------------------------------
---------------------------------------------------------------------------------
"""
