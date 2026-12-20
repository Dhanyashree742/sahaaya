"""Module 1 - cleaning and preprocessing.

Reads the tables the models need from the MySQL database 'sahaaya', checks and cleans them,
and writes cleaned CSVs to data/processed/ plus a cleaning report.

Run from the project root:
    python ml/clean_data.py
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from db_config import get_engine   # noqa: E402

OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

SLOTS = {"morning", "afternoon", "evening"}
# Plausibility limits (not clinical limits): values outside these are treated as entry errors.
LIMITS = {"bp_systolic": (70, 250), "bp_diastolic": (40, 150), "pulse": (30, 200),
          "blood_sugar": (40, 600), "weight": (30, 200)}

report = []


def log(msg=""):
    print(msg)
    report.append(msg)


def drop(df, bad, why, table):
    n = int(bad.sum())
    log(f"  {table}: {why}: {n} row(s)" + (" removed" if n else ""))
    return df[~bad].copy()


def load(con, table):
    return pd.read_sql(f"SELECT * FROM `{table}`", con)


def to_dt(df, col, table):
    parsed = pd.to_datetime(df[col], errors="coerce")
    bad_fmt = parsed.isna() & df[col].notna()
    df[col] = parsed
    return df, bad_fmt


def main():
    con = get_engine().connect()
    log("CLEANING REPORT")
    log("=" * 60)
    log("Rule: blank values are never filled with averages; blank taken_at on a missed dose is intended.")

    # ---------- users ----------
    log("\nusers")
    users = load(con, "users")
    n0 = len(users)
    users = drop(users, users.duplicated("user_id"), "duplicate user_id", "users")
    users = drop(users, users[["age", "conditions", "preferred_time", "setting_preference"]].isna().any(axis=1),
                 "missing required value", "users")
    users = drop(users, ~users.age.between(50, 110), "age outside 50-110", "users")
    users = drop(users, ~users.preferred_time.isin(SLOTS), "unknown preferred_time", "users")
    users = drop(users, ~users.setting_preference.isin({"indoor", "outdoor"}), "unknown setting_preference", "users")
    log(f"  users: {n0} -> {len(users)}")

    # ---------- activity catalogue ----------
    log("\nactivity_catalogue")
    cat = load(con, "activity_catalogue")
    n0 = len(cat)
    cat = drop(cat, cat.duplicated("activity_id"), "duplicate activity_id", "catalogue")
    cat = drop(cat, cat[["activity_id", "category", "intensity", "duration_min"]].isna().any(axis=1),
               "missing required value", "catalogue")
    log(f"  catalogue: {n0} -> {len(cat)}")

    # ---------- activity logs ----------
    log("\nactivity_logs")
    logs = load(con, "activity_logs")
    n0 = len(logs)
    logs, badfmt = to_dt(logs, "date", "activity_logs")
    logs = drop(logs, badfmt | logs.date.isna(), "unreadable date", "activity_logs")
    logs = drop(logs, logs.duplicated(["user_id", "date", "activity_id"]), "duplicate (user, date, activity)", "activity_logs")
    logs = drop(logs, ~logs.status.isin({"completed", "skipped"}), "unknown status", "activity_logs")
    logs = drop(logs, ~logs.scheduled_time.isin(SLOTS), "unknown scheduled_time", "activity_logs")
    logs = drop(logs, ~logs.user_id.isin(users.user_id), "user not in users", "activity_logs")
    logs = drop(logs, ~logs.activity_id.isin(cat.activity_id), "activity not in catalogue", "activity_logs")
    wrong_dow = logs.day_of_week != logs.date.dt.dayofweek
    log(f"  activity_logs: day_of_week corrected: {int(wrong_dow.sum())} row(s)")
    logs["day_of_week"] = logs.date.dt.dayofweek
    log(f"  activity_logs: {n0} -> {len(logs)}")

    # ---------- dose logs ----------
    log("\ndose_logs")
    doses = load(con, "dose_logs")
    n0 = len(doses)
    doses, b1 = to_dt(doses, "scheduled_at", "dose_logs")
    doses, b2 = to_dt(doses, "taken_at", "dose_logs")
    doses = drop(doses, b1 | doses.scheduled_at.isna() | b2, "unreadable date/time", "dose_logs")
    doses = drop(doses, doses.duplicated(["medication_id", "scheduled_at"]), "duplicate dose", "dose_logs")
    doses = drop(doses, ~doses.status.isin({"taken", "delayed", "missed"}), "unknown status", "dose_logs")
    # taken_at is blank for missed doses ON PURPOSE; only flag the inconsistent cases
    doses = drop(doses, (doses.status == "missed") & doses.taken_at.notna(), "missed dose with a taken time", "dose_logs")
    doses = drop(doses, (doses.status != "missed") & doses.taken_at.isna(), "taken/delayed dose without a taken time", "dose_logs")
    doses = drop(doses, doses.taken_at.notna() & (doses.taken_at < doses.scheduled_at), "taken before scheduled", "dose_logs")
    doses = drop(doses, ~doses.user_id.isin(users.user_id), "user not in users", "dose_logs")
    meds = load(con, "medications")
    doses = drop(doses, ~doses.medication_id.isin(meds.medication_id), "medication not in medications", "dose_logs")
    log(f"  dose_logs: {n0} -> {len(doses)}  (blank taken_at on missed doses kept: {int((doses.status == 'missed').sum())})")

    # ---------- measurements ----------
    log("\nmeasurements")
    meas = load(con, "measurements")
    n0 = len(meas)
    meas, b1 = to_dt(meas, "measured_at", "measurements")
    meas = drop(meas, b1 | meas.measured_at.isna(), "unreadable date/time", "measurements")
    meas["value"] = pd.to_numeric(meas["value"], errors="coerce")
    meas = drop(meas, meas.value.isna(), "non-numeric value", "measurements")
    meas = drop(meas, ~meas.metric.isin(LIMITS), "unknown metric", "measurements")
    meas = drop(meas, meas.duplicated(["user_id", "metric", "measured_at"]), "duplicate reading", "measurements")
    lo = meas.metric.map(lambda m: LIMITS[m][0])
    hi = meas.metric.map(lambda m: LIMITS[m][1])
    meas = drop(meas, (meas.value < lo) | (meas.value > hi), "outside plausibility range", "measurements")
    meas = drop(meas, ~meas.user_id.isin(users.user_id), "user not in users", "measurements")
    log(f"  measurements: {n0} -> {len(meas)}  (planted unusual readings kept: {int(meas.true_anomaly.sum())})")

    # ---------- save ----------
    users.to_csv(OUT / "users.csv", index=False)
    cat.to_csv(OUT / "activity_catalogue.csv", index=False)
    logs.assign(date=logs.date.dt.strftime("%Y-%m-%d")).to_csv(OUT / "activity_logs.csv", index=False)
    doses.assign(scheduled_at=doses.scheduled_at.dt.strftime("%Y-%m-%d %H:%M:%S"),
                 taken_at=doses.taken_at.dt.strftime("%Y-%m-%d %H:%M:%S")).to_csv(OUT / "dose_logs.csv", index=False)
    meas.assign(measured_at=meas.measured_at.dt.strftime("%Y-%m-%d %H:%M:%S")).to_csv(OUT / "measurements.csv", index=False)

    log("\nCleaned files written to data/processed/")
    (OUT / "cleaning_report.txt").write_text("\n".join(report), encoding="utf-8")
    con.close()


if __name__ == "__main__":
    main()