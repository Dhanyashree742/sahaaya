"""Module 1 - feature preparation and date-based train / validation / test split.

Reads data/processed/ (output of clean_data.py) and writes to data/features/:
    features_train.csv   days 1-90
    features_val.csv     days 91-120
    features_test.csv    days 121 onward
    feature_columns.json, user_baselines.csv, measurement_features.csv

Every 'past' feature for a row uses only records from EARLIER days, so the model
never sees the future. A leakage test at the end recomputes sample features by
brute force and stops with an error if any value differs.

Run from the project root:
    python ml/build_features.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "features"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_DAYS, VAL_DAYS = 90, 30        # days 1-90 train, 91-120 validation, 121+ test
CONDITIONS = ["diabetes", "hypertension", "arthritis", "heart_disease"]
SLOTS = ["morning", "afternoon", "evening"]
PRIOR, M = 0.5, 5                    # smoothing: a new user starts near 0.5


def past_stats(df, keys, flag):
    """For each (keys, date): completion rate, record count and completed count over strictly earlier days."""
    daily = (df.groupby(keys + ["date"]).agg(n=(flag, "size"), s=(flag, "sum"))
               .reset_index().sort_values(keys + ["date"]))
    g = daily.groupby(keys)
    daily["past_n"] = g["n"].cumsum() - daily["n"]          # earlier days only
    daily["past_s"] = g["s"].cumsum() - daily["s"]
    daily["rate"] = (daily["past_s"] + PRIOR * M) / (daily["past_n"] + M)
    return daily[keys + ["date", "rate", "past_n", "past_s"]]


def leakage_test(df, doses, n=300):
    """Recompute features for random rows using only records dated before the row; must match."""
    rng = np.random.default_rng(0)
    sample = df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]
    bad = 0
    for r in sample.itertuples():
        past = df[(df.user_id == r.user_id) & (df.date < r.date)].rename(columns={"status": "status"})
        done = (past.status == "completed")
        exp_user = (done.sum() + PRIOR * M) / (len(past) + M)
        sl = past[past.scheduled_time == r.scheduled_time]
        exp_slot = ((sl.status == "completed").sum() + PRIOR * M) / (len(sl) + M)
        prev = past[past.activity_id == r.activity_id].sort_values("date")
        exp_prev = 0.5 if prev.empty else float(prev.iloc[-1].status == "completed")
        cg = past[past.category == r.category]
        exp_cat = ((cg.status == "completed").sum() + PRIOR * M) / (len(cg) + M)
        pd_ = doses[(doses.user_id == r.user_id) & (doses.date < r.date)]
        exp_med = (pd_.taken.sum() + PRIOR * M) / (len(pd_) + M)
        if not (np.isclose(r.past_rate_user, exp_user) and np.isclose(r.past_rate_slot, exp_slot)
                and np.isclose(r.past_rate_category, exp_cat) and np.isclose(r.med_adherence_past, exp_med)
                and r.past_completed_user == done.sum() and np.isclose(r.prev_same_activity_status, exp_prev)):
            bad += 1
    if bad:
        raise SystemExit(f"LEAKAGE TEST FAILED: {bad} of {len(sample)} sampled rows differ from the earlier-days-only value")
    print(f"Leakage test passed: {len(sample)} sampled rows use only earlier records")


def main():
    users = pd.read_csv(PROC / "users.csv")
    cat = pd.read_csv(PROC / "activity_catalogue.csv")
    logs = pd.read_csv(PROC / "activity_logs.csv", parse_dates=["date"])
    doses = pd.read_csv(PROC / "dose_logs.csv", parse_dates=["scheduled_at"])
    meas = pd.read_csv(PROC / "measurements.csv", parse_dates=["measured_at"])

    df = (logs.merge(users, on="user_id", how="left")
              .merge(cat[["activity_id", "category", "intensity", "duration_min", "setting"]],
                     on="activity_id", how="left"))
    df["completed"] = (df.status == "completed").astype(int)

    # ---- static features (user_id itself is NOT a feature: the model must learn habits, not memorise people) ----
    for c in CONDITIONS:
        df[f"cond_{c}"] = df.conditions.str.split(";").apply(lambda x: int(c in x))
    df["n_conditions"] = df[[f"cond_{c}" for c in CONDITIONS]].sum(axis=1)
    df["slot_match_pref"] = (df.scheduled_time == df.preferred_time).astype(int)
    df["setting_match_pref"] = (df.setting == df.setting_preference).astype(int)
    df["is_weekend"] = (df.day_of_week >= 5).astype(int)
    for s in SLOTS:
        df[f"slot_{s}"] = (df.scheduled_time == s).astype(int)
    imap = {"low": 1, "light": 1, "moderate": 2, "medium": 2, "high": 3, "vigorous": 3}
    df["intensity_num"] = df.intensity.astype(str).str.lower().map(imap)
    if df.intensity_num.isna().any():
        print("Warning: unmapped intensity values:", sorted(df.loc[df.intensity_num.isna(), "intensity"].unique()))
        df["intensity_num"] = df.intensity_num.fillna(2)
    cats = sorted(df.category.unique())
    for c in cats:
        df[f"cat_{c}"] = (df.category == c).astype(int)

    # ---- history features (earlier days only) ----
    for keys, name in ((["user_id"], "user"), (["user_id", "scheduled_time"], "slot"),
                       (["user_id", "category"], "category")):
        h = past_stats(df, keys, "completed").rename(
            columns={"rate": f"past_rate_{name}", "past_n": f"past_n_{name}", "past_s": f"past_completed_{name}"})
        df = df.merge(h, on=keys + ["date"], how="left")
    df = df.drop(columns=["past_n_slot", "past_n_category", "past_completed_slot", "past_completed_category"])

    # previous outcome of the same activity for the same user (0.5 = never done before)
    df = df.sort_values(["user_id", "activity_id", "date"])
    prev = df.groupby(["user_id", "activity_id"])["completed"].shift(1)
    df["prev_same_activity_status"] = prev.fillna(0.5)

    # past medication adherence (taken share before this day); users without medicines get has_meds = 0
    doses["taken"] = (doses.status == "taken").astype(int)
    doses["date"] = doses.scheduled_at.dt.normalize()
    dd = (doses.groupby(["user_id", "date"]).agg(n=("taken", "size"), s=("taken", "sum"))
               .reset_index().sort_values(["user_id", "date"]))
    dd["cum_n"] = dd.groupby("user_id")["n"].cumsum()
    dd["cum_s"] = dd.groupby("user_id")["s"].cumsum()
    dd = dd[["user_id", "date", "cum_n", "cum_s"]].sort_values("date")
    df["date"] = df["date"].astype("datetime64[ns]")
    dd["date"] = dd["date"].astype("datetime64[ns]")
    df = df.sort_values("date")
    df = pd.merge_asof(df, dd, on="date", by="user_id", allow_exact_matches=False)   # strictly earlier days
    df["cum_n"] = df.cum_n.fillna(0)
    df["cum_s"] = df.cum_s.fillna(0)
    df["med_adherence_past"] = (df.cum_s + PRIOR * M) / (df.cum_n + M)
    df["has_meds"] = df.user_id.isin(doses.user_id).astype(int)
    df = df.drop(columns=["cum_n", "cum_s"])

    leakage_test(df, doses)

    # ---- feature list ----
    feature_cols = (["age", "n_conditions"] + [f"cond_{c}" for c in CONDITIONS]
                    + ["slot_match_pref", "setting_match_pref", "is_weekend", "day_of_week"]
                    + [f"slot_{s}" for s in SLOTS]
                    + ["intensity_num", "duration_min"] + [f"cat_{c}" for c in cats]
                    + ["past_rate_user", "past_n_user", "past_completed_user", "past_rate_slot",
                       "past_rate_category", "prev_same_activity_status", "med_adherence_past", "has_meds"])

    # ---- date-based split: train / validation / test ----
    start = df.date.min()
    c1 = start + pd.Timedelta(days=TRAIN_DAYS)
    c2 = c1 + pd.Timedelta(days=VAL_DAYS)
    parts = {"train": df[df.date < c1], "val": df[(df.date >= c1) & (df.date < c2)], "test": df[df.date >= c2]}
    keep = ["user_id", "date", "activity_id"] + feature_cols + ["completed"]
    for name, part in parts.items():
        part[keep].to_csv(OUT / f"features_{name}.csv", index=False)
    json.dump({"features": feature_cols, "target": "completed",
               "val_start": str(c1.date()), "test_start": str(c2.date())},
              open(OUT / "feature_columns.json", "w"), indent=2)

    # ---- readings: per-user baselines (training period only) ----
    mt = meas[meas.measured_at < c1]
    base = (mt.groupby(["user_id", "metric"]).value.agg(["mean", "std", "count"])
              .rename(columns={"mean": "baseline_mean", "std": "baseline_std", "count": "n_readings"})
              .round(2).reset_index())
    base.to_csv(OUT / "user_baselines.csv", index=False)

    # ---- readings: features for anomaly detection in Module 3 (earlier readings only) ----
    mf = meas.sort_values(["user_id", "metric", "measured_at"]).copy()
    g = mf.groupby(["user_id", "metric"])["value"]
    mf["prev_value"] = g.shift(1)
    mf["hist_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
    mf["hist_std"] = g.transform(lambda s: s.shift(1).expanding().std())
    mf["hist_count"] = g.cumcount()
    for c in ("prev_value", "hist_mean", "hist_std"):
        mf[c] = mf[c].round(3)
    mf.to_csv(OUT / "measurement_features.csv", index=False)

    print(f"\nFeatures: {len(feature_cols)}")
    print(f"Train: days 1-{TRAIN_DAYS}  | rows {len(parts['train'])} (completed {parts['train'].completed.mean():.2f})")
    print(f"Val:   from {c1.date()}  | rows {len(parts['val'])} (completed {parts['val'].completed.mean():.2f})")
    print(f"Test:  from {c2.date()}  | rows {len(parts['test'])} (completed {parts['test'].completed.mean():.2f})")
    print(f"Baselines: {len(base)} user-metric rows; reading features: {len(mf)} rows")
    print("Files written to data/features/")


if __name__ == "__main__":
    main()