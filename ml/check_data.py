"""Module 1 - data validation: check the generated data against the synopsis.

Run from the project root:
    python ml/check_data.py
PASS lines are fine; CHECK lines need a look.
"""
import itertools
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SYN = DATA / "synthetic"
START = pd.Timestamp("2026-05-01")
N_DAYS = 180
CONDITIONS = ["diabetes", "hypertension", "arthritis", "heart_disease"]
n_check = 0


def show(ok, text):
    global n_check
    n_check += (not ok)
    print(f"{'PASS ' if ok else 'CHECK'}  {text}")


users = pd.read_csv(SYN / "users.csv", keep_default_na=False)
logs = pd.read_csv(SYN / "activity_logs.csv", parse_dates=["date"])
cat = pd.read_csv(DATA / "activity_catalogue.csv", keep_default_na=False)
learn = pd.read_csv(DATA / "learning_resources.csv")
phr = pd.read_csv(DATA / "query_phrases.csv")
meas = pd.read_csv(SYN / "measurements.csv", parse_dates=["measured_at"])
doses = pd.read_csv(SYN / "dose_logs.csv", keep_default_na=False, parse_dates=["scheduled_at"])
meds = pd.read_csv(SYN / "medications.csv")

print("USERS AND PERIOD")
show(45 <= len(users) <= 55, f"about 50 simulated users: {len(users)}")
show(users.user_id.is_unique, "user IDs are unique")
days = (logs.date.max() - logs.date.min()).days + 1
show(170 <= days <= 183, f"about six months of activity records: {days} days")
end = START + pd.Timedelta(days=N_DAYS)
show(logs.date.min() >= START and logs.date.max() < end,
     f"activity dates inside the period {START.date()} to {(end - pd.Timedelta(days=1)).date()}")
show(meas.measured_at.min() >= START and meas.measured_at.max() < end,
     "health reading dates inside the same period")
show(doses.scheduled_at.min() >= START and doses.scheduled_at.max() < end, "dose dates inside the same period")
show(set(users.user_id) <= set(logs.user_id), "every user has activity records")
show(set(logs.user_id) <= set(users.user_id), "activity records contain no unknown user ID")
show(set(doses.user_id) <= set(users.user_id) and set(meas.user_id) <= set(users.user_id),
     "dose and reading records contain no unknown user ID")
show(set(doses.medication_id) <= set(meds.medication_id), "every dose belongs to a listed medication")

print("\nVALID STATUSES AND DUPLICATES")
show(set(logs.status) <= {"completed", "skipped"}, f"activity statuses valid: {sorted(set(logs.status))}")
show(set(doses.status) <= {"taken", "delayed", "missed"}, f"dose statuses valid: {sorted(set(doses.status))}")
show(not logs.duplicated(["user_id", "date", "activity_id"]).any(), "no duplicate activity records")
show(not doses.duplicated(["medication_id", "scheduled_at"]).any(), "no duplicate dose records")
show(not meas.duplicated(["user_id", "metric", "measured_at"]).any(), "no duplicate readings")
blank_ok = doses[(doses.status == "missed")].taken_at.astype(str).str.strip().isin(["", "nan", "NaT"]).all()
show(blank_ok, "taken time is blank for every missed dose (intended)")

print("\nBEHAVIOUR AND UNUSUAL CASES")
m = logs.merge(users[["user_id", "preferred_time"]], on="user_id")
m["match"] = m.scheduled_time == m.preferred_time
r = m.groupby("match").status.apply(lambda s: (s == "completed").mean())
show(r.get(True, 0) - r.get(False, 0) > 0.2,
     f"completion higher in the preferred time slot: {r.get(True, 0):.2f} vs {r.get(False, 0):.2f}")
per_user = logs.groupby("user_id").status.apply(lambda s: (s == "completed").mean())
show(per_user.std() > 0.03, f"users differ in completion habits (spread {per_user.std():.3f})")
dose_user = doses.groupby("user_id").status.apply(lambda s: (s == "taken").mean())
show(len(dose_user) == 0 or dose_user.std() > 0.03, f"users differ in medication adherence (spread {dose_user.std():.3f})")
show(set(meas.true_anomaly.unique()) <= {0, 1}, "anomaly labels are 0 or 1")
show(meas.true_anomaly.sum() > 0, f"unusual readings planted with test labels: {int(meas.true_anomaly.sum())} readings")
days_per_user = meas.assign(d=meas.measured_at.dt.date).groupby("user_id").d.nunique()
show(days_per_user.min() < N_DAYS, f"some days have no recorded reading (users log {days_per_user.min()}-{days_per_user.max()} of {N_DAYS} days)")
print(f"       conditions combinations in use: {users.conditions.nunique()}")

print("\nACTIVITY CATALOGUE")
show(50 <= len(cat) <= 80, f"50 to 80 items: {len(cat)}")
need = ["suitable_conditions", "excluded_conditions", "intensity", "duration_min",
        "suggested_time", "approval_required", "guidance_source"]
show(all(c in cat.columns for c in need), "has condition tags, intensity, duration, time, approval and source")
show((cat.guidance_source.astype(str).str.strip() != "").all(), "every item has a source of guidance")
cat["exc"] = cat.excluded_conditions.apply(lambda s: set(str(s).split(";")))
cat["suit"] = cat.suitable_conditions.apply(lambda s: set(str(s).split(";")))


def eligible(user_conds, row):
    """Same rule the app will use: no approval needed, no excluded condition, suitable for the user."""
    if row.approval_required == "yes" or (user_conds & row.exc):
        return False
    return "general" in row.suit or bool(user_conds & row.suit)


counts = {}
for k in range(0, 3):
    for combo in itertools.combinations(CONDITIONS, k):
        uc = set(combo)
        counts[combo] = sum(eligible(uc, row) for row in cat.itertuples())
show(min(counts.values()) >= 10,
     f"every condition combination keeps a usable eligible catalogue (fewest eligible: {min(counts.values())})")
cat_idx = cat.set_index("activity_id")
mu = logs.merge(users[["user_id", "conditions"]], on="user_id")
logged_viol = sum(1 for x in mu[["conditions", "activity_id"]].drop_duplicates().itertuples()
                  if x.conditions != "none" and x.activity_id in cat_idx.index
                  and set(x.conditions.split(";")) & cat_idx.loc[x.activity_id, "exc"])
show(logged_viol == 0, f"logged activities that break an exclusion rule: {logged_viol} (must be 0)")

print("\nLEARNING CATALOGUE AND QUERY PHRASES")
show(50 <= len(learn) <= 100, f"50 to 100 learning resources: {len(learn)}")
levels = set(learn.level.astype(str).str.lower())
show({"beginner", "intermediate", "advanced"} <= levels, f"all three levels present: {sorted(levels)}")
show(len(phr) >= 200, f"a few hundred query phrases: {len(phr)}")
per = phr.intent.value_counts()
print(f"       phrases per intent: min {per.min()}, max {per.max()}, intents {len(per)}")
show(per.min() >= 10, "every intent has at least 10 phrases")
if "split" in phr.columns:
    print("       split:", phr.split.value_counts().to_dict())
print("       note: query_phrases.csv has no language column; the synopsis plans English phrases only.")

print(f"\n{n_check} item(s) to look at." if n_check else "\nAll checks passed.")