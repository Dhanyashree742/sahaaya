import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42            # fixed seed = same data every run
N_USERS = 50
N_DAYS = 180         # about 6 months
START = pd.Timestamp("2026-05-01")
SLOTS = ["morning", "afternoon", "evening"]
CONDITIONS = ["diabetes", "hypertension", "arthritis", "heart_disease"]

rng = np.random.default_rng(SEED)
out = Path("data/synthetic")
out.mkdir(parents=True, exist_ok=True)

# ---------- catalogue ----------
cat = pd.read_csv("data/activity_catalogue.csv")
for col in ["suitable_conditions", "excluded_conditions"]:
    cat[col] = cat[col].apply(lambda s: set(s.split(";")))

# ---------- users ----------
def make_user(uid):
    n = rng.choice([0, 1, 2], p=[0.25, 0.5, 0.25])
    conds = list(rng.choice(CONDITIONS, n, replace=False)) if n else []
    return {
        "user_id": uid,
        "age": int(rng.integers(60, 90)),
        "conditions": ";".join(conds) if conds else "none",
        "preferred_time": str(rng.choice(SLOTS)),
        "setting_preference": str(rng.choice(["indoor", "outdoor"])),
        "diligence": round(float(rng.normal(0, 0.07)), 3),  # personal offset
    }

users = pd.DataFrame([make_user(i) for i in range(1, N_USERS + 1)])

# ---------- safety/suitability rule (same logic the app will use later) ----------
def is_eligible(user_conds, row):
    if row.approval_required == "yes":          # needs clinician approval
        return False
    if user_conds & row.excluded_conditions:    # excluded for this condition
        return False
    return "general" in row.suitable_conditions or bool(user_conds & row.suitable_conditions)

# ---------- activity logs ----------
rows = []
for u in users.itertuples():
    uc = set() if u.conditions == "none" else set(u.conditions.split(";"))
    elig = [r for r in cat.itertuples() if is_eligible(uc, r)]
    w = np.array([1.5 if r.setting == u.setting_preference else 1.0 for r in elig])
    w = w / w.sum()

    for d in range(N_DAYS):
        date = START + pd.Timedelta(days=d)
        weekend = date.day_of_week >= 5
        k = min(int(rng.integers(4, 7)), len(elig))       # 4 to 6 activities a day
        for i in rng.choice(len(elig), k, replace=False, p=w):
            a = elig[i]
            # usually the catalogue's time, sometimes another slot
            slot = a.suggested_time if rng.random() < 0.7 else str(rng.choice(SLOTS))
            # hidden habit the model should learn
            p = 0.85 if slot == u.preferred_time else 0.40
            if a.setting == u.setting_preference:
                p += 0.05
            if weekend:
                p -= 0.05
            p = float(np.clip(p + u.diligence, 0.05, 0.95))
            status = "completed" if rng.random() < p else "skipped"
            rows.append((u.user_id, date.date(), a.activity_id,
                         slot, int(date.day_of_week), status))

logs = pd.DataFrame(rows, columns=["user_id", "date", "activity_id",
                                   "scheduled_time", "day_of_week", "status"])

users.drop(columns="diligence").to_csv(out / "users.csv", index=False)
logs.to_csv(out / "activity_logs.csv", index=False)

# ---------- checks ----------
print(f"{len(users)} users, {len(logs)} log rows")

m = logs.merge(users, on="user_id")
m["time_match"] = m.scheduled_time == m.preferred_time
print("\nCompletion rate by time match (should be ~0.85 vs ~0.40):")
print(m.groupby("time_match").status.apply(lambda s: (s == "completed").mean()).round(2))

# safety: no logged activity may violate an exclusion rule
cat_idx = cat.set_index("activity_id")
violations = 0
for r in m[["conditions", "activity_id"]].drop_duplicates().itertuples():
    uc = set() if r.conditions == "none" else set(r.conditions.split(";"))
    if uc & cat_idx.loc[r.activity_id, "excluded_conditions"]:
        violations += 1
print("\nSafety violations:", violations, "(must be 0)")
