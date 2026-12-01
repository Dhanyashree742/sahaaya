import numpy as np
import pandas as pd
from pathlib import Path

SEED = 43
START = pd.Timestamp("2026-05-01")   # same window as the activity logs
N_DAYS = 120

rng = np.random.default_rng(SEED)
syn = Path("data/synthetic")
users = pd.read_csv(syn / "users.csv", keep_default_na=False)

def conds(u):
    return set() if u.conditions == "none" else set(u.conditions.split(";"))

# Illustrative placeholders for test data, not prescriptions or medical advice
MED_PLAN = {
    "diabetes":      [("Metformin", "500 mg", "twice daily", ["08:00", "20:00"])],
    "hypertension":  [("Amlodipine", "5 mg", "once daily", ["08:00"])],
    "heart_disease": [("Atorvastatin", "10 mg", "once daily", ["21:00"]),
                      ("Aspirin", "75 mg", "once daily", ["09:00"])],
    "arthritis":     [("Calcium with Vitamin D", "1 tablet", "once daily", ["13:00"])],
}

# ---------- health profiles ----------
BLOODS = ["O+", "A+", "B+", "AB+", "O-", "A-", "B-", "AB-"]
BLOOD_P = [.36, .22, .31, .07, .02, .01, .005, .005]
ALLERGENS = ["penicillin", "peanuts", "dust", "sulfa drugs", "shellfish"]

prof_rows = []
for u in users.itertuples():
    dob = (START - pd.DateOffset(years=int(u.age))) - pd.Timedelta(days=int(rng.integers(0, 365)))
    history = ", ".join(f"{c.replace('_', ' ')} for {int(rng.integers(2, 15))} years"
                        for c in sorted(conds(u))) or "No major conditions"
    allergy = str(rng.choice(ALLERGENS)) if rng.random() < 0.25 else ""
    prof_rows.append((u.user_id, dob.date(), str(rng.choice(BLOODS, p=BLOOD_P)), history, allergy))
profiles = pd.DataFrame(prof_rows, columns=["user_id", "date_of_birth", "blood_group",
                                            "medical_history", "allergies"])

# ---------- medications and dose logs ----------
med_rows, dose_rows = [], []
mid = 0
for u in users.itertuples():
    adherence = float(np.clip(rng.normal(0.82, 0.12), 0.45, 0.98))   # per-user habit
    for c in sorted(conds(u)):
        for name, dose, freq, times in MED_PLAN.get(c, []):
            mid += 1
            med_rows.append((mid, u.user_id, name, dose, freq, ";".join(times), START.date()))
            for d in range(N_DAYS):
                day = START + pd.Timedelta(days=d)
                for t in times:
                    sched = pd.Timestamp(f"{day.date()} {t}")
                    p = adherence
                    if int(t[:2]) >= 18:
                        p -= 0.08                    # evening doses missed more
                    if day.day_of_week >= 5:
                        p -= 0.03                    # weekends slightly worse
                    r = rng.random()
                    if r < p:
                        status = "taken"
                        taken = sched + pd.Timedelta(minutes=int(rng.integers(0, 20)))
                    elif r < p + (1 - p) * 0.4:
                        status = "delayed"
                        taken = sched + pd.Timedelta(minutes=int(rng.integers(45, 180)))
                    else:
                        status, taken = "missed", pd.NaT
                    dose_rows.append((mid, u.user_id, sched, status, taken))
meds = pd.DataFrame(med_rows, columns=["medication_id", "user_id", "name", "dose",
                                       "frequency", "times", "start_date"])
doses = pd.DataFrame(dose_rows, columns=["medication_id", "user_id", "scheduled_at",
                                         "status", "taken_at"])

# ---------- measurements ----------
meas_rows = []
for u in users.itertuples():
    c = conds(u)
    diab = "diabetes" in c
    if "hypertension" in c:
        sys0, dia0 = 142, 88
    elif c & {"diabetes", "heart_disease"}:
        sys0, dia0 = 130, 80
    else:
        sys0, dia0 = 120, 76
    sys0 += 0.25 * (u.age - 70) + rng.normal(0, 6)
    dia0 += rng.normal(0, 4)
    pulse0 = 72 + rng.normal(0, 6)
    sugar0 = (135 + rng.normal(0, 12)) if diab else (92 + rng.normal(0, 6))
    weight0 = float(np.clip(rng.normal(66, 10), 45, 95))
    rec = float(np.clip(rng.normal(0.90, 0.06), 0.70, 0.99))   # chance of logging a day

    # planted unusual days for testing the anomaly alerts (after a 10-day baseline)
    kinds = ["bp", "pulse"] + (["sugar"] if diab else [])
    anomalies = {int(d): str(rng.choice(kinds))
                 for d in rng.choice(np.arange(10, N_DAYS), int(rng.integers(3, 6)), replace=False)}
    off = int(rng.integers(0, 7))

    for d in range(N_DAYS):
        kind = anomalies.get(d)
        if kind is None and rng.random() > rec:
            continue
        day = START + pd.Timedelta(days=d)
        t = day + pd.Timedelta(hours=7, minutes=int(rng.integers(0, 90)))
        s = sys0 + rng.normal(0, 5)
        di = dia0 + rng.normal(0, 3.5)
        p = pulse0 + rng.normal(0, 3.5)
        g = sugar0 + rng.normal(0, 10 if diab else 5)
        fb = fp = fs = 0
        if kind == "bp":
            s += rng.uniform(35, 55); di += rng.uniform(18, 28); fb = 1
        elif kind == "pulse":
            p += rng.uniform(25, 40); fp = 1
        elif kind == "sugar":
            g += rng.uniform(55, 90); fs = 1
        meas_rows += [(u.user_id, "bp_systolic", round(s), t, fb),
                      (u.user_id, "bp_diastolic", round(di), t, fb),
                      (u.user_id, "pulse", round(p), t, fp)]
        if diab or d % 7 == off:                      # sugar daily if diabetic, else weekly
            meas_rows.append((u.user_id, "blood_sugar", round(g), t, fs))
        if d % 7 == off:                              # weight weekly
            meas_rows.append((u.user_id, "weight", round(weight0 + rng.normal(0, 0.3), 1), t, 0))
meas = pd.DataFrame(meas_rows, columns=["user_id", "metric", "value", "measured_at", "true_anomaly"])

# ---------- appointments ----------
DOCTORS = ["Dr. Nair", "Dr. Shetty", "Dr. Rao", "Dr. Fernandes", "Dr. Menon", "Dr. Hegde"]
PURPOSE = {"diabetes": "Diabetes review", "hypertension": "Blood pressure review",
           "arthritis": "Orthopaedic follow-up", "heart_disease": "Cardiology follow-up"}
appt_rows = []
for u in users.itertuples():
    pool = [PURPOSE[c] for c in sorted(conds(u))] + ["General check-up"]
    for _ in range(int(rng.integers(3, 7))):
        when = (START + pd.Timedelta(days=int(rng.integers(0, N_DAYS + 30)))
                + pd.Timedelta(hours=int(rng.choice([9, 10, 11, 15, 16]))))
        appt_rows.append((u.user_id, str(rng.choice(DOCTORS)), when, str(rng.choice(pool))))
appts = pd.DataFrame(appt_rows, columns=["user_id", "doctor_name", "appointment_at", "purpose"])

# ---------- save ----------
profiles.to_csv(syn / "health_profiles.csv", index=False)
meds.to_csv(syn / "medications.csv", index=False)
doses.to_csv(syn / "dose_logs.csv", index=False)
meas.to_csv(syn / "measurements.csv", index=False)
appts.to_csv(syn / "appointments.csv", index=False)

# ---------- checks ----------
print(f"{len(profiles)} profiles, {len(meds)} medications, {len(doses)} dose logs, "
      f"{len(meas)} measurements, {len(appts)} appointments")

mm = meas.merge(users[["user_id", "conditions"]], on="user_id")
print("\nMean systolic BP, hypertension vs not (hypertension should be higher):")
print(mm[mm.metric == "bp_systolic"].assign(htn=lambda x: x.conditions.str.contains("hypertension"))
      .groupby("htn").value.mean().round(1))
print("\nMean blood sugar, diabetes vs not (diabetes should be higher):")
print(mm[mm.metric == "blood_sugar"].assign(dm=lambda x: x.conditions.str.contains("diabetes"))
      .groupby("dm").value.mean().round(1))

print("\nDose adherence per user (share taken):")
print(doses.groupby("user_id").status.apply(lambda s: (s == "taken").mean()).describe().round(2))

n_days_planted = (meas[meas.true_anomaly == 1]
                  .assign(day=lambda x: x.measured_at.dt.date)[["user_id", "day"]]
                  .drop_duplicates().shape[0])
print("\nPlanted unusual days:", n_days_planted)
