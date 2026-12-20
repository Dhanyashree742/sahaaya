import numpy as np
import pandas as pd
from pathlib import Path

SEED = 46
START = pd.Timestamp("2026-05-01")
N_DAYS = 180
END = START + pd.Timedelta(days=N_DAYS)
rng = np.random.default_rng(SEED)
syn = Path("data/synthetic")

users = pd.read_csv(syn / "users.csv", keep_default_na=False)
profiles = pd.read_csv(syn / "health_profiles.csv", keep_default_na=False)
meds = pd.read_csv(syn / "medications.csv")
doses = pd.read_csv(syn / "dose_logs.csv", parse_dates=["scheduled_at"])

FIRST = ["Lakshmi", "Ramesh", "Sarala", "Gopalan", "Meenakshi", "Suresh", "Kamala",
         "Raghavan", "Devaki", "Mohan", "Padma", "Krishnan", "Sulochana", "Balan",
         "Radha", "Venu", "Janaki", "Anand", "Thankamma", "Madhavan", "Bindu", "Ajith",
         "Sreeja", "Vinod", "Anitha", "Rajan", "Mini", "Sudheer", "Preethi", "Manoj"]
LAST = ["Nair", "Shetty", "Rao", "Menon", "Pillai", "Kamath", "Hegde", "Bhat",
        "Kurup", "Fernandes", "Poojary"]
REL = ["son", "daughter", "spouse", "grandchild", "nephew"]
TASKS = ["Buy monthly medicines", "Accompany to doctor appointment",
         "Refill pill organiser", "Pick up lab test report", "Arrange blood test",
         "Buy groceries", "Check home water filter", "Book physiotherapy session",
         "Renew prescription", "Help with video call setup"]
NOTES = ["Called and confirmed safe", "Visited home, no injury",
         "Neighbour helped, doctor informed", "False alarm, pressed by mistake",
         "Took to clinic for check-up"]

# ---------- accounts: elders keep ids 1..50 ----------
elder_ids = [int(x) for x in users.user_id]
fam_ids = list(range(51, 91))        # 40 family members
care_ids = list(range(91, 99))       # 8 caregivers
admin_id = 99

def make(uid, role):
    f, l = str(rng.choice(FIRST)), str(rng.choice(LAST))
    return (uid, f"{f} {l}", f"{f.lower()}.{l.lower()}{uid}@example.com", role,
            f"90{int(rng.integers(10**7, 10**8))}", 1)

acc = [make(u, "elderly") for u in elder_ids]
acc += [make(u, "family") for u in fam_ids]
acc += [make(u, "caregiver") for u in care_ids]
acc += [make(admin_id, "admin")]
accounts = pd.DataFrame(acc, columns=["user_id", "name", "email", "role", "phone", "is_approved"])
name_of = dict(zip(accounts.user_id, accounts.name))
role_of = dict(zip(accounts.user_id, accounts.role))

# ---------- care links (also the emergency contacts, in priority order) ----------
link_rows, contacts = [], {}
for e in elder_ids:
    people = [(fam_ids[(e - 1) % len(fam_ids)], str(rng.choice(REL)))]
    if rng.random() < 0.4:
        other = int(rng.choice([f for f in fam_ids if f != people[0][0]]))
        people.append((other, str(rng.choice(REL))))
    if rng.random() < 0.6:
        people.append((int(rng.choice(care_ids)), "caregiver"))
    people = [people[i] for i in rng.permutation(len(people))]
    contacts[e] = [(cid, pr + 1, rel) for pr, (cid, rel) in enumerate(people)]
    for cid, pr, rel in contacts[e]:
        link_rows.append((e, cid, rel, pr))
care_links = pd.DataFrame(link_rows, columns=["elder_id", "carer_id", "relation", "priority"])

# ---------- consents: what each linked person may view ----------
cons_rows = []
for e, cl in contacts.items():
    for cid, pr, rel in cl:
        pc = rel == "caregiver"
        cons_rows.append((e, cid,
                          int(rng.random() < (0.90 if pc else 0.70)),    # health readings
                          int(rng.random() < (0.85 if pc else 0.80)),    # activity records
                          int(rng.random() < (0.90 if pc else 0.70))))   # medication records
consents = pd.DataFrame(cons_rows, columns=["elder_id", "grantee_id", "can_view_health",
                                            "can_view_activity", "can_view_medication"])

# ---------- tasks ----------
task_rows = []
tid = 0
for e in elder_ids:
    for _ in range(int(rng.integers(3, 9))):
        tid += 1
        cl = contacts[e]
        creator = cl[int(rng.integers(len(cl)))][0]
        assignee = cl[int(rng.integers(len(cl)))][0]
        due = START + pd.Timedelta(days=int(rng.integers(0, N_DAYS + 14)), hours=9)
        created = due - pd.Timedelta(days=int(rng.integers(1, 11)))
        if due < END:
            status = str(rng.choice(["done", "in_progress", "pending"], p=[.70, .10, .20]))
        else:
            status = str(rng.choice(["done", "in_progress", "pending"], p=[.25, .15, .60]))
        task_rows.append((tid, e, creator, assignee, str(rng.choice(TASKS)), created, due, status))
tasks = pd.DataFrame(task_rows, columns=["task_id", "elder_id", "created_by", "assigned_to",
                                         "title", "created_at", "due_at", "status"])

# ---------- SOS requests ----------
sos_rows = []
for sid in range(1, 19):
    e = int(rng.choice(elder_ids))
    created = START + pd.Timedelta(days=int(rng.integers(1, N_DAYS)),
                                   hours=int(rng.integers(6, 23)),
                                   minutes=int(rng.integers(0, 60)))
    status = str(rng.choice(["resolved", "acknowledged", "sent"], p=[.70, .15, .15]))
    ack_by = ack_at = res_at = None
    note = ""
    if status != "sent":
        cl = contacts[e]
        ack_by = cl[0][0] if rng.random() < 0.7 else cl[int(rng.integers(len(cl)))][0]
        ack_at = created + pd.Timedelta(minutes=int(rng.integers(1, 16)))
        note = str(rng.choice(NOTES))
    if status == "resolved":
        res_at = ack_at + pd.Timedelta(minutes=int(rng.integers(10, 120)))
    p = profiles[profiles.user_id == e].iloc[0]
    mnames = ", ".join(meds[meds.user_id == e].name.unique()) or "none"
    snap = (f"Blood group {p.blood_group}; history: {p.medical_history}; "
            f"allergies: {p.allergies or 'none'}; medicines: {mnames}")
    sos_rows.append((sid, e, created, status, snap, ack_by, ack_at, note, res_at))
sos = pd.DataFrame(sos_rows, columns=["sos_id", "elder_id", "created_at", "status",
                                      "medical_snapshot", "acknowledged_by",
                                      "acknowledged_at", "response_note", "resolved_at"])

# ---------- notifications ----------
med_name = dict(zip(meds.medication_id, meds.name))
notes = []
for r in sos.itertuples():                      # every contact is told about an SOS
    for cid, pr, rel in contacts[r.elder_id]:
        notes.append((cid, "sos", f"SOS raised by {name_of[r.elder_id]}",
                      "sos_request", r.sos_id, int(rng.random() < 0.85), r.created_at))
for r in doses[doses.status == "missed"].itertuples():   # first contact hears about missed doses
    uid = int(r.user_id)
    notes.append((contacts[uid][0][0], "missed_dose",
                  f"{name_of[uid]} missed {med_name[r.medication_id]} due at {r.scheduled_at:%H:%M}",
                  "medication", int(r.medication_id), int(rng.random() < 0.7),
                  r.scheduled_at + pd.Timedelta(minutes=30)))
for r in tasks[(tasks.status == "pending") & (tasks.due_at < END)].itertuples():
    notes.append((r.assigned_to, "task_overdue", f"Task overdue: {r.title}",
                  "task", r.task_id, int(rng.random() < 0.6), r.due_at))
notifications = pd.DataFrame(notes, columns=["user_id", "type", "message", "related_type",
                                             "related_id", "is_read", "created_at"])

# ---------- save ----------
accounts.to_csv(syn / "accounts.csv", index=False)
care_links.to_csv(syn / "care_links.csv", index=False)
consents.to_csv(syn / "consents.csv", index=False)
tasks.to_csv(syn / "tasks.csv", index=False)
sos.to_csv(syn / "sos_requests.csv", index=False)
notifications.to_csv(syn / "notifications.csv", index=False)

# ---------- checks ----------
print(f"{len(accounts)} accounts, {len(care_links)} care links, {len(consents)} consents, "
      f"{len(tasks)} tasks, {len(sos)} SOS requests, {len(notifications)} notifications")
print("\nAccounts by role:", accounts.role.value_counts().to_dict())
print("Elders with at least one contact:", care_links.elder_id.nunique(), "of", len(elder_ids))
print("Duplicate priorities per elder:", int(care_links.duplicated(["elder_id", "priority"]).sum()), "(must be 0)")
print("\nTask status:", tasks.status.value_counts().to_dict())
print("SOS status:", sos.status.value_counts().to_dict())
print("Notifications by type:", notifications.type.value_counts().to_dict())
