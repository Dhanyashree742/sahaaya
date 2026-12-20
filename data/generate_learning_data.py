import numpy as np
import pandas as pd
from pathlib import Path

SEED = 44
START = pd.Timestamp("2026-05-01")
rng = np.random.default_rng(SEED)
syn = Path("data/synthetic")

users = pd.read_csv(syn / "users.csv", keep_default_na=False)
res = pd.read_csv("data/learning_resources.csv")
CATS = sorted(res.category.unique())
LEVELS = ["beginner", "intermediate", "advanced"]
LV = {l: i for i, l in enumerate(LEVELS)}

# interests: two favourite categories per user, each with a skill level
fav_map = {}
for u in users.itertuples():
    favs = [str(c) for c in rng.choice(CATS, 2, replace=False)]
    fav_map[u.user_id] = {c: str(rng.choice(LEVELS, p=[0.5, 0.3, 0.2])) for c in favs}
interests = pd.DataFrame([(uid, c, lv) for uid, d in fav_map.items() for c, lv in d.items()],
                         columns=["user_id", "interest", "skill_level"])

# some resources are simply more popular than others
pop = rng.lognormal(0, 0.5, len(res))
pop = pop / pop.mean()

rows = []
for u in users.itertuples():
    fav = fav_map[u.user_id]
    for r, pf in zip(res.itertuples(), pop):
        p = 0.04
        if r.category in fav:
            p += 0.30
            diff = LV[r.level] - LV[fav[r.category]]
            p += {0: 0.15, 1: 0.05}.get(diff, 0.0 if diff < 0 else -0.10)
        p = float(np.clip(p * pf, 0.01, 0.90))
        if rng.random() < p:
            status = "completed" if rng.random() < 0.6 else "started"
            when = START + pd.Timedelta(days=int(rng.integers(0, 180)))
            rows.append((u.user_id, r.resource_id, status, when.date()))

progress = pd.DataFrame(rows, columns=["user_id", "resource_id", "status", "updated_on"])
interests.to_csv(syn / "user_interests.csv", index=False)
progress.to_csv(syn / "resource_progress.csv", index=False)

# ---------- checks ----------
print(f"{len(interests)} interest rows, {len(progress)} progress rows")
m = progress.merge(res[["resource_id", "category"]], on="resource_id")
m["favourite"] = [c in fav_map[uid] for uid, c in zip(m.user_id, m.category)]
print("\nShare of progress rows in a favourite category (should be high):")
print(round(m.favourite.mean(), 2))
print("\nResources per user:", progress.groupby("user_id").size().describe().round(1).to_dict())
