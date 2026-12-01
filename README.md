# Sahaaya
An AI-Based Elderly Care and Personalised Daily Support System (MCA Data Science project).

Stack: Python, Flask, SQLAlchemy, scikit-learn, pandas.

## Datasets

All datasets are synthetic (fixed seed 42) and demonstrate the method, not real-world effectiveness. To regenerate everything, run this from the project root: `python data/run_all.py`

| File | Rows | Description |
|---|---|---|
| activity_catalogue.csv | 50 | Safety-tagged daily activities (manually prepared) |
| learning_resources.csv | 50 | Learning resource catalogue (manually prepared) |
| query_phrases.csv | 252 | Text and voice query phrases, 6 intents, train/test split |
| synthetic/users.csv | 50 | Age, conditions, routine preferences |
| synthetic/activity_logs.csv | 30,007 | Completed and skipped activities over 120 days |
| synthetic/measurements.csv | 18,628 | BP, pulse, blood sugar, weight, with planted anomalies |
| synthetic/dose_logs.csv | 8,760 | Taken, missed and delayed doses |
| synthetic/medications.csv | 64 | Medicine schedules |
| synthetic/appointments.csv | 218 | Doctor appointments |
| synthetic/health_profiles.csv | 50 | Blood group, history, allergies |
| synthetic/accounts.csv | 99 | Elderly, family, caregiver and admin accounts |
| synthetic/care_links.csv | 102 | Links between elders and carers |
| synthetic/consents.csv | 102 | What each carer may view |
| synthetic/tasks.csv | 260 | Caregiver tasks |
| synthetic/sos_requests.csv | 18 | Emergency requests |
| synthetic/notifications.csv | 1,371 | Missed-dose, overdue-task and SOS alerts |
| synthetic/user_interests.csv | 100 | Learning interests and skill levels |
| synthetic/resource_progress.csv | 419 | Started and completed learning resources |