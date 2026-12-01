import random
import pandas as pd

random.seed(45)

BASES = {
    "medicines_today": [
        "what medicines do I take today", "which tablets are due today",
        "show my medicines for today", "do I have any medicine to take now",
        "what pills should I take this morning", "tell me my medicine list",
        "which medicine is next", "when is my next dose",
        "list my tablets for today", "what medicines are left today",
        "remind me about my tablets", "how many medicines do I have today"],
    "next_appointment": [
        "when is my next appointment", "do I have a doctor visit coming up",
        "what time is my doctor appointment", "tell me about my next doctor visit",
        "which doctor am I seeing next", "is there an appointment today",
        "show my upcoming appointments", "when do I see the doctor again",
        "what is the date of my next check-up", "remind me about my appointment",
        "do I have a hospital visit this week", "which day is my doctor appointment"],
    "daily_routine": [
        "what is my routine for today", "show my daily schedule",
        "what activities do I have today", "what should I do this afternoon",
        "tell me my plan for the day", "what is on my list this evening",
        "show my walk and meal times", "which activities are pending",
        "what have I completed today", "what is next in my routine",
        "read out my schedule", "list my routine for this morning"],
    "todays_suggestions": [
        "what do you suggest for today", "give me suggestions for today",
        "what activities are recommended for me", "suggest something to do today",
        "any new suggestions for me", "what do you recommend this morning",
        "show today's suggested activities", "what should I try today",
        "do you have ideas for my day", "recommend a light activity",
        "which activity suits me today", "what is suggested for this evening"],
    "latest_reading": [
        "what was my last blood pressure", "show my latest blood sugar",
        "what is my recent pulse", "tell me my last weight",
        "what were my readings today", "show my health readings",
        "what is my latest sugar level", "how was my blood pressure this week",
        "read out my last readings", "what is my heart rate reading",
        "did I record my sugar today", "show my recent measurements"],
    "emergency_help": [
        "help", "I need help", "call for help", "emergency",
        "I have fallen and need help", "send help to my family",
        "I am not feeling well please help", "I need an ambulance",
        "somebody help me", "alert my family now",
        "I am in pain and need help", "please call my caregiver"],
}
PREFIX = ["", "please ", "hey, ", "Sahaaya, "]
SUFFIX = ["", " please", " now"]

rows = []
for intent, bases in BASES.items():
    train_pool, test_pool = [], []
    for i, b in enumerate(bases):
        combos = [(f"{p}{b}{s}".strip(), intent) for p in PREFIX for s in SUFFIX]
        (test_pool if i >= 9 else train_pool).extend(combos)   # last 3 bases = test
    rows += [(t, i, "train") for t, i in random.sample(train_pool, 30)]
    rows += [(t, i, "test") for t, i in random.sample(test_pool, 12)]

df = pd.DataFrame(rows, columns=["text", "intent", "split"]).drop_duplicates("text")
df.to_csv("data/query_phrases.csv", index=False)
print(len(df), "phrases")
print(df.groupby(["intent", "split"]).size().unstack())
