"""Run every generator in the right order. Use from the project root: python data/run_all.py"""
import subprocess, sys

SCRIPTS = [
    "data/generate_synthetic.py",
    "data/generate_health_data.py",
    "data/generate_learning_data.py",
    "data/generate_query_phrases.py",
    "data/generate_app_data.py",
]
for s in SCRIPTS:
    print(f"\n===== {s} =====")
    if subprocess.run([sys.executable, s]).returncode != 0:
        sys.exit(f"Stopped: {s} failed")
print("\nAll datasets generated.")
