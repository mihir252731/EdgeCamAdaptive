# control/online_trainer.py
# Periodically (or once) retrains latency predictor + adaptive selector on the latest logs.

from pathlib import Path
import time
import subprocess
import sys

LOGS = Path("logs")
SLEEP_SECS = 120  # retrain every 2 minutes

def latest_csv():
    cands = sorted(LOGS.glob("controller_train_adaptive_selector_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        return cands[0]
    fixed = LOGS / "controller_train_adaptive_selector.csv"
    return fixed if fixed.exists() else None

def retrain_once():
    csv_path = latest_csv()
    if not csv_path:
        print("[online_trainer] No logs found yet.")
        return
    print(f"[online_trainer] Retraining on: {csv_path}")

    # train predictor
    subprocess.run([sys.executable, "train_latency_predictor.py"], check=True)
    # train selector (uses predictor internally)
    subprocess.run([sys.executable, "train_adaptive_selector.py"], check=True)

    print("[online_trainer] Retrain done.")

def loop_forever():
    while True:
        try:
            retrain_once()
        except Exception as e:
            print("[online_trainer] ERROR:", e)
        time.sleep(SLEEP_SECS)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        retrain_once()
    else:
        loop_forever()
