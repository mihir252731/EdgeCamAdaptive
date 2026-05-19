# train_latency_predictor.py
from pathlib import Path
import pandas as pd
from control.latency_predictor import LatencyDatasetBuilder, LatencyRegressor

LOG = Path("logs/controller_train_adaptive_learned.csv")  # or any recent adaptive run with features (see Step 4)
MODEL_OUT = Path("logs/latency_predictor_rf.joblib")

if not LOG.exists():
    raise SystemExit(f"Log not found: {LOG}. Run 'run_realtime.py' once to produce it (with new logger).")

builder = LatencyDatasetBuilder()
table = builder.build(LOG)
print(f"Training rows: {len(table)}")

reg = LatencyRegressor(MODEL_OUT)
reg.train(table)
print(f"Saved latency regressor to: {MODEL_OUT}")
