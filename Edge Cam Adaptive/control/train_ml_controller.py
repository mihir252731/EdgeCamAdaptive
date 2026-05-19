# control/train_ml_controller.py — train Tiny MLP controller with num_classes = len(CONFIGS)
import pandas as pd
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from pathlib import Path
import yaml  # [RED] pyyaml (docs: https://pyyaml.org/wiki/PyYAMLDocumentation)

CSV = Path("logs/controller_train_adaptive.csv")  # train from adaptive run
CFG_YAML = Path("configs/default.yaml")           # to read CONFIGS length
TARGET = 33.3
MODEL_OUT = Path("logs/tiny_mlp_controller.pt")

# --- read CONFIGS to determine number of classes ---
with open(CFG_YAML, "r") as f:
    cfg = yaml.safe_load(f)
CONFIGS = [(t, int(s)) for t, s in cfg["configs"]]
NUM_CLASSES = len(CONFIGS)  # << IMPORTANT

# --- load training data ---
df = pd.read_csv(CSV, header=None).iloc[:, :5]
df.columns = ['ewma_ms','dt_ms','n_boxes','cur_idx','next_idx']
df['ewma_ms'] = pd.to_numeric(df['ewma_ms'], errors='coerce')
df['dt_ms']   = pd.to_numeric(df['dt_ms'], errors='coerce')
df['n_boxes'] = pd.to_numeric(df['n_boxes'], errors='coerce').fillna(0).astype(int)
df['cur_idx'] = pd.to_numeric(df['cur_idx'], errors='coerce').fillna(0).astype(int)
# clamp any weird cur_idx into valid range
df['cur_idx'] = df['cur_idx'].clip(0, NUM_CLASSES-1)
df = df.dropna(subset=['ewma_ms','dt_ms']).reset_index(drop=True)

# --- label rule (bounded to valid class range) ---
def label_row(r):
    cur = int(r['cur_idx'])
    if r['dt_ms'] > TARGET:
        lbl = cur - 1                     # go faster
    elif r['dt_ms'] < TARGET - 8.0:
        lbl = cur + 1                     # go stronger
    else:
        lbl = cur                         # stay
    return max(0, min(NUM_CLASSES-1, lbl))

y = df.apply(lambda r: label_row(r), axis=1).astype(np.int64).values  # int64 for CrossEntropy
X = df[['ewma_ms','dt_ms','n_boxes','cur_idx']].astype('float32').values

# train/val split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class TinyMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, out_dim)   # << out_dim == NUM_CLASSES
        )
    def forward(self, x):
        return self.net(x)

print(f"Using NUM_CLASSES = {NUM_CLASSES} (from len(CONFIGS) in configs/default.yaml)")
model = TinyMLP(in_dim=X.shape[1], out_dim=NUM_CLASSES).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)     # [RED]
crit = nn.CrossEntropyLoss()                             # [RED]

Xt = torch.tensor(Xtr, dtype=torch.float32, device=device)
yt = torch.tensor(ytr, dtype=torch.long, device=device) # [RED] long targets
Xv = torch.tensor(Xte, dtype=torch.float32, device=device)
yv = torch.tensor(yte, dtype=torch.long, device=device)

for epoch in range(25):
    model.train()
    opt.zero_grad()
    logits = model(Xt)
    loss = crit(logits, yt)
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        vloss = crit(model(Xv), yv).item()
    print(f"epoch {epoch:02d} | train {loss.item():.4f} | val {vloss:.4f}")

torch.save(model.state_dict(), MODEL_OUT)                # [RED]
print(f"Saved learned controller to {MODEL_OUT}")
