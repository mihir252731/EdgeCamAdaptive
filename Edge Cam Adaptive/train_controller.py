import pandas as pd # [RED] pandas (docs)
import numpy as np # [RED] numpy (docs)
import torch # [RED] torch (docs: https://pytorch.org/docs/stable/)
import torch.nn as nn # [RED]
from sklearn.model_selection import train_test_split # [RED] scikit-learn (docs: https://scikit-learn.org/stable/)


class TinyMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), # [RED] nn.Linear
            nn.ReLU(), # [RED] nn.ReLU
            nn.Linear(32, out_dim) # [RED]
        )
    def forward(self, x):
        return self.net(x)


# Load your controller_train.csv (produced by Day 1 logging in realtime/eval scripts soon)
df = pd.read_csv('logs/controller_train.csv')
X = df[['ewma_ms','dt_ms','n_boxes','cur_idx']].values.astype('float32')
y = df['next_idx'].values.astype('int64')


Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)


device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = TinyMLP(in_dim=X.shape[1], out_dim=df['next_idx'].max()+1).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3) # [RED] torch.optim.Adam
crit = nn.CrossEntropyLoss() # [RED] nn.CrossEntropyLoss


Xt = torch.from_numpy(Xtr).to(device)
Xv = torch.from_numpy(Xte).to(device)
yt = torch.from_numpy(ytr).to(device)
yv = torch.from_numpy(yte).to(device)


for epoch in range(20):
    model.train()
    opt.zero_grad() # [RED] opt.zero_grad
    logits = model(Xt)
    loss = crit(logits, yt)
    loss.backward() # [RED] loss.backward
    opt.step() # [RED] opt.step


    model.eval()
    with torch.no_grad(): # [RED] torch.no_grad
        val = crit(model(Xv), yv).item()
    print(f"epoch {epoch}: train={loss.item():.4f}, val={val:.4f}")


# Save the learned controller
torch.save(model.state_dict(), 'logs/tiny_mlp_controller.pt') # [RED] torch.save
print('Saved logs/tiny_mlp_controller.pt')