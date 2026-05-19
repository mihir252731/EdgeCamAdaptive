# control/learned_controller.py
import torch, torch.nn as nn

class TinyMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, out_dim)
        )
    def forward(self, x): return self.net(x)

class LearnedController:
    def __init__(self, configs, model_path, device=None):
        self.configs = configs
        self.max_idx = len(configs) - 1
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = TinyMLP(4, len(configs)).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.idx = min(1, self.max_idx)

    def step(self, ewma_ms, dt_ms, n_boxes):
        x = torch.tensor([[ewma_ms, dt_ms, n_boxes, self.idx]], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(x)
            pred = int(torch.argmax(logits, dim=1).item())
        # clamp and hold a little to avoid chatter (optional)
        self.idx = max(0, min(pred, self.max_idx))
        tier, imgsz = self.configs[self.idx]
        return tier, imgsz
