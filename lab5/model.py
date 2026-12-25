import torch
from torch import nn


class Head(nn.Module):
    def __init__(self, mode, dropout):
        super().__init__()
        self.mode = mode
        self.text = nn.Linear(512, 128) if mode != "image" else None
        self.image = nn.Linear(512, 128) if mode != "text" else None
        if mode in ("gate", "weighted"):
            self.gate = nn.Linear(256, 1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(256 if mode=="concat" else 128, 3))

    def forward(self, x, mask=None):
        if self.mode == "image":
            return self.classifier(self.image(x[:,1]).relu())
        t = self.text(x[:,0]).relu()
        if self.mode == "text":
            return self.classifier(t)
        v = self.image(x[:,1]).relu()
        if mask == "text_only":
            v = torch.zeros_like(v)
        if mask == "image_only":
            t = torch.zeros_like(t)
        both = torch.cat([t,v], dim=1)
        if self.mode == "concat":
            return self.classifier(both)
        alpha = 0.5 if self.mode == "equal" else self.gate(both).sigmoid()
        return self.classifier(alpha*t + (1-alpha)*v)
