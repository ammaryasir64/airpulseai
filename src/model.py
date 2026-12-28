"""Dataset, DataLoader aur MLP.
Test (ek training batch aur tensor shapes): python -m src.model
"""
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .features import FEATURES, HORIZON, arrays

SEED = 42
AQI_NOW = FEATURES.index("aqi_lag0")


class AQIDataset(Dataset):
    """Ek sample = (24 features, aglay 24 ghanton ka AQI)."""

    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


def make_loader(part, batch_size, shuffle=False):
    # Train mein shuffle theek hai: har sample mukammal hai aur split pehle time se ho chuka hai
    return DataLoader(AQIDataset(*arrays(part)), batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED))


class MLP(nn.Module):
    """24 -> 128 (ReLU) -> 64 (ReLU) -> 24. Andar scaling karta hai, output asal AQI mein."""

    def __init__(self, hidden=(128, 64), dropout=0.0, delta=False):
        super().__init__()
        self.delta = delta  # True: model "abhi ke AQI se kitni tabdeeli" seekhta hai
        layers, size = [], len(FEATURES)
        for width in hidden:
            layers += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(dropout)]
            size = width
        layers.append(nn.Linear(size, HORIZON))
        self.net = nn.Sequential(*layers)
        # buffers model ke sath save hote hain, lekin train nahi hote
        self.register_buffer("x_mean", torch.zeros(len(FEATURES)))
        self.register_buffer("x_std", torch.ones(len(FEATURES)))
        self.register_buffer("y_mean", torch.zeros(HORIZON))
        self.register_buffer("y_std", torch.ones(HORIZON))

    def fit_scaler(self, X, Y):
        """Sirf TRAIN data dena hai, warna leakage."""
        X, Y = torch.as_tensor(X), torch.as_tensor(Y)
        if self.delta:
            Y = Y - X[:, [AQI_NOW]]
        self.x_mean.copy_(X.mean(0))
        self.x_std.copy_(X.std(0).clamp_min(1e-6))
        self.y_mean.copy_(Y.mean(0))
        self.y_std.copy_(Y.std(0).clamp_min(1e-6))

    def forward(self, x):
        out = self.net((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean
        return out + x[:, [AQI_NOW]] if self.delta else out  # shape [batch, 24]


if __name__ == "__main__":
    from .data import DATA_END, load
    from .features import make_dataset, split

    torch.manual_seed(SEED)
    train = split(make_dataset(load(until=DATA_END)))[0]
    model = MLP()
    model.fit_scaler(*arrays(train))
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    xb, yb = next(iter(make_loader(train, 64, shuffle=True)))
    print("input ", tuple(xb.shape), "| target", tuple(yb.shape))
    h = (xb - model.x_mean) / model.x_std
    for layer in model.net:
        h = layer(h)
        print(f"{layer.__class__.__name__:8s} -> {tuple(h.shape)}")

    model.train()
    optimizer.zero_grad()           # purane gradients saaf
    loss = loss_fn(model(xb), yb)   # forward pass aur loss
    loss.backward()                 # gradients nikalo
    optimizer.step()                # weights update
    print(f"loss {loss.item():.1f} | first layer gradient norm {model.net[0].weight.grad.norm().item():.1f}")
    print("trainable parameters:", sum(p.numel() for p in model.parameters()))
