import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, state_dim, num_actions=4, hidden=128):
        super().__init__()
        # No activation on the output: Q-values can be negative.
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    # Smoke test: python -m agents.dqn.network
    state_dim = 164
    net = QNetwork(state_dim)
    out = net(torch.randn(5, state_dim))
    print("output shape:", out.shape)  # expect torch.Size([5, 4])
