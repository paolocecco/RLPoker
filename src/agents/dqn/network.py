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


class DuelingQNetwork(nn.Module):
    """Dueling network (Wang et al., 2016): Q(s, a) = V(s) + A(s, a) - mean of A(s, .)."""

    def __init__(self, state_dim, num_actions=4, hidden=128):
        super().__init__()
        # Each stream is half width, so the total size is about the same as QNetwork.
        stream = hidden // 2
        self.shared = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden, stream), nn.ReLU(), nn.Linear(stream, 1))
        self.advantage = nn.Sequential(nn.Linear(hidden, stream), nn.ReLU(), nn.Linear(stream, num_actions))

    def forward(self, x):
        features = self.shared(x)
        value = self.value(features)
        advantage = self.advantage(features)
        # dim=-1 is the action dimension for both a single state and a batch.
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


if __name__ == "__main__":
    # Smoke test: python -m agents.dqn.network
    state_dim = 164
    net = QNetwork(state_dim)
    out = net(torch.randn(5, state_dim))
    print("output shape:", out.shape)  # expect torch.Size([5, 4])
