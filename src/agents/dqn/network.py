import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """MLP Q-network.

    num_atoms=None: outputs one Q-value per action, shape [..., num_actions].
    num_atoms=N:    C51 (Bellemare et al., 2017) outputs N logits per action, shape [..., num_actions, N].
                    A softmax over the last dimension gives p_i(s, a), the probability of return z_i.
    """

    def __init__(self, state_dim, num_actions=4, hidden=128, num_atoms=None):
        super().__init__()
        self.num_actions = num_actions
        self.num_atoms = num_atoms
        # No activation on the output: Q-values (or logits) can be negative.
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions * (num_atoms or 1)),
        )

    def forward(self, x):
        out = self.net(x)
        if self.num_atoms is None:
            return out
        return out.view(*out.shape[:-1], self.num_actions, self.num_atoms)


class DuelingQNetwork(nn.Module):
    """Dueling network (Wang et al., 2016): Q(s, a) = V(s) + A(s, a) - mean of A(s, .).

    With num_atoms=N the same combination is done per atom on the logits, before the softmax,
    as in Rainbow (Hessel et al., 2018): V has N outputs and A has num_actions * N.
    """

    def __init__(self, state_dim, num_actions=4, hidden=128, num_atoms=None):
        super().__init__()
        self.num_actions = num_actions
        self.num_atoms = num_atoms
        atoms = num_atoms or 1
        # Each stream is half width, so the total size is about the same as QNetwork.
        stream = hidden // 2
        self.shared = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden, stream), nn.ReLU(), nn.Linear(stream, atoms))
        self.advantage = nn.Sequential(nn.Linear(hidden, stream), nn.ReLU(), nn.Linear(stream, num_actions * atoms))

    def forward(self, x):
        features = self.shared(x)
        value = self.value(features)
        advantage = self.advantage(features)
        if self.num_atoms is None:
            # dim=-1 is the action dimension for both a single state and a batch.
            return value + advantage - advantage.mean(dim=-1, keepdim=True)
        # [..., 1, N] value and [..., A, N] advantage; the mean is over actions (dim=-2), per atom.
        value = value.unsqueeze(-2)
        advantage = advantage.view(*advantage.shape[:-1], self.num_actions, self.num_atoms)
        return value + advantage - advantage.mean(dim=-2, keepdim=True)


if __name__ == "__main__":
    # Smoke test: python -m agents.dqn.network
    state_dim = 164
    net = QNetwork(state_dim)
    out = net(torch.randn(5, state_dim))
    print("output shape:", out.shape)  # expect torch.Size([5, 4])
    out = DuelingQNetwork(state_dim, num_atoms=51)(torch.randn(5, state_dim))
    print("C51 dueling logits shape:", out.shape)  # expect torch.Size([5, 4, 51])
