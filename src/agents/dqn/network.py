import math

import torch
import torch.nn as nn


def hidden_layer(inputs, outputs, layer_norm):
    """Linear layer and ReLU, with optional LayerNorm (Ba et al., 2016) between them.

    LayerNorm rescales a layer's values for each state to a steady average and spread.
    """
    if layer_norm:
        return [nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.ReLU()]
    return [nn.Linear(inputs, outputs), nn.ReLU()]


class QNetwork(nn.Module):
    def __init__(self, state_dim, num_actions=4, hidden=128, layer_norm=False):
        super().__init__()
        # No activation on the output: Q-values can be negative.
        self.net = nn.Sequential(
            *hidden_layer(state_dim, hidden, layer_norm),
            *hidden_layer(hidden, hidden, layer_norm),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x):
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling network (Wang et al., 2016): Q(s, a) = V(s) + A(s, a) - mean of A(s, .)."""

    def __init__(self, state_dim, num_actions=4, hidden=128, layer_norm=False):
        super().__init__()
        # Each stream is half width, so the total size is about the same as QNetwork.
        stream = hidden // 2
        self.shared = nn.Sequential(*hidden_layer(state_dim, hidden, layer_norm))
        self.value = nn.Sequential(*hidden_layer(hidden, stream, layer_norm), nn.Linear(stream, 1))
        self.advantage = nn.Sequential(*hidden_layer(hidden, stream, layer_norm), nn.Linear(stream, num_actions))

    def forward(self, x):
        features = self.shared(x)
        value = self.value(features)
        advantage = self.advantage(features)
        # dim=-1 is the action dimension for both a single state and a batch.
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class HLGaussNetwork(nn.Module):
    """HL-Gauss (Imani and White, 2018; Farebrother et al., 2024).

    Each action gets a probability for every payoff bin instead of one score. The Q-value is the
    average payoff under those probabilities, so forward() returns Q-values like the other networks.
    Payoffs are in big blinds. A hand cannot win or lose more than 25, so -30 to 30 leaves a margin.
    """

    def __init__(self, state_dim, num_actions=4, hidden=128, dueling=False, layer_norm=False,
                 v_min=-30.0, v_max=30.0, num_bins=60, sigma_ratio=0.75):
        super().__init__()
        self.num_actions = num_actions
        self.num_bins = num_bins
        self.dueling = dueling
        self.sigma = sigma_ratio * (v_max - v_min) / num_bins  # 0.75 bin widths, as in the 2024 paper

        edges = torch.linspace(v_min, v_max, num_bins + 1)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centres", (edges[:-1] + edges[1:]) / 2, persistent=False)

        if dueling:
            stream = hidden // 2
            self.shared = nn.Sequential(*hidden_layer(state_dim, hidden, layer_norm))
            self.value = nn.Sequential(*hidden_layer(hidden, stream, layer_norm), nn.Linear(stream, num_bins))
            self.advantage = nn.Sequential(
                *hidden_layer(hidden, stream, layer_norm), nn.Linear(stream, num_actions * num_bins)
            )
        else:
            self.net = QNetwork(state_dim, num_actions * num_bins, hidden, layer_norm)

    def logits(self, x):
        """Unnormalised log probabilities, shape (..., num_actions, num_bins)."""
        shape = (self.num_actions, self.num_bins)
        if not self.dueling:
            return self.net(x).unflatten(-1, shape)
        features = self.shared(x)
        value = self.value(features).unsqueeze(-2)
        advantage = self.advantage(features).unflatten(-1, shape)
        # Dueling is applied to each bin separately, as Rainbow does with C51.
        return value + advantage - advantage.mean(dim=-2, keepdim=True)

    def q_values(self, logits):
        return (torch.softmax(logits, dim=-1) * self.centres).sum(dim=-1)

    def forward(self, x):
        return self.q_values(self.logits(x))

    def target_probs(self, target):
        """Turn each target into the probability a bell curve centred on it gives to every bin."""
        target = target.clamp(self.edges[0], self.edges[-1]).unsqueeze(-1)
        cdf = 0.5 * (1 + torch.erf((self.edges - target) / (self.sigma * math.sqrt(2))))
        probs = cdf[..., 1:] - cdf[..., :-1]
        return probs / probs.sum(dim=-1, keepdim=True)


if __name__ == "__main__":
    # Smoke test: python -m agents.dqn.network
    state_dim = 164
    net = QNetwork(state_dim)
    out = net(torch.randn(5, state_dim))
    print("output shape:", out.shape)  # expect torch.Size([5, 4])
