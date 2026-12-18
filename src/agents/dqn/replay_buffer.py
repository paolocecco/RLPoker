import random
from collections import deque

import numpy as np
import torch


def to_tensors(batch):
    obs, actions, rewards, next_obs, next_mask, dones = zip(*batch)
    return (
        torch.as_tensor(np.array(obs), dtype=torch.float32),
        torch.as_tensor(actions, dtype=torch.int64),
        torch.as_tensor(rewards, dtype=torch.float32),
        torch.as_tensor(np.array(next_obs), dtype=torch.float32),
        torch.as_tensor(np.array(next_mask), dtype=torch.bool),
        torch.as_tensor(dones, dtype=torch.float32),
    )


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        # Oldest transitions are dropped once full.
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, next_mask, done):
        # next_mask marks the legal actions in next_obs, so the target only maxes over those.
        self.buffer.append((obs, action, reward, next_obs, next_mask, done))

    def sample(self, batch_size):
        return to_tensors(random.sample(self.buffer, batch_size))

    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """Proportional prioritised experience replay (Schaul et al., 2016).

    Transition i is sampled with probability p_i^alpha / sum_k p_k^alpha, where p_i = |TD error| + eps.
    The priorities are stored in a sum tree: each node holds the sum of its two children, so the root
    (index 1) holds the total, and sampling and updating take O(log n).
    """

    def __init__(self, capacity=100_000, alpha=0.6, eps=1e-6):
        self.capacity = capacity
        self.alpha = alpha
        self.eps = eps
        self.data = []
        self.next_slot = 0  # where the next transition goes, overwriting the oldest once full
        self.num_leaves = 1
        while self.num_leaves < capacity:
            self.num_leaves *= 2
        self.tree = np.zeros(2 * self.num_leaves)  # leaf for slot i is at num_leaves + i
        self.max_priority = 1.0

    def push(self, obs, action, reward, next_obs, next_mask, done):
        transition = (obs, action, reward, next_obs, next_mask, done)
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.next_slot] = transition
        # A new transition has no TD error yet, so it gets the highest priority seen so far.
        self._set_priorities(np.array([self.next_slot]), self.max_priority)
        self.next_slot = (self.next_slot + 1) % self.capacity

    def sample(self, batch_size, beta):
        # Split the total into equal segments and draw one value from each.
        total = self.tree[1]
        values = (np.arange(batch_size) + np.random.random(batch_size)) * total / batch_size

        # Walk down from the root: go left if the value falls in the left child, otherwise go right.
        nodes = np.ones(batch_size, dtype=np.int64)
        while nodes[0] < self.num_leaves:
            left = 2 * nodes
            go_right = values >= self.tree[left]
            values = np.where(go_right, values - self.tree[left], values)
            nodes = left + go_right
        slots = np.minimum(nodes - self.num_leaves, len(self.data) - 1)  # guards against rounding

        # Importance sampling weights correct for sampling some transitions more often than others.
        probs = self.tree[self.num_leaves + slots] / total
        weights = (len(self.data) * probs) ** -beta
        weights /= weights.max()

        batch = to_tensors([self.data[i] for i in slots])
        return batch, slots, torch.as_tensor(weights, dtype=torch.float32)

    def update_priorities(self, slots, td_errors):
        priorities = np.abs(td_errors) + self.eps
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self._set_priorities(slots, priorities)

    def _set_priorities(self, slots, priorities):
        nodes = self.num_leaves + slots
        self.tree[nodes] = priorities ** self.alpha
        while nodes[0] > 1:
            nodes = nodes // 2
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]

    def __len__(self):
        return len(self.data)


if __name__ == "__main__":
    # Smoke test: python -m agents.dqn.replay_buffer
    buf = ReplayBuffer(capacity=10)
    for i in range(20):
        mask = np.array([True, True, False, True])
        buf.push(np.zeros(164), i % 4, 0.0, np.ones(164), mask, i % 5 == 0)
    print("len:", len(buf))  # expect 10
    for t in buf.sample(4):
        print(t.dtype, tuple(t.shape))
