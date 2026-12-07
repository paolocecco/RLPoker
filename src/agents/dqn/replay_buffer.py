import random
from collections import deque

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        # Oldest transitions are dropped once full.
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, next_mask, done):
        # next_mask marks the legal actions in next_obs, so the target only maxes over those.
        self.buffer.append((obs, action, reward, next_obs, next_mask, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, next_mask, dones = zip(*batch)
        return (
            torch.as_tensor(np.array(obs), dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.int64),
            torch.as_tensor(rewards, dtype=torch.float32),
            torch.as_tensor(np.array(next_obs), dtype=torch.float32),
            torch.as_tensor(np.array(next_mask), dtype=torch.bool),
            torch.as_tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


if __name__ == "__main__":
    # Smoke test: python -m agents.dqn.replay_buffer
    buf = ReplayBuffer(capacity=10)
    for i in range(20):
        mask = np.array([True, True, False, True])
        buf.push(np.zeros(164), i % 4, 0.0, np.ones(164), mask, i % 5 == 0)
    print("len:", len(buf))  # expect 10
    for t in buf.sample(4):
        print(t.dtype, tuple(t.shape))
