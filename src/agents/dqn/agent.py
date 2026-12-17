import random

import numpy as np
import torch
import torch.nn.functional as F

from agents.dqn.network import QNetwork
from agents.dqn.replay_buffer import ReplayBuffer

NUM_ACTIONS = 4  # 0 call, 1 raise, 2 fold, 3 check


def legal_mask(state):
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    mask[list(state["legal_actions"].keys())] = True
    return mask


class DQNAgent:
    def __init__(
        self,
        state_dim,  # pass env.state_shape[0][0]
        num_actions=NUM_ACTIONS,
        hidden=128,
        lr=1e-4,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=64,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=50_000,
        target_update=1_000,
        warmup=1_000,
        
    ):
        self.use_raw = False  # RLCard: we return action ids, not strings

        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_decay_steps = eps_decay_steps
        self.target_update = target_update
        self.warmup = warmup

        self.q_net = QNetwork(state_dim, num_actions, hidden)
        self.target_net = QNetwork(state_dim, num_actions, hidden)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.total_steps = 0
        self.last_loss = None
        self.unnecessary_folds = 0
        self.fold_and_check_available = 0

    def epsilon(self):
        progress = self.total_steps / self.eps_decay_steps
        return max(self.eps_end, self.eps_start - progress * (self.eps_start - self.eps_end))

    def greedy_action(self, state):
        with torch.no_grad():
            obs = torch.as_tensor(state["obs"], dtype=torch.float32)
            q = self.q_net(obs).numpy()
        q[~legal_mask(state)] = -np.inf
        action = int(np.argmax(q))  

        legal_actions = state["legal_actions"]

        if 2 in legal_actions and 3 in legal_actions:
            self.fold_and_check_available += 1

            if action == 2:
                self.unnecessary_folds += 1

        return action 

    def step(self, state):
        if random.random() < self.epsilon():
            return random.choice(list(state["legal_actions"].keys()))
        return self.greedy_action(state)

    def eval_step(self, state):
        return self.greedy_action(state), {}  # RLCard expects (action, info)

    def feed(self, transition):
        state, action, reward, next_state, done = transition
        self.buffer.push(
            state["obs"], action, reward, next_state["obs"], legal_mask(next_state), done
        )
        self.total_steps += 1

        if len(self.buffer) >= self.warmup:
            self.learn()

        if self.total_steps % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def learn(self):
        obs, actions, rewards, next_obs, next_mask, dones = self.buffer.sample(self.batch_size)

        # Q(s, a) for the action actually taken in each row.
        q_pred = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next = self.target_net(next_obs).masked_fill(~next_mask, float("-inf"))
            max_next = q_next.max(dim=1).values
            # A next state with no legal actions gives -inf, and 0 * -inf = nan, so set it to 0.
            max_next = torch.where(next_mask.any(dim=1), max_next, torch.zeros_like(max_next))
            target = rewards + self.gamma * (1 - dones) * max_next

        loss = F.smooth_l1_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.last_loss = loss.item()

    
    def save_checkpoint(self, directory, filename):
        import os

        os.makedirs(directory, exist_ok=True)

        # The replay buffer is left out: at 100k transitions it makes every
        # checkpoint hundreds of MB, and nothing reloads it.
        checkpoint = {
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
        }

        torch.save(
            checkpoint,
            os.path.join(directory, filename)
        )
