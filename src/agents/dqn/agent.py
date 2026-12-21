import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from agents.dqn.network import DuelingQNetwork, HLGaussNetwork, QNetwork
from agents.dqn.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer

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
        double=False,
        dueling=False,
        per=False,
        per_alpha=0.6,
        per_beta_start=0.4,
        per_beta_steps=150_000,  # counted in decisions, not hands
        n_step=1,  # decisions covered by each learning target, 1 is ordinary DQN
        mse=False,  # squared error loss instead of Huber
        max_grad_norm=10.0,  # only used with mse
        hl_gauss=False,  # predict payoff bins and train with cross-entropy instead of Huber
        layer_norm=False,
    ):
        # Saved in checkpoints so from_checkpoint can rebuild the same agent.
        self.config = {
            "state_dim": state_dim,
            "num_actions": num_actions,
            "hidden": hidden,
            "lr": lr,
            "gamma": gamma,
            "buffer_size": buffer_size,
            "batch_size": batch_size,
            "eps_start": eps_start,
            "eps_end": eps_end,
            "eps_decay_steps": eps_decay_steps,
            "target_update": target_update,
            "warmup": warmup,
            "double": double,
            "dueling": dueling,
            "per": per,
            "per_alpha": per_alpha,
            "per_beta_start": per_beta_start,
            "per_beta_steps": per_beta_steps,
            "n_step": n_step,
            "mse": mse,
            "max_grad_norm": max_grad_norm,
            "hl_gauss": hl_gauss,
            "layer_norm": layer_norm,
        }

        if mse and hl_gauss:
            raise ValueError("mse and hl_gauss are different losses, so only one can be used.")

        self.settings = self.config  # train.py writes this to final_results.json
        self.use_raw = False  # RLCard: we return action ids, not strings

        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_decay_steps = eps_decay_steps
        self.target_update = target_update
        self.warmup = warmup
        self.double = double
        self.per = per
        self.per_beta_start = per_beta_start
        self.per_beta_steps = per_beta_steps
        self.n_step = n_step
        self.mse = mse
        self.max_grad_norm = max_grad_norm
        self.hl_gauss = hl_gauss
        self.recent = deque()  # decisions from this hand that are still waiting for their n-step reward

        if hl_gauss:
            self.q_net = HLGaussNetwork(state_dim, num_actions, hidden, dueling, layer_norm)
            self.target_net = HLGaussNetwork(state_dim, num_actions, hidden, dueling, layer_norm)
        else:
            network = DuelingQNetwork if dueling else QNetwork
            self.q_net = network(state_dim, num_actions, hidden, layer_norm)
            self.target_net = network(state_dim, num_actions, hidden, layer_norm)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = PrioritizedReplayBuffer(buffer_size, per_alpha) if per else ReplayBuffer(buffer_size)
        self.total_steps = 0
        self.last_loss = None

    def epsilon(self):
        progress = self.total_steps / self.eps_decay_steps
        return max(self.eps_end, self.eps_start - progress * (self.eps_start - self.eps_end))

    def per_beta(self):
        # Rises to 1, so the importance sampling correction is complete by the end of training.
        progress = min(1.0, self.total_steps / self.per_beta_steps)
        return self.per_beta_start + progress * (1 - self.per_beta_start)

    def greedy_action(self, state):
        with torch.no_grad():
            obs = torch.as_tensor(state["obs"], dtype=torch.float32)
            q = self.q_net(obs).numpy()
        q[~legal_mask(state)] = -np.inf
        return int(np.argmax(q))

    def step(self, state):
        if random.random() < self.epsilon():
            return random.choice(list(state["legal_actions"].keys()))
        return self.greedy_action(state)

    def eval_step(self, state):
        return self.greedy_action(state), {}  # RLCard expects (action, info)

    def feed(self, transition):
        _, _, _, next_state, done = transition
        self.recent.append(transition)
        if done:
            # The hand is over, so every waiting decision now has all of its rewards.
            while self.recent:
                self.store_oldest(next_state, done)
        elif len(self.recent) == self.n_step:
            self.store_oldest(next_state, done)
        self.total_steps += 1

        if len(self.buffer) >= self.warmup:
            self.learn()

        if self.total_steps % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def store_oldest(self, next_state, done):
        # R = r_1 + gamma * r_2 + ... over the waiting decisions, followed by the state after them.
        n_step_reward = sum(self.gamma**k * t[2] for k, t in enumerate(self.recent))
        state, action = self.recent.popleft()[:2]
        self.buffer.push(
            state["obs"], action, n_step_reward, next_state["obs"], legal_mask(next_state), done
        )

    def learn(self):
        if self.per:
            batch, slots, weights = self.buffer.sample(self.batch_size, self.per_beta())
        else:
            batch = self.buffer.sample(self.batch_size)
        obs, actions, rewards, next_obs, next_mask, dones = batch

        # Q(s, a) for the action actually taken in each row.
        if self.hl_gauss:
            logits = self.q_net.logits(obs)[torch.arange(len(actions)), actions]
            q_pred = self.q_net.q_values(logits)
        else:
            q_pred = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next = self.target_net(next_obs).masked_fill(~next_mask, float("-inf"))
            if self.double:
                # Double DQN: the online network picks the action, the target network gives its value.
                online_next = self.q_net(next_obs).masked_fill(~next_mask, float("-inf"))
                best_actions = online_next.argmax(dim=1)
                max_next = q_next.gather(1, best_actions.unsqueeze(1)).squeeze(1)
            else:
                max_next = q_next.max(dim=1).values
            # A next state with no legal actions gives -inf, and 0 * -inf = nan, so set it to 0.
            max_next = torch.where(next_mask.any(dim=1), max_next, torch.zeros_like(max_next))
            # Shorter returns only happen when the hand ends, where (1 - dones) removes this term.
            target = rewards + self.gamma**self.n_step * (1 - dones) * max_next

        if self.hl_gauss:
            # Cross-entropy between the predicted bins and a bell curve centred on the same target.
            losses = F.cross_entropy(logits, self.q_net.target_probs(target), reduction="none")
        elif self.mse:
            # Squared error settles on the average payoff. Huber underweights rare large payoffs.
            # The 0.5 makes it equal to Huber for errors below 1.
            losses = 0.5 * F.mse_loss(q_pred, target, reduction="none")
        else:
            losses = F.smooth_l1_loss(q_pred, target, reduction="none")

        if self.per:
            loss = (weights * losses).mean()
            self.buffer.update_priorities(slots, (target - q_pred).detach().numpy())
        else:
            loss = losses.mean()
        self.optimizer.zero_grad()
        loss.backward()
        if self.mse:
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.last_loss = loss.item()

    def save_checkpoint(self, folder, filename):
        checkpoint = {
            "config": self.config,
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
        }
        torch.save(checkpoint, os.path.join(folder, filename))

    @classmethod
    def from_checkpoint(cls, checkpoint):
        # The replay buffer is not saved, so a reloaded agent starts with an empty one.
        agent = cls(**checkpoint["config"])
        agent.q_net.load_state_dict(checkpoint["q_net"])
        agent.target_net.load_state_dict(checkpoint["target_net"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.total_steps = checkpoint["total_steps"]
        return agent
