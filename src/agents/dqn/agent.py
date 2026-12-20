import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from agents.dqn.network import DuelingQNetwork, QNetwork
from agents.dqn.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer

NUM_ACTIONS = 4  # 0 call, 1 raise, 2 fold, 3 check


def legal_mask(state):
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    mask[list(state["legal_actions"].keys())] = True
    return mask


def project_distribution(next_probs, rewards, dones, gamma, z, v_min, v_max):
    """Phi_z: project the target distribution onto the fixed support z (Bellemare et al., 2017, Algorithm 1).

    next_probs: [B, N] p_j(s', a*) from the target network.
    rewards, dones: [B]. gamma: discount for the step (gamma^n for n-step returns; here n = 1).
    Returns m: [B, N], the projected target distribution. Each row sums to 1.
    """
    batch_size, num_atoms = next_probs.shape
    delta_z = (v_max - v_min) / (num_atoms - 1)

    # Tz_j = r + gamma * (1 - done) * z_j, clamped to [V_MIN, V_MAX]. On a terminal step every Tz_j = r.
    tz = rewards.unsqueeze(1) + gamma * (1 - dones).unsqueeze(1) * z.unsqueeze(0)
    tz = tz.clamp(v_min, v_max)

    # b_j = (Tz_j - V_MIN) / delta_z is Tz_j's fractional position on the support; l and u are the atoms either side.
    # The clamp guards against floating point error pushing b just past the last atom.
    b = ((tz - v_min) / delta_z).clamp(0, num_atoms - 1)
    l = b.floor().long()
    u = b.ceil().long()

    # m_l += p_j * (u - b) and m_u += p_j * (b - l): the closer atom gets more of the mass.
    # When b is an integer, l == u and both weights are 0, so the mass would be lost:
    # adding (l == u) to the lower weight gives the whole p_j to that atom instead.
    lower_weight = next_probs * (u.float() - b + (l == u).float())
    upper_weight = next_probs * (b - l.float())

    # Vectorised over the batch: flatten [B, N] and offset each row's atom indices by row * N.
    offset = (torch.arange(batch_size) * num_atoms).unsqueeze(1)
    m = torch.zeros(batch_size * num_atoms)
    m.index_add_(0, (l + offset).view(-1), lower_weight.view(-1))
    m.index_add_(0, (u + offset).view(-1), upper_weight.view(-1))
    return m.view(batch_size, num_atoms)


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
        distributional=False,  # C51 (Bellemare et al., 2017) instead of one Q-value per action
        n_atoms=51,
        v_min=-25.0,  # Payoffs are in big blinds; heads-up limit hold'em can win or lose at most 25 BB.
        v_max=25.0,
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
            "distributional": distributional,
            "n_atoms": n_atoms,
            "v_min": v_min,
            "v_max": v_max,
        }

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
        self.distributional = distributional
        self.v_min, self.v_max = v_min, v_max
        if distributional:
            if n_atoms < 2 or v_min >= v_max:
                raise ValueError("C51 needs at least two atoms and v_min < v_max.")
            # The fixed support z_i = V_MIN + i * delta_z, i = 0..N-1.
            self.z = torch.linspace(v_min, v_max, n_atoms)
            self.delta_z = (v_max - v_min) / (n_atoms - 1)

        network = DuelingQNetwork if dueling else QNetwork
        atoms = n_atoms if distributional else None
        self.q_net = network(state_dim, num_actions, hidden, num_atoms=atoms)
        self.target_net = network(state_dim, num_actions, hidden, num_atoms=atoms)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = PrioritizedReplayBuffer(buffer_size, per_alpha) if per else ReplayBuffer(buffer_size)
        self.total_steps = 0
        self.last_loss = None
        self.last_mean_q = None  # mean Q(s, a) over the last batch, for the diagnostics CSV
        self.last_entropy = None  # mean entropy of p(s, a) over the last batch (C51 only)

    def epsilon(self):
        progress = self.total_steps / self.eps_decay_steps
        return max(self.eps_end, self.eps_start - progress * (self.eps_start - self.eps_end))

    def per_beta(self):
        # Rises to 1, so the importance sampling correction is complete by the end of training.
        progress = min(1.0, self.total_steps / self.per_beta_steps)
        return self.per_beta_start + progress * (1 - self.per_beta_start)

    def q_values(self, net, obs):
        """Q-values from net, shape [..., num_actions].

        For C51 the network gives a distribution over returns, and Q(s, a) = sum_i z_i * p_i(s, a) is its mean.
        """
        out = net(obs)
        if not self.distributional:
            return out
        return (F.softmax(out, dim=-1) * self.z).sum(dim=-1)

    def greedy_action(self, state):
        with torch.no_grad():
            obs = torch.as_tensor(state["obs"], dtype=torch.float32)
            q = self.q_values(self.q_net, obs).numpy()
        q[~legal_mask(state)] = -np.inf
        return int(np.argmax(q))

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
        if self.per:
            batch, slots, weights = self.buffer.sample(self.batch_size, self.per_beta())
        else:
            batch = self.buffer.sample(self.batch_size)
        obs, actions, rewards, next_obs, next_mask, dones = batch
        if self.distributional:
            loss_per_sample = self._distributional_loss(obs, actions, rewards, next_obs, next_mask, dones)
            if self.per:
                # The cross-entropy replaces |TD error| as the priority, as in Rainbow.
                loss = (weights * loss_per_sample).mean()
                self.buffer.update_priorities(slots, loss_per_sample.detach().numpy())
            else:
                loss = loss_per_sample.mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.last_loss = loss.item()
            return

        # Q(s, a) for the action actually taken in each row.
        q_pred = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        self.last_mean_q = q_pred.mean().item()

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
            target = rewards + self.gamma * (1 - dones) * max_next

        if self.per:
            loss = (weights * F.smooth_l1_loss(q_pred, target, reduction="none")).mean()
            self.buffer.update_priorities(slots, (target - q_pred).detach().numpy())
        else:
            loss = F.smooth_l1_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.last_loss = loss.item()

    def _distributional_loss(self, obs, actions, rewards, next_obs, next_mask, dones):
        """C51 loss for each row of the batch: the cross-entropy -sum_i m_i * log p_i(s, a)."""
        rows = torch.arange(len(actions))

        # log p_i(s, a) for the action actually taken: the log_softmax is over atoms only.
        log_probs = F.log_softmax(self.q_net(obs), dim=-1)[rows, actions]  # [B, N]

        with torch.no_grad():
            target_probs = F.softmax(self.target_net(next_obs), dim=-1)  # [B, A, N]
            if self.double:
                # Double DQN: the online network picks a*, the target network gives its distribution.
                next_q = self.q_values(self.q_net, next_obs)
            else:
                next_q = (target_probs * self.z).sum(dim=-1)
            # a* = argmax_a Q(s', a) over legal actions. With no legal actions argmax returns 0,
            # which is harmless: that only happens on terminal steps, where Tz = r ignores p(s', a*).
            best_actions = next_q.masked_fill(~next_mask, float("-inf")).argmax(dim=1)
            m = project_distribution(
                target_probs[rows, best_actions], rewards, dones, self.gamma, self.z, self.v_min, self.v_max
            )

            probs = log_probs.exp()
            self.last_mean_q = (probs * self.z).sum(dim=-1).mean().item()
            self.last_entropy = -(probs * log_probs).sum(dim=-1).mean().item()

        return -(m * log_probs).sum(dim=-1)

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
