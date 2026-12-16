# Discrete SAC using the existing TrainingEnv feed/checkpoint interfaces.

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn


def make_network(observation_size, hidden_size, num_actions):
    return nn.Sequential(
        nn.Linear(observation_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, num_actions),
    )


class SACAgent:
    use_raw = False

    def __init__(
        self,
        state_dim,
        num_actions=4,
        hidden_size=128,
        batch_size=128,
        buffer_size=10000,
        seed=42,
        lr=0.0003,
        gamma=1.0,
        tau=0.005,
        warmup=1000,
        initial_alpha=0.1,
        entropy_ratio=0.3,
        env_config=None,
    ):
        self.settings = {
            "state_dim": state_dim,
            "num_actions": num_actions,
            "hidden_size": hidden_size,
            "batch_size": batch_size,
            "buffer_size": buffer_size,
            "seed": seed,
            "lr": lr,
            "gamma": gamma,
            "tau": tau,
            "warmup": warmup,
            "initial_alpha": initial_alpha,
            "entropy_ratio": entropy_ratio,
            "env_config": copy.deepcopy(env_config),
        }
        self.observation_size = state_dim
        self.num_actions = num_actions
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.name = "SAC"
        self.env_config = copy.deepcopy(env_config)
        self.gamma = gamma
        self.tau = tau
        self.warmup = warmup
        self.entropy_ratio = entropy_ratio
        self.learning_rate = lr
        # Evaluation has its own generator so it does not affect training samples.
        self.rng = np.random.default_rng(seed)
        self.eval_rng = np.random.default_rng(seed + 10000)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = make_network(state_dim, hidden_size, num_actions)
            self.critic1 = make_network(state_dim, hidden_size, num_actions)
            self.critic2 = make_network(state_dim, hidden_size, num_actions)
        # Target critics follow the learned critics slowly instead of receiving gradients.
        self.target1 = copy.deepcopy(self.critic1)
        self.target2 = copy.deepcopy(self.critic2)
        self.target1.requires_grad_(False)
        self.target2.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate)
        critic_parameters = list(self.critic1.parameters()) + list(self.critic2.parameters())
        self.critic_optimizer = torch.optim.Adam(critic_parameters, lr=self.learning_rate)
        self.log_alpha = torch.tensor(np.log(initial_alpha), dtype=torch.float32, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.learning_rate)
        self.buffer = []
        self.buffer_position = 0
        self.total_steps = 0
        self.updates = 0
        self.last_metrics = None

    def observation(self, state):
        values = np.array(state["obs"], dtype=np.float32, copy=True)
        if values.shape != (self.observation_size,):
            raise ValueError("The observation size does not match this SAC model.")
        return values

    def legal_mask(self, state):
        mask = np.zeros(self.num_actions, dtype=bool)
        for action in state["legal_actions"]:
            if not 0 <= action < self.num_actions:
                raise ValueError("The environment supplied an unknown action ID.")
            mask[action] = True
        if not mask.any():
            raise ValueError("There are no legal actions in this decision state.")
        return mask

    def policy(self, observations, masks):
        if not masks.any(dim=-1).all():
            raise ValueError("A policy needs at least one legal action per state.")
        logits = self.actor(observations)
        # Exclude illegal actions before turning scores into probabilities.
        logits = logits.masked_fill(~masks, float("-inf"))
        log_probabilities = torch.log_softmax(logits, dim=-1)
        probabilities = log_probabilities.exp()
        # Avoid multiplying zero probabilities by negative infinity in the losses.
        log_probabilities = log_probabilities.masked_fill(~masks, 0.0)
        return probabilities, log_probabilities

    def action_probabilities(self, state):
        observation = torch.tensor(self.observation(state)).unsqueeze(0)
        mask = torch.tensor(self.legal_mask(state)).unsqueeze(0)
        with torch.no_grad():
            probabilities, _ = self.policy(observation, mask)
        return probabilities[0].numpy()

    def choose_action(self, state, deterministic=False, rng=None):
        probabilities = self.action_probabilities(state).astype(np.float64)
        probabilities = probabilities / probabilities.sum()
        if deterministic:
            return int(np.argmax(probabilities))
        if rng is None:
            rng = self.rng
        return int(rng.choice(self.num_actions, p=probabilities))

    def step(self, state):
        # Collect initial experience using random legal actions.
        if self.total_steps < self.warmup:
            return int(self.rng.choice(list(state["legal_actions"])))
        return self.choose_action(state)

    def eval_step(self, state):
        action = self.choose_action(state, rng=self.eval_rng)
        return action, {"probs": self.action_probabilities(state).tolist()}

    def raw_action(self, state):
        names = ["call", "raise", "fold", "check"]
        action, _ = self.eval_step(state)
        return names[action]

    def feed(self, transition):
        state, action, reward, next_state, done = transition
        observation = self.observation(state)
        mask = self.legal_mask(state)
        if not 0 <= action < self.num_actions or not mask[action]:
            raise ValueError("Cannot learn from an illegal action.")
        if not np.isfinite(reward):
            raise ValueError("The reward must be finite.")
        # A finished hand has no future decision to learn from.
        if done:
            next_observation = np.zeros(self.observation_size, dtype=np.float32)
            next_mask = np.zeros(self.num_actions, dtype=bool)
        else:
            next_observation = self.observation(next_state)
            next_mask = self.legal_mask(next_state)
        transition = {
            "state": observation,
            "mask": mask,
            "action": int(action),
            "reward": float(reward),
            "next_state": next_observation,
            "next_mask": next_mask,
            "done": bool(done),
        }
        # Once replay is full, replace the oldest decisions in a loop.
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(transition)
        else:
            self.buffer[self.buffer_position] = transition
        self.buffer_position = (self.buffer_position + 1) % self.buffer_size
        self.total_steps += 1
        if self.total_steps >= self.warmup and len(self.buffer) >= self.batch_size:
            self.last_metrics = self.learn()

    def calculate_targets(self, rewards, next_states, next_masks, dones):
        with torch.no_grad():
            targets = rewards.clone()
            # Only continuing hands add a future value; terminal targets are the payoff.
            active = ~dones
            if active.any():
                probabilities, logs = self.policy(next_states[active], next_masks[active])
                minimum_q = torch.minimum(self.target1(next_states[active]), self.target2(next_states[active]))
                alpha = self.log_alpha.exp()
                next_values = (probabilities * (minimum_q - alpha * logs)).sum(dim=1)
                targets[active] += self.gamma * next_values
        return targets

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return None
        # Mix past decisions from different hands into one learning batch.
        indices = self.rng.choice(len(self.buffer), size=self.batch_size, replace=False)
        batch = [self.buffer[int(index)] for index in indices]
        states = torch.tensor(np.array([item["state"] for item in batch]), dtype=torch.float32)
        masks = torch.tensor(np.array([item["mask"] for item in batch]), dtype=torch.bool)
        actions = torch.tensor([item["action"] for item in batch], dtype=torch.long)
        rewards = torch.tensor([item["reward"] for item in batch], dtype=torch.float32)
        next_states = torch.tensor(np.array([item["next_state"] for item in batch]), dtype=torch.float32)
        next_masks = torch.tensor(np.array([item["next_mask"] for item in batch]), dtype=torch.bool)
        dones = torch.tensor([item["done"] for item in batch], dtype=torch.bool)

        # Train both critics to predict reward plus the next state's soft value.
        targets = self.calculate_targets(rewards, next_states, next_masks, dones)
        q1 = self.critic1(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2 = self.critic2(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        critic_loss = ((q1 - targets) ** 2).mean() + ((q2 - targets) ** 2).mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_parameters = list(self.critic1.parameters()) + list(self.critic2.parameters())
        nn.utils.clip_grad_norm_(critic_parameters, 10.0)
        self.critic_optimizer.step()

        # Train the actor to prefer valuable actions while keeping some exploration.
        probabilities, logs = self.policy(states, masks)
        with torch.no_grad():
            minimum_q = torch.minimum(self.critic1(states), self.critic2(states))
        alpha = self.log_alpha.exp().detach()
        actor_loss = (probabilities * (alpha * logs - minimum_q)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_optimizer.step()

        # Increase alpha when the policy is too predictable, and decrease it otherwise.
        entropy = -(probabilities * logs).sum(dim=1).detach()
        target_entropy = self.entropy_ratio * masks.sum(dim=1).float().log()
        alpha_loss = (self.log_alpha.exp() * (entropy - target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Move target critics a small step toward the updated critics.
        with torch.no_grad():
            self.log_alpha.clamp_(-10.0, 5.0)
            for critic, target in [(self.critic1, self.target1), (self.critic2, self.target2)]:
                for weight, target_weight in zip(critic.parameters(), target.parameters()):
                    target_weight.mul_(1.0 - self.tau)
                    target_weight.add_(self.tau * weight)
        self.updates += 1
        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha": float(self.log_alpha.exp().detach()),
            "entropy": float(entropy.mean()),
        }

    def save(self, filename):
        # Checkpoints store the model and optimisers, but not replay or random state.
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "version": 1,
            "agent_type": "discrete_sac",
            "settings": self.settings,
            "gamma": self.gamma,
            "tau": self.tau,
            "entropy_ratio": self.entropy_ratio,
            "log_alpha": self.log_alpha.detach().clone(),
            "total_steps": self.total_steps,
            "updates": self.updates,
        }
        for name in ["actor", "critic1", "critic2", "target1", "target2"]:
            checkpoint[name] = getattr(self, name).state_dict()
        for name in ["actor_optimizer", "critic_optimizer", "alpha_optimizer"]:
            checkpoint[name] = getattr(self, name).state_dict()
        torch.save(checkpoint, path)

    def save_checkpoint(self, path, filename="checkpoint.pt"):
        self.save(Path(path) / filename)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        if checkpoint.get("agent_type") != "discrete_sac" or checkpoint.get("version") != 1:
            raise ValueError("This is not a compatible V3 SAC checkpoint.")
        agent = cls(**checkpoint["settings"])
        for name in ["actor", "critic1", "critic2", "target1", "target2"]:
            getattr(agent, name).load_state_dict(checkpoint[name])
        for name in ["actor_optimizer", "critic_optimizer", "alpha_optimizer"]:
            getattr(agent, name).load_state_dict(checkpoint[name])
        with torch.no_grad():
            agent.log_alpha.copy_(checkpoint["log_alpha"])
        agent.gamma = checkpoint["gamma"]
        agent.tau = checkpoint["tau"]
        agent.entropy_ratio = checkpoint["entropy_ratio"]
        agent.total_steps = checkpoint["total_steps"]
        agent.updates = checkpoint["updates"]
        return agent


def load_sac(filename):
    checkpoint = torch.load(filename, map_location="cpu", weights_only=True)
    return SACAgent.from_checkpoint(checkpoint)
