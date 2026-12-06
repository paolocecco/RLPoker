# Discrete SAC: a probability-based actor, two value critics, and a replay list.
# Algorithm reference: https://arxiv.org/abs/1910.07207.

import copy  # Copy the critics to create their slowly changing target networks.
from pathlib import Path  # Create checkpoint folders and handle file paths.

import numpy as np  # Store observations and sample actions and replay entries.
import torch  # Build tensors and calculate gradients.
from torch import nn  # Build the neural networks from ordinary PyTorch layers.


def make_network(observation_size, hidden_size, num_actions):  # Build one small neural network.
    return nn.Sequential(  # Apply these layers in the order shown.
        nn.Linear(observation_size, hidden_size),  # Read the environment's observation vector.
        nn.ReLU(),  # Let the network learn nonlinear relationships between features.
        nn.Linear(hidden_size, hidden_size),  # Combine the first layer's learned features.
        nn.ReLU(),  # Add a second nonlinear transformation.
        nn.Linear(hidden_size, num_actions),  # Produce one output for each poker action.
    )  # Finish the network; the actor will apply masking and softmax separately.


class SACAgent:  # Keep the networks, experience, and learning functions together.
    use_raw = False  # RLCard should interpret step() results as numeric action IDs.

    def __init__(  # Create a fresh agent with easy-to-change settings.
        self,  # Refer to the agent being created.
        observation_size,  # Read this value from env.state_shape[0][0].
        num_actions=4,  # Limit Hold'em has call, raise, fold, and check.
        hidden_size=128,  # Use 128 neurons in each hidden layer by default.
        batch_size=128,  # Learn from this many stored decisions at once.
        buffer_size=100000,  # Keep at most this many past decisions.
        seed=42,  # Make network initialisation and sampling repeatable.
        representation="full",  # Remember which environment encoding the model expects.
    ):  # Finish the constructor's arguments.
        if observation_size < 1 or hidden_size < 1 or num_actions != 4:  # Check the network sizes.
            raise ValueError("Use positive layer sizes and four poker actions.")  # Explain invalid sizes.
        if batch_size < 1 or buffer_size < batch_size:  # Ensure a minibatch can fit in replay.
            raise ValueError("Use 1 <= batch_size <= buffer_size.")  # Explain invalid replay settings.
        self.settings = {  # Save the information needed to rebuild this exact model.
            "observation_size": observation_size,  # Record the input dimension, such as 164.
            "num_actions": num_actions,  # Record the four-action output dimension.
            "hidden_size": hidden_size,  # Record the size of both hidden layers.
            "batch_size": batch_size,  # Record the learning minibatch size.
            "buffer_size": buffer_size,  # Record the maximum replay length.
            "seed": seed,  # Record the seed used for this run.
            "representation": representation,  # Distinguish full, standard, and 131-feature encodings.
        }  # Finish the saved settings.
        self.observation_size = observation_size  # Reuse the input size when checking observations.
        self.num_actions = num_actions  # Reuse the number of actions when constructing masks.
        self.batch_size = batch_size  # Reuse the number of decisions in each update.
        self.buffer_size = buffer_size  # Reuse the maximum number of stored decisions.
        self.representation = representation  # Let evaluation recreate the correct environment.
        self.gamma = 1.0  # Keep the full value of the final payoff throughout a hand.
        self.tau = 0.005  # Move target critics 0.5 percent toward learned critics per update.
        self.entropy_ratio = 0.5  # Aim for half the maximum entropy of the legal action set.
        self.learning_rate = 0.0003  # Use the same small Adam learning rate for all updates.
        self.rng = np.random.default_rng(seed)  # Keep action and replay sampling in a local generator.
        torch.manual_seed(seed)  # Make the initial network weights repeatable on the CPU.
        self.actor = make_network(observation_size, hidden_size, num_actions)  # Predict action logits.
        self.critic1 = make_network(observation_size, hidden_size, num_actions)  # Predict action values.
        self.critic2 = make_network(observation_size, hidden_size, num_actions)  # Learn a separate estimate.
        self.target1 = copy.deepcopy(self.critic1)  # Start the first target at the first critic's weights.
        self.target2 = copy.deepcopy(self.critic2)  # Start the second target at the second critic's weights.
        self.target1.requires_grad_(False)  # Target weights move by averaging, not by gradient descent.
        self.target2.requires_grad_(False)  # Apply the same rule to the second target network.
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate)  # Train the actor.
        critic_parameters = list(self.critic1.parameters()) + list(self.critic2.parameters())  # Collect both critics.
        self.critic_optimizer = torch.optim.Adam(critic_parameters, lr=self.learning_rate)  # Train both critics.
        self.log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, requires_grad=True)  # Learn a positive temperature.
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.learning_rate)  # Adjust exploration strength.
        self.buffer = []  # Use an ordinary Python list for experience replay.
        self.buffer_position = 0  # Track which old entry to replace once the list is full.
        self.environment_steps = 0  # Count stored learner decisions, rather than opponent decisions.
        self.updates = 0  # Count completed gradient updates.

    def observation(self, state):  # Read and copy the environment's existing numerical observation.
        values = np.array(state["obs"], dtype=np.float32, copy=True)  # Protect replay from later state changes.
        if values.shape != (self.observation_size,):  # Reject a model/environment dimension mismatch.
            raise ValueError("The observation size does not match this SAC model.")  # Explain the mismatch.
        return values  # Return only observable features, without reading opponent hole cards.

    def legal_mask(self, state):  # Represent the currently allowed actions with Boolean flags.
        mask = np.zeros(self.num_actions, dtype=bool)  # Start with every action forbidden.
        for action in state["legal_actions"]:  # Read the numeric legal-action IDs supplied by RLCard.
            if not 0 <= action < self.num_actions:  # Reject IDs outside this model's action space.
                raise ValueError("The environment supplied an unknown action ID.")  # Explain the invalid ID.
            mask[action] = True  # Mark this action as available.
        if not mask.any():  # A real decision must offer at least one action.
            raise ValueError("There are no legal actions in this decision state.")  # Catch terminal-state misuse.
        return mask  # Return a mask that can be stored alongside the observation.

    def policy(self, observations, masks):  # Calculate a differentiable distribution over legal actions.
        if not masks.any(dim=-1).all():  # Prevent a distribution over an empty legal set.
            raise ValueError("A policy needs at least one legal action per state.")  # Explain an invalid mask.
        logits = self.actor(observations)  # Ask the actor to score each action.
        logits = logits.masked_fill(~masks, float("-inf"))  # Exclude illegal actions before normalisation.
        log_probabilities = torch.log_softmax(logits, dim=-1)  # Calculate stable log probabilities.
        probabilities = log_probabilities.exp()  # Convert log probabilities into probabilities.
        log_probabilities = log_probabilities.masked_fill(~masks, 0.0)  # Avoid zero times negative infinity in losses.
        return probabilities, log_probabilities  # Return both forms for SAC's exact action sums.

    def action_probabilities(self, state):  # Inspect the policy without recording gradients.
        observation = torch.tensor(self.observation(state)).unsqueeze(0)  # Make a one-state tensor batch.
        mask = torch.tensor(self.legal_mask(state)).unsqueeze(0)  # Make its corresponding legal-action batch.
        with torch.no_grad():  # Choosing actions does not itself train the actor.
            probabilities, _ = self.policy(observation, mask)  # Calculate the masked policy.
        return probabilities[0].numpy()  # Return a simple NumPy array of four probabilities.

    def choose_action(self, state, deterministic=False, rng=None):  # Pick a legal action from the actor.
        probabilities = self.action_probabilities(state).astype(np.float64)  # Use NumPy's sampling precision.
        probabilities = probabilities / probabilities.sum()  # Remove small floating-point normalisation errors.
        if deterministic:  # Allow optional greedy evaluation.
            return int(np.argmax(probabilities))  # Choose the most probable legal action.
        if rng is None:  # Use the agent's generator unless evaluation supplies its own.
            rng = self.rng  # Keep normal action sampling reproducible.
        return int(rng.choice(self.num_actions, p=probabilities))  # Sample the learned mixed strategy.

    def step(self, state):  # Provide the numeric-action interface expected by RLCard.
        return self.choose_action(state)  # Sample an action ID without updating the networks.

    def eval_step(self, state):  # Provide RLCard's evaluation interface.
        return self.step(state), {"probs": self.action_probabilities(state).tolist()}  # Return the action and diagnostics.

    def raw_action(self, state):  # Adapt the agent to the repository's callable-player scripts.
        names = ["call", "raise", "fold", "check"]  # Follow RLCard's numeric action order.
        return names[self.step(state)]  # Return the action string expected with raw_action=True.

    def remember(self, state, action, reward, next_state, done):  # Save one learner-to-learner transition.
        observation = self.observation(state)  # Copy the observation before placing it in replay.
        mask = self.legal_mask(state)  # Save which actions were legal at this decision.
        if not 0 <= action < self.num_actions or not mask[action]:  # Refuse an illegal recorded action.
            raise ValueError("Cannot learn from an illegal action.")  # Explain the invalid transition.
        if not np.isfinite(reward):  # Protect the losses from invalid numerical rewards.
            raise ValueError("The reward must be finite.")  # Explain an invalid payoff.
        if done:  # A completed hand has no future decision to bootstrap from.
            next_observation = np.zeros(self.observation_size, dtype=np.float32)  # Store a placeholder next vector.
            next_mask = np.zeros(self.num_actions, dtype=bool)  # Store an empty terminal action set.
        else:  # A continuing hand must point to the learner's next turn.
            next_observation = self.observation(next_state)  # Copy the next observable state.
            next_mask = self.legal_mask(next_state)  # Save its legal actions for the soft target.
        transition = {  # Use named dictionary entries to make replay easy to read.
            "state": observation,  # Store the current input vector.
            "mask": mask,  # Store the current legal-action mask.
            "action": int(action),  # Store the action actually taken.
            "reward": float(reward),  # Store zero or the final net big-blind payoff.
            "next_state": next_observation,  # Store the next learner input or terminal placeholder.
            "next_mask": next_mask,  # Store the next legal set or terminal empty set.
            "done": bool(done),  # Record whether the hand ended.
        }  # Finish this replay entry.
        if len(self.buffer) < self.buffer_size:  # Grow the list until it reaches its configured limit.
            self.buffer.append(transition)  # Add a new experience without moving existing entries.
        else:  # Replace old experiences once replay is full.
            self.buffer[self.buffer_position] = transition  # Overwrite the oldest entry in ring order.
        self.buffer_position = (self.buffer_position + 1) % self.buffer_size  # Advance the replacement index.
        self.environment_steps += 1  # Count this stored learner decision.

    def calculate_targets(self, rewards, next_states, next_masks, dones):  # Build the soft Bellman targets.
        with torch.no_grad():  # Targets must not train the actor or target critics through this calculation.
            targets = rewards.clone()  # Terminal targets are exactly their observed rewards.
            active = ~dones  # Identify transitions that have a real next learner decision.
            if active.any():  # Skip terminal rows so empty masks never reach the policy.
                probabilities, logs = self.policy(next_states[active], next_masks[active])  # Get the next policy.
                minimum_q = torch.minimum(self.target1(next_states[active]), self.target2(next_states[active]))  # Be conservative.
                alpha = self.log_alpha.exp()  # Convert log temperature into a positive coefficient.
                next_values = (probabilities * (minimum_q - alpha * logs)).sum(dim=1)  # Sum over legal actions exactly.
                targets[active] += self.gamma * next_values  # Add discounted future soft value only to live transitions.
        return targets  # Return one learning target per stored action.

    def learn(self):  # Make one SAC update from a random replay minibatch.
        if len(self.buffer) < self.batch_size:  # Wait until enough experiences exist for a full minibatch.
            return None  # Let the training loop keep collecting hands.
        indices = self.rng.choice(len(self.buffer), size=self.batch_size, replace=False)  # Sample replay indices.
        batch = [self.buffer[int(index)] for index in indices]  # Gather those named experience dictionaries.
        states = torch.tensor(np.array([item["state"] for item in batch]), dtype=torch.float32)  # Stack current inputs.
        masks = torch.tensor(np.array([item["mask"] for item in batch]), dtype=torch.bool)  # Stack current legal sets.
        actions = torch.tensor([item["action"] for item in batch], dtype=torch.long)  # Collect selected action IDs.
        rewards = torch.tensor([item["reward"] for item in batch], dtype=torch.float32)  # Collect observed rewards.
        next_states = torch.tensor(np.array([item["next_state"] for item in batch]), dtype=torch.float32)  # Stack next inputs.
        next_masks = torch.tensor(np.array([item["next_mask"] for item in batch]), dtype=torch.bool)  # Stack next legal sets.
        dones = torch.tensor([item["done"] for item in batch], dtype=torch.bool)  # Collect hand-ending flags.
        targets = self.calculate_targets(rewards, next_states, next_masks, dones)  # Compute reward-plus-future targets.
        q1 = self.critic1(states).gather(1, actions.unsqueeze(1)).squeeze(1)  # Read critic one's values for taken actions.
        q2 = self.critic2(states).gather(1, actions.unsqueeze(1)).squeeze(1)  # Read critic two's values for taken actions.
        critic_loss = ((q1 - targets) ** 2).mean() + ((q2 - targets) ** 2).mean()  # Fit both critics to the targets.
        self.critic_optimizer.zero_grad()  # Clear gradients left by the previous critic update.
        critic_loss.backward()  # Differentiate the critics' prediction errors.
        critic_parameters = list(self.critic1.parameters()) + list(self.critic2.parameters())  # Collect critic weights.
        nn.utils.clip_grad_norm_(critic_parameters, 10.0)  # Limit unusually large critic gradients.
        self.critic_optimizer.step()  # Apply one Adam update to both critics.
        probabilities, logs = self.policy(states, masks)  # Calculate the current masked actor distribution.
        with torch.no_grad():  # Treat critic estimates as fixed while training the actor.
            minimum_q = torch.minimum(self.critic1(states), self.critic2(states))  # Use the lower current estimate.
        alpha = self.log_alpha.exp().detach()  # Keep temperature fixed during the actor update.
        actor_loss = (probabilities * (alpha * logs - minimum_q)).sum(dim=1).mean()  # Prefer value while preserving entropy.
        self.actor_optimizer.zero_grad()  # Clear the actor's previous gradients.
        actor_loss.backward()  # Differentiate the exact discrete-action objective.
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)  # Limit unusually large actor gradients.
        self.actor_optimizer.step()  # Move action probabilities toward better soft values.
        entropy = -(probabilities * logs).sum(dim=1).detach()  # Measure randomness without training the actor again.
        target_entropy = self.entropy_ratio * masks.sum(dim=1).float().log()  # Adjust the entropy goal to the legal set.
        alpha_loss = (self.log_alpha.exp() * (entropy - target_entropy)).mean()  # Raise alpha when entropy is too low.
        self.alpha_optimizer.zero_grad()  # Clear the temperature's previous gradient.
        alpha_loss.backward()  # Differentiate the temperature adjustment.
        self.alpha_optimizer.step()  # Learn the strength of the exploration bonus.
        with torch.no_grad():  # Average target weights without building another gradient graph.
            self.log_alpha.clamp_(-10.0, 5.0)  # Keep the positive temperature in a numerically safe range.
            for critic, target in [(self.critic1, self.target1), (self.critic2, self.target2)]:  # Update both target critics.
                for weight, target_weight in zip(critic.parameters(), target.parameters()):  # Match corresponding weights.
                    target_weight.mul_(1.0 - self.tau)  # Keep most of the previous target weight.
                    target_weight.add_(self.tau * weight)  # Mix in a small amount of the learned critic weight.
        self.updates += 1  # Record that a complete SAC update finished.
        return {  # Return ordinary numbers for progress logs and tests.
            "critic_loss": float(critic_loss.detach()),  # Report the combined critic prediction error.
            "actor_loss": float(actor_loss.detach()),  # Report the actor's soft policy objective.
            "alpha": float(self.log_alpha.exp().detach()),  # Report the current exploration coefficient.
            "entropy": float(entropy.mean()),  # Report the minibatch's average policy randomness.
        }  # Finish the learning diagnostics.

    def save(self, filename):  # Save the model and optimiser state locally.
        path = Path(filename)  # Accept either a string or a Path object.
        path.parent.mkdir(parents=True, exist_ok=True)  # Create the checkpoint folder if needed.
        checkpoint = {  # Store plain settings and tensor dictionaries for safe loading.
            "version": 1,  # Identify this checkpoint format.
            "settings": self.settings,  # Preserve the network sizes and observation representation.
            "gamma": self.gamma,  # Preserve any deliberate change to the payoff discount.
            "tau": self.tau,  # Preserve the target-network averaging rate.
            "entropy_ratio": self.entropy_ratio,  # Preserve the entropy target setting.
            "log_alpha": self.log_alpha.detach().clone(),  # Save the learned temperature as a tensor.
            "environment_steps": self.environment_steps,  # Save the number of collected decisions.
            "updates": self.updates,  # Save the number of gradient updates.
        }  # Finish the non-network checkpoint fields.
        for name in ["actor", "critic1", "critic2", "target1", "target2"]:  # Save each network separately.
            checkpoint[name] = getattr(self, name).state_dict()  # Store that network's learned weights.
        for name in ["actor_optimizer", "critic_optimizer", "alpha_optimizer"]:  # Preserve Adam's learning state.
            checkpoint[name] = getattr(self, name).state_dict()  # Store that optimiser's running estimates.
        torch.save(checkpoint, path)  # Write the checkpoint; replay and random-generator state are not included.


def load_sac(filename):  # Rebuild a saved CPU agent for evaluation or further learning.
    checkpoint = torch.load(filename, map_location="cpu", weights_only=True)  # Load tensor data without arbitrary objects.
    if checkpoint["version"] != 1:  # Check that this code understands the saved format.
        raise ValueError("Unsupported SAC checkpoint version.")  # Explain an incompatible checkpoint.
    agent = SACAgent(**checkpoint["settings"])  # Recreate the same architecture and observation representation.
    for name in ["actor", "critic1", "critic2", "target1", "target2"]:  # Restore each saved network.
        getattr(agent, name).load_state_dict(checkpoint[name])  # Copy the saved weights into that network.
    for name in ["actor_optimizer", "critic_optimizer", "alpha_optimizer"]:  # Restore each saved optimiser.
        getattr(agent, name).load_state_dict(checkpoint[name])  # Copy Adam's saved running estimates.
    with torch.no_grad():  # Restore the temperature without adding a gradient operation.
        agent.log_alpha.copy_(checkpoint["log_alpha"])  # Recover the learned positive temperature.
    agent.gamma = checkpoint["gamma"]  # Recover the payoff discount.
    agent.tau = checkpoint["tau"]  # Recover the target-update rate.
    agent.entropy_ratio = checkpoint["entropy_ratio"]  # Recover the desired policy entropy fraction.
    agent.environment_steps = checkpoint["environment_steps"]  # Recover the learner-decision count.
    agent.updates = checkpoint["updates"]  # Recover the gradient-update count.
    return agent  # Return the loaded agent with an empty replay list and fresh random generators.
