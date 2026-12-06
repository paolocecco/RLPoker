# Check SAC's mathematics, simple learning behaviour, and poker integration.

import copy  # Compare random-generator states before and after evaluation.
from pathlib import Path  # Build temporary checkpoint paths.
import random  # Check that evaluation preserves opponent randomness.
import tempfile  # Avoid leaving test checkpoints in the repository.
import unittest  # Use Python's built-in test framework without extra dependencies.

import numpy as np  # Construct controlled observations and check numerical results.
import torch  # Inspect the policy, targets, weights, and gradients.
from rlcard.agents import RandomAgent  # Check compatibility with RLCard's ordinary agent interface.

from agents.sac_agent import SACAgent, load_sac  # Test the actual model and checkpoint loader.
from training.sac_helpers import OPPONENTS, REPRESENTATIONS, evaluate_agent, make_environment, play_hand  # Test the real integration helpers.


def make_state(size=8, legal_actions=None):  # Construct a small controlled decision state.
    if legal_actions is None:  # Let most tests use all four actions.
        legal_actions = [0, 1, 2, 3]  # Follow RLCard's numeric action order.
    observation = np.zeros(size, dtype=np.float32)  # Start with a simple fixed input vector.
    observation[0] = 1.0  # Give the networks one active input feature.
    return {  # Include the entries used by the learner and scripted opponent.
        "obs": observation,  # Supply the numerical model input.
        "legal_actions": dict.fromkeys(legal_actions),  # Supply the numeric legal-action keys.
        "raw_legal_actions": ["call", "raise", "fold", "check"],  # Supply raw strings for the fake opponent.
    }  # Finish the controlled decision state.


def small_agent(size=8, batch_size=8, buffer_size=64):  # Keep mathematical tests quick and memory use small.
    return SACAgent(size, hidden_size=16, batch_size=batch_size, buffer_size=buffer_size, seed=7)  # Build a repeatable learner.


def fill_buffer(agent):  # Provide a full minibatch of terminal experiences.
    state = make_state(agent.observation_size, [0, 1])  # Allow two actions so entropy has a meaningful target.
    for index in range(agent.batch_size):  # Store exactly enough decisions for one learning update.
        action = index % 2  # Include both legal actions equally often.
        agent.remember(state, action, float(action), None, True)  # Give action one the larger known payoff.


class ScriptedEnvironment:  # Simulate learner/opponent/learner/opponent turns with a shared observation array.
    def reset(self):  # Begin a new controlled four-action hand.
        self.index = 0  # Count the number of actions already taken.
        self.state = make_state()  # Keep one deliberately mutable observation dictionary.
        return self.state, 0  # Let learner zero act first.

    def step(self, action, raw_action=False):  # Advance the fake hand without depending on random poker deals.
        self.index += 1  # Move to the next scripted turn.
        self.state["obs"][0] = 1.0 if self.index % 2 == 0 else -1.0  # Mark learner versus opponent perspective.
        self.state["obs"][1] = self.index  # Make state changes visible to the snapshot test.
        return self.state, self.index % 2  # Return the same mutable array from the next player's perspective.

    def is_over(self):  # Decide when the scripted hand finishes.
        return self.index == 4  # Finish after two learner decisions and two opponent decisions.

    def get_payoffs(self):  # Supply a known final net reward.
        return [2.0, -2.0]  # Award the learner two big blinds in this controlled example.


class SACTests(unittest.TestCase):  # Group the mathematical and integration checks.
    def setUp(self):  # Configure each test to run efficiently on the CPU.
        torch.set_num_threads(1)  # Small networks do not need multiple CPU worker threads.

    def test_illegal_actions_have_zero_probability_and_finite_gradients(self):  # Check masking inside the learning graph.
        agent = small_agent()  # Create a small actor with predictable parameters.
        for parameter in agent.actor.parameters():  # Remove random initial scores from this test.
            parameter.data.zero_()  # Make each network layer initially output zero.
        agent.actor[-1].bias.data[1] = 1000.0  # Give an illegal action an enormous unmasked score.
        probabilities, logs = agent.policy(torch.ones(1, 8), torch.tensor([[True, False, True, False]]))  # Mask that action.
        self.assertEqual(float(probabilities[0, 1].detach()), 0.0)  # The large illegal score must still have zero mass.
        self.assertAlmostEqual(float(probabilities.sum().detach()), 1.0)  # Legal probabilities must sum to one.
        (probabilities * logs).sum().backward()  # Differentiate an entropy expression used in the actor loss.
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in agent.actor.parameters()))  # Reject NaN gradients.

    def test_forced_action_and_empty_mask(self):  # Check the two extreme legal-action cases.
        agent = small_agent()  # Create the actor used for the mask checks.
        state = make_state(legal_actions=[3])  # Give the learner only the check action.
        self.assertEqual(agent.choose_action(state), 3)  # A forced move must always be selected.
        with self.assertRaises(ValueError):  # An empty legal set must not silently become uniform randomness.
            agent.policy(torch.zeros(1, 8), torch.zeros(1, 4, dtype=torch.bool))  # Try to build an invalid policy.

    def test_soft_target_uses_lower_critic_legal_actions_and_terminal_reward(self):  # Check the core SAC backup.
        agent = small_agent()  # Create controllable actor and target networks.
        agent.gamma = 0.9  # Use a visible discount factor in this numerical example.
        for network in [agent.actor, agent.target1, agent.target2]:  # Replace random outputs with known constants.
            for parameter in network.parameters():  # Visit each layer's weights and biases.
                parameter.data.zero_()  # Make the final layer's bias determine every output.
        agent.target1[-1].bias.data.copy_(torch.tensor([2.0, 6.0, 1000000.0, 0.0]))  # Set the first target's estimates.
        agent.target2[-1].bias.data.copy_(torch.tensor([4.0, 3.0, 1000000.0, 0.0]))  # Set the second target's estimates.
        masks = torch.tensor([[True, True, False, False], [False, False, False, False]])  # Exclude huge illegal values.
        targets = agent.calculate_targets(torch.tensor([1.0, -1.0]), torch.zeros(2, 8), masks, torch.tensor([False, True]))  # Back up both rows.
        expected = 1.0 + 0.9 * (2.5 + 0.1 * np.log(2.0))  # Average minima two and three, plus the entropy bonus.
        self.assertAlmostEqual(float(targets[0]), expected, places=5)  # Verify the exact masked soft value.
        self.assertEqual(float(targets[1]), -1.0)  # A terminal transition must not receive any future value.

    def test_temperature_adjusts_in_the_correct_direction(self):  # Check automatic exploration tuning.
        for concentrated in [False, True]:  # Compare a uniform actor with a nearly deterministic actor.
            agent = small_agent()  # Start both cases with the same initial temperature.
            for parameter in agent.actor.parameters():  # Set up a controlled action distribution.
                parameter.data.zero_()  # Uniform legal logits have maximum entropy.
            if concentrated:  # Build the low-entropy case on the second iteration.
                agent.actor[-1].bias.data[0] = 50.0  # Put almost all legal probability on action zero.
            fill_buffer(agent)  # Supply a minibatch with two legal actions per state.
            before = float(agent.log_alpha.exp().detach())  # Remember the initial exploration strength.
            agent.learn()  # Update the actor, critics, and temperature once.
            after = float(agent.log_alpha.exp().detach())  # Read the learned exploration strength.
            if concentrated:  # Low entropy should increase the exploration bonus.
                self.assertGreater(after, before)  # Check the temperature rises when randomness is too low.
            else:  # Maximum entropy is above the default half-maximum target.
                self.assertLess(after, before)  # Check the temperature falls when randomness is too high.

    def test_update_changes_both_critics_and_keeps_targets_slow(self):  # Check learning and target averaging together.
        agent = small_agent()  # Create an agent with initially identical critic and target copies.
        fill_buffer(agent)  # Give it a complete learning minibatch.
        old_critic1 = [p.detach().clone() for p in agent.critic1.parameters()]  # Snapshot the first critic.
        old_critic2 = [p.detach().clone() for p in agent.critic2.parameters()]  # Snapshot the independent second critic.
        old_targets = [p.detach().clone() for p in agent.target1.parameters()]  # Snapshot the slowly moving first target.
        metrics = agent.learn()  # Run one complete SAC update.
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))  # All reported losses must remain finite.
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(old_critic1, agent.critic1.parameters())))  # Critic one must learn.
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(old_critic2, agent.critic2.parameters())))  # Critic two must learn.
        for old, target, critic in zip(old_targets, agent.target1.parameters(), agent.critic1.parameters()):  # Inspect averaging.
            torch.testing.assert_close(target, old * (1.0 - agent.tau) + critic * agent.tau)  # Check the soft target update.
        self.assertTrue(all(p.grad is None for p in agent.target1.parameters()))  # Targets must not receive gradients.

    def test_replay_copies_observations_and_remains_bounded(self):  # Check list-based replay does not corrupt old states.
        agent = small_agent(batch_size=2, buffer_size=2)  # Use a small replay ring that fills immediately.
        state = make_state()  # Create an observation that will be mutated after saving.
        agent.remember(state, 0, 0.0, None, True)  # Save the original decision.
        state["obs"][0] = 99.0  # Simulate the environment changing an existing observation.
        self.assertEqual(agent.buffer[0]["state"][0], 1.0)  # The replay snapshot must retain its original value.
        for index in range(5):  # Store more decisions than the configured capacity.
            agent.remember(state, 0, float(index), None, True)  # Exercise the simple ring replacement index.
        self.assertEqual(len(agent.buffer), 2)  # Replay must never grow beyond its configured limit.

    def test_checkpoint_roundtrip_and_further_learning(self):  # Check the complete save/load path.
        agent = small_agent()  # Build and slightly train a known learner.
        fill_buffer(agent)  # Provide a full replay minibatch.
        agent.learn()  # Populate learned weights and optimiser running estimates.
        with tempfile.TemporaryDirectory() as directory:  # Keep temporary test artifacts outside the repository.
            path = Path(directory) / "agent.pt"  # Choose a temporary checkpoint filename.
            agent.save(path)  # Write the actual checkpoint format.
            restored = load_sac(path)  # Rebuild the model using the production loader.
        np.testing.assert_array_equal(agent.action_probabilities(make_state()), restored.action_probabilities(make_state()))  # Preserve the actor.
        self.assertEqual(agent.updates, restored.updates)  # Preserve the completed gradient-update count.
        self.assertEqual(float(agent.log_alpha.detach()), float(restored.log_alpha.detach()))  # Preserve temperature.
        fill_buffer(restored)  # Refill replay because replay contents are intentionally not checkpointed.
        self.assertTrue(all(np.isfinite(value) for value in restored.learn().values()))  # Check restored optimisers still work.

    def test_learns_a_known_rewarding_action(self):  # Demonstrate learning independently of poker randomness.
        agent = small_agent(batch_size=24, buffer_size=24)  # Fit a complete small bandit dataset in one minibatch.
        for optimizer in [agent.actor_optimizer, agent.critic_optimizer, agent.alpha_optimizer]:  # Speed up this controlled test.
            for group in optimizer.param_groups:  # Visit each optimiser's ordinary settings dictionary.
                group["lr"] = 0.01  # Use a larger test-only learning rate without changing production defaults.
        agent.entropy_ratio = 0.0  # Let this simple test converge toward a single best action.
        agent.log_alpha.data.fill_(np.log(0.01))  # Keep the exploration bonus small in this known-reward problem.
        state = make_state(legal_actions=[0, 1, 2])  # Offer three legal choices.
        for index in range(24):  # Include each action eight times.
            action = index % 3  # Cycle through the legal actions evenly.
            agent.remember(state, action, [0.0, 2.0, -1.0][action], None, True)  # Make action one uniquely best.
        for update in range(150):  # Give the actor and critics time to discover that best action.
            agent.learn()  # Use the actual SAC update rather than a test-specific learning rule.
        self.assertGreater(agent.action_probabilities(state)[1], 0.9)  # The learned actor should strongly prefer it.

    def test_runner_connects_learner_turns_and_snapshots_mutable_states(self):  # Check the poker-specific transition boundary.
        agent = small_agent()  # Use a replay buffer larger than the two scripted learner decisions.
        payoff, _ = play_hand(ScriptedEnvironment(), agent, lambda state: "call", training=True, warmup_steps=0)  # Play the fake hand.
        self.assertEqual(payoff, 2.0)  # Keep the known final payoff.
        self.assertEqual(len(agent.buffer), 2)  # Save one transition for each learner decision.
        first, last = agent.buffer  # Inspect the two chronological learner decisions.
        self.assertEqual(first["state"][1], 0.0)  # Preserve the state before the first learner action.
        self.assertEqual(first["next_state"][1], 2.0)  # Skip the intervening opponent observation.
        self.assertEqual(first["next_state"][0], 1.0)  # Bootstrap from the learner's own perspective.
        self.assertEqual(first["reward"], 0.0)  # Do not invent an intermediate payoff.
        self.assertFalse(first["done"])  # Continue learning through the next learner decision.
        self.assertTrue(last["done"])  # Mark the last decision as terminal.
        self.assertEqual(last["reward"], 2.0)  # Assign the actual payoff exactly once.

    def test_opponent_can_fold_before_learner_acts(self):  # Check that unchosen learner actions are not invented.
        class OpponentFolds(ScriptedEnvironment):  # Reuse the fake environment with a shorter hand.
            def reset(self):  # Start this hand with the opponent rather than the learner.
                state, _ = super().reset()  # Initialise the normal fake state.
                return state, 1  # Give player one the first action.

            def is_over(self):  # End the hand after the opponent's first move.
                return self.index == 1  # Represent an immediate opponent fold.

        agent = small_agent()  # Start with empty experience replay.
        payoff, _ = play_hand(OpponentFolds(), agent, lambda state: "fold", training=True)  # Play the immediate fold.
        self.assertEqual(payoff, 2.0)  # Count the real payoff toward performance.
        self.assertEqual(len(agent.buffer), 0)  # There was no learner action to train.

    def test_learner_fold_receives_one_terminal_reward(self):  # Check a hand ending on the learner's own action.
        agent = small_agent(size=164)  # Match the real extended environment's input dimension.
        for parameter in agent.actor.parameters():  # Force a predictable actor for this single hand.
            parameter.data.zero_()  # Remove all other action preferences.
        agent.actor[-1].bias.data[2] = 100.0  # Strongly prefer folding whenever it is legal.
        env = make_environment(seed=12)  # Use a repeatable real poker deal.
        payoff, _ = play_hand(env, agent, OPPONENTS["calling_station"], training=True, warmup_steps=0, deterministic=True)  # Fold.
        self.assertEqual(len(agent.buffer), 1)  # Store exactly one chosen learner action.
        self.assertTrue(agent.buffer[0]["done"])  # Do not bootstrap from the finished hand.
        self.assertEqual(agent.buffer[0]["reward"], payoff)  # Preserve the final net loss once.
        self.assertLess(payoff, 0.0)  # Folding the posted blind should lose chips.

    def test_all_observation_variants_and_rlcard_interfaces(self):  # Check network dimensions and both action interfaces.
        expected_sizes = {"full": 164, "group131": 131, "group131_fixed": 131, "standard": 72}  # Record existing layouts.
        for representation in REPRESENTATIONS:  # Exercise every supported environment configuration.
            env = make_environment(representation, seed=91)  # Create a repeatable example of this variant.
            size = env.state_shape[0][0]  # Read the actual feature count.
            self.assertEqual(size, expected_sizes[representation])  # Verify the expected environment dimension.
            agent = SACAgent(size, hidden_size=16, batch_size=8, buffer_size=64, representation=representation)  # Match the actor.
            state, _ = env.reset()  # Obtain a real player-relative observation.
            self.assertIn(agent.raw_action(state), state["raw_legal_actions"])  # Check the callable-script adapter.
            env.set_agents([agent, RandomAgent(env.num_actions)])  # Connect SAC through RLCard's normal interface.
            for hand in range(5):  # Check several full hands for each representation.
                _, payoffs = env.run(is_training=False)  # Exercise step/eval_step and legal numeric actions.
                self.assertAlmostEqual(float(sum(payoffs)), 0.0)  # Poker payoffs must remain zero-sum.

    def test_evaluation_is_repeatable_and_does_not_train(self):  # Check isolation between learning and evaluation.
        agent = small_agent(size=164)  # Build a model for the full observation layout.
        generator_state = copy.deepcopy(agent.rng.bit_generator.state)  # Snapshot replay/action sampling state.
        opponent_state = random.getstate()  # Snapshot the existing opponents' global random state.
        torch_state = torch.get_rng_state().clone()  # Snapshot PyTorch's random state.
        weights = [p.detach().clone() for p in agent.actor.parameters()]  # Snapshot the actor's current policy.
        first = evaluate_agent(agent, hands=20, seed=123)  # Run a small fixed-seed evaluation.
        second = evaluate_agent(agent, hands=20, seed=123)  # Repeat it from the same evaluation seed.
        self.assertEqual(first, second)  # Repeated evaluations should produce the same report.
        self.assertEqual(agent.rng.bit_generator.state, generator_state)  # Evaluation must not change replay sampling.
        self.assertEqual(random.getstate(), opponent_state)  # Evaluation must not change training opponent randomness.
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))  # Evaluation must not consume torch randomness.
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(weights, agent.actor.parameters())))  # Keep the policy frozen.
        self.assertEqual(len(agent.buffer), 0)  # Do not collect evaluation hands into training replay.
        self.assertEqual(agent.updates, 0)  # Do not perform learning updates during evaluation.


if __name__ == "__main__":  # Allow direct execution as well as unittest discovery.
    unittest.main()  # Run all the checks defined in this file.
