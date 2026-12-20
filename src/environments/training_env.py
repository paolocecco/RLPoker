import copy
import csv
import os
import random

import numpy as np
import torch
from rlcard.utils import reorganize

from agents.agent_wrapper import AgentWrapper
from agents.opponents import OPPONENTS, make_opponent
from environments.rlcard_env import create_environment

def _wrap(opponent):
    if not hasattr(opponent, "eval_step"):
        return AgentWrapper(opponent)
    if not hasattr(opponent, "name"):
        opponent.name = type(opponent).__name__
    return opponent

class TrainingEnv:
    def __init__(self, learner, opponents, env_config=None, seed=None,
                 log_dir="runs/default", evaluation_opponents=None):
        self.learner = learner
        if not hasattr(self.learner, "feed"):
            raise ValueError("Learner needs feed method")
        if not opponents:
            raise ValueError("TrainingEnv needs at least one opponent")

        self.opponents = [_wrap(opponent) for opponent in opponents]
        if evaluation_opponents is None:
            evaluation_opponents = []
            for name in OPPONENTS:
                opponent = make_opponent(name)
                opponent.name = name
                evaluation_opponents.append(opponent)
        self.evaluation_opponents = [_wrap(o) for o in evaluation_opponents]
        if not self.evaluation_opponents:
            raise ValueError("Evaluation needs at least one opponent")

        self.results = {opponent.name: {"hands": 0, "total_payoff": 0.0} for opponent in self.opponents}
        self.env = create_environment(config=env_config, seed=seed)
        self.eval_seed = 10000 if seed is None else seed + 10000
        self.eval_env = create_environment(config=env_config, seed=self.eval_seed)

        self.hands_played = 0
        os.makedirs(log_dir, exist_ok=True)
        self.logs_dir = log_dir

    def play_training_hand(self):
        opponent = random.choice(self.opponents)
        if hasattr(opponent, "reset"):
            opponent.reset()

        learner_pos = random.randint(0,1)
        agents = [None, None]
        agents[learner_pos] = self.learner
        agents[1 - learner_pos] = opponent
        self.env.set_agents(agents)

        trajectories, payoffs = self.env.run(is_training=True)

        # Build transitions between the learner's own turns, including the final payoff.
        transitions = reorganize(trajectories, payoffs)

        for transition in transitions[learner_pos]:
            self.learner.feed(transition)

        self.results[opponent.name]["hands"] += 1
        self.results[opponent.name]["total_payoff"] += payoffs[learner_pos]
        self.hands_played += 1

        return opponent.name, payoffs[learner_pos]

    def evaluate(self, num_hands=1000):
        if num_hands < 1:
            raise ValueError("Evaluation needs at least one hand per opponent.")
        # Evaluation must not change the random choices used by training.
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        eval_rng = getattr(self.learner, "eval_rng", None)
        eval_rng_state = copy.deepcopy(eval_rng.bit_generator.state) if isinstance(eval_rng, np.random.Generator) else None
        try:
            random.seed(self.eval_seed)
            np.random.seed(self.eval_seed)
            torch.random.default_generator.manual_seed(self.eval_seed)
            self.eval_env.seed(self.eval_seed)
            return self._evaluate_opponents(num_hands)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if eval_rng_state is not None:
                eval_rng.bit_generator.state = eval_rng_state

    def _evaluate_opponents(self, num_hands):

        track_folds = (hasattr(self.learner, "unnecessary_folds")
                       and hasattr(self.learner, "fold_and_check_available"))
        if track_folds:
            self.learner.unnecessary_folds = 0
            self.learner.fold_and_check_available = 0

        scores = {}

        #calculate for each opponent
        for opponent in self.evaluation_opponents:
            total = 0
            for hand in range(0,num_hands):
                if hasattr(opponent, "reset"):
                    opponent.reset()
                #assign agents positions
                learner_pos = hand % 2
                agents = [None, None]
                agents[learner_pos] = self.learner
                agents[1 - learner_pos] = opponent
                self.eval_env.set_agents(agents)
                trajectories, payoffs = self.eval_env.run(is_training=False)

                total += payoffs[learner_pos]

            scores[opponent.name] = float((total / num_hands) * 100)

        scores["overall"] = sum(scores.values()) / len(scores)
        if track_folds:
            print(f"Both fold and check available: {self.learner.fold_and_check_available}")
            print(f"Unnecessary folds: {self.learner.unnecessary_folds}")
        return scores

    def train(self, num_hands=10000, eval_every=5000, eval_hands=1000, dqn_log=None):

        path = os.path.join(self.logs_dir, "eval_log.csv")
        opponent_names = [ opponent.name for opponent in self.evaluation_opponents ]
        header = ["hands_played"] + opponent_names + ["overall"]

        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(header)

        if dqn_log is not None:
            dqn_log.parent.mkdir(parents=True, exist_ok=True)
            with dqn_log.open("x", newline="") as f:
                csv.writer(f).writerow(["hand", "steps", "epsilon", "loss", "mean_q", "entropy", "eval_bb_per_hand"])

        best = float("-inf")

        def record_checkpoint():
            nonlocal best

            scores = self.evaluate(eval_hands)

            row = (
                [self.hands_played]
                + [scores[name] for name in opponent_names]
                + [scores["overall"]]
            )

            with open(path, "a", newline="") as f:
                csv.writer(f).writerow(row)

            if dqn_log is not None:
                with dqn_log.open("a", newline="") as f:
                    csv.writer(f).writerow([
                        self.hands_played, self.learner.total_steps, self.learner.epsilon(),
                        self.learner.last_loss,
                        # Mean predicted Q and (C51 only) entropy of the return distribution, last batch.
                        getattr(self.learner, "last_mean_q", None),
                        getattr(self.learner, "last_entropy", None),
                        scores["overall"] / 100,
                    ])

            filename = f"checkpoint_{self.hands_played}.pt"
            self.learner.save_checkpoint(self.logs_dir, filename)

            if scores["overall"] > best:
                best = scores["overall"]
                self.learner.save_checkpoint(self.logs_dir, "best.pt")

            self.learner.save_checkpoint(self.logs_dir, "latest.pt")

            print()
            print(row)

        record_checkpoint()

        for hand in range(num_hands):
            self.play_training_hand()

            if self.hands_played % eval_every == 0 or hand == num_hands - 1:
                record_checkpoint()
