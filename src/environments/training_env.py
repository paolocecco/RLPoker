import os
import random
import copy
import numpy as np
import torch

from rlcard.utils import reorganize 
from environments.rlcard_env import create_environment
from agents.agent_wrapper import AgentWrapper
import csv

class TrainingEnv():

    def __init__(self, learner, opponents, env_config=None, seed=None, log_dir="runs/default"):
        self.learner = learner
        if not hasattr(self.learner, "feed"):
            raise ValueError("Learner needs feed method")
        if not opponents:
            raise ValueError("TrainingEnv needs at least one opponent")

        # Adapt ordinary policy functions to RLCard's agent interface.
        self.opponents = []
        for opponent in opponents:
            if hasattr(opponent, "step") and hasattr(opponent, "eval_step") and hasattr(opponent, "use_raw"):
                opponent.name = getattr(opponent, "name", type(opponent).__name__)
                self.opponents.append(opponent)
            else:
                wrapped_agent = AgentWrapper(opponent)
                self.opponents.append(wrapped_agent)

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
            torch.manual_seed(self.eval_seed)
            self.eval_env.seed(self.eval_seed)
            return self._evaluate_opponents(num_hands)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if eval_rng_state is not None:
                eval_rng.bit_generator.state = eval_rng_state

    def _evaluate_opponents(self, num_hands):

        scores = {}

        for opponent in self.opponents:
            total = 0
            for hand in range(0,num_hands):
                if hasattr(opponent, "reset"):
                    opponent.reset()
                learner_pos = hand % 2
                agents = [None, None]
                agents[learner_pos] = self.learner
                agents[1 - learner_pos] = opponent
                self.eval_env.set_agents(agents)
            
                trajectories, payoffs = self.eval_env.run(is_training=False)

                total += payoffs[learner_pos]

            scores[opponent.name] = float((total / num_hands) * 100)


        overall_avg = sum(scores.values())  /len(scores)
        scores["overall"] = overall_avg

        return scores

    
    def train(self, num_hands= 10000,eval_every=5000, eval_hands=1000):
        path = os.path.join(self.logs_dir, "eval_log.csv")
        opponent_names = [opponent.name for opponent in self.opponents]
        header = ["hands_played"] + opponent_names + ["overall"]

        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(header)


        best = float("-inf")
        for hand in range(0, num_hands):
            self.play_training_hand()

            # Save the final hand even when the regular evaluation interval is incomplete.
            if self.hands_played % eval_every == 0 or hand == num_hands - 1:

                scores = self.evaluate(eval_hands)

                row = [self.hands_played] + [scores[name] for name in opponent_names] + [scores["overall"]]

                with open(path, "a", newline="") as f:
                    csv.writer(f).writerow(row)

                if scores["overall"] > best:
                    best = scores["overall"]
                    self.learner.save_checkpoint(self.logs_dir, "best.pt")

                self.learner.save_checkpoint(self.logs_dir, "latest.pt")

                print()
                print(row)

        
        return
