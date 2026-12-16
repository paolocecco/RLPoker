import os
import random

from rlcard.utils import reorganize 
from environments.rlcard_env import create_environment
from agents.agent_wrapper import AgentWrapper
import csv 
import torch
#Training wrapper for the enviornment

#Inputs

#(Learner, List of opponents, )

class TrainingEnv():

    def __init__(self, learner,opponents, env_config=None, seed=None, log_dir="runs/default", evaluation_opponents=None,):
        self.learner = learner
        if not hasattr(self.learner, "feed"):
            raise ValueError("Learner needs feed method")
        #wrap opponents
        if not opponents:
            raise ValueError("TrainingEnv needs at least one opponent")

        
        self.opponents = []
        self.evaluation_opponents = []

        for opponent in (
            evaluation_opponents
            if evaluation_opponents is not None
            else self.opponents
        ):
            if hasattr(opponent, "eval_step"):
                # Already an RLCard-compatible agent
                if not hasattr(opponent, "name"):
                    opponent.name = type(opponent).__name__

                self.evaluation_opponents.append(opponent)

            else:
                # A callable opponent policy
                self.evaluation_opponents.append(
                    opponent if isinstance(opponent, AgentWrapper)
                    else AgentWrapper(opponent)
                )
        for opponent in opponents:
            if hasattr(opponent, "step") and hasattr(opponent, "eval_step") and hasattr(opponent, "use_raw"):
                opponent.name = getattr(opponent, "name", type(opponent).__name__)
                self.opponents.append(opponent)
            else:
                wrapped_agent = AgentWrapper(opponent)
                self.opponents.append(wrapped_agent)

        self.results = {opponent.name: {"hands": 0, "total_payoff": 0.0} for opponent in self.opponents}
        self.env = create_environment(config=env_config, seed=seed)
        self.eval_env = create_environment(
            config=env_config,
            seed=None if seed is None else seed + 1000
        )
        
        self.hands_played = 0
        os.makedirs(log_dir, exist_ok=True)
        self.logs_dir = log_dir

    def play_training_hand(self):
        #pick random opponent
        opponent = random.choice(self.opponents)
        if hasattr(opponent, "reset"):
            opponent.reset()

        #assign agents positions 
        learner_pos = random.randint(0,1)
        agents = [None, None]
        agents[learner_pos] = self.learner
        agents[1 - learner_pos] = opponent
        self.env.set_agents(agents)

        #run the hand
        trajectories, payoffs = self.env.run(is_training=True)

        transitions = reorganize(trajectories, payoffs)

        #train the learning agent
        for transition in transitions[learner_pos]:
            self.learner.feed(transition)
        

        #update results
        self.results[opponent.name]["hands"] += 1
        self.results[opponent.name]["total_payoff"] += payoffs[learner_pos]
        self.hands_played += 1


        return opponent.name, payoffs[learner_pos]
    
    def evaluate(self, num_hands=1000):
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


        overall_avg = sum(scores.values())  /len(scores)
        scores["overall"] = overall_avg
        print(f"Both fold and check available: {self.learner.fold_and_check_available}")
        print(f"Unnecessary folds: {self.learner.unnecessary_folds}")
        return scores

    
    
    def train(self, num_hands=10000, eval_every=5000, eval_hands=1000):
        
        path = os.path.join(self.logs_dir, "eval_log.csv")
        opponent_names = [ opponent.name for opponent in self.evaluation_opponents ]
        header = ["hands_played"] + opponent_names + ["overall"]

        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(header)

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

            if self.hands_played % eval_every == 0:
                record_checkpoint()

        

        return




                    