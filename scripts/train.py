"""
Train a DQN against a list of opponents, then evaluate its best checkpoint.

Run from the repo root:
    .\.pokerenv\Scripts\python.exe scripts\train.py

Results go to runs/<NAME>/ (CSV, learning curve, checkpoints, final_results.json, plots).
Use a new NAME for every run so results don't mix.
"""

from agents.agent_wrapper import AgentWrapper
from agents.poker_agents import (
    calling_station_agent,
    loose_equity_agent,
    tight_aggressive_agent,
)
from environments.experiment import run_experiment
from environments.extended_rlcard_env import GROUP_131  # noqa: F401  (for ENV_CONFIG below)
from agents.dqn.agent import DQNAgent
from agents.opponents import OPPONENTS, make_opponent
from environments.rlcard_env import create_environment

NAME = "mike_dqn_individual_loose_equity_seed42_foldtest2"
SEED = 42

TRAIN_HANDS = 50_000
EVAL_EVERY = 10_000
EVAL_HANDS = 1_000
FINAL_EVAL_HANDS = 10_000

def main():
    training_opponents = [
    make_opponent("loose_equity")
    ]

    evaluation_opponents = [
        make_opponent(name)
        for name in OPPONENTS
    ]

    ENV_CONFIG = {
    "game": "limit-holdem",
    }

    probe = create_environment(config=ENV_CONFIG, seed=SEED)

    learner = DQNAgent(
        state_dim=probe.state_shape[0][0]
    )
    import random
    import numpy as np
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    run_experiment(
        NAME,
        training_opponents,
        evaluation_opponents=evaluation_opponents,
        env_config=ENV_CONFIG,
        learner=learner,
        train_hands=TRAIN_HANDS,
        eval_every=EVAL_EVERY,
        eval_hands=EVAL_HANDS,
        final_eval_hands=FINAL_EVAL_HANDS,
        seed=SEED,
    )


if __name__ == "__main__":
    main()
