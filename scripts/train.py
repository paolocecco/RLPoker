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

NAME = "dqn_test"
ENV_CONFIG = None          # None = full 164 inputs; GROUP_131 = the group's 131-input version

# Quick test (about a minute). For a real run use roughly:
#   TRAIN_HANDS = 100_000, EVAL_EVERY = 5_000, EVAL_HANDS = 1_000, FINAL_EVAL_HANDS = 4_000
TRAIN_HANDS = 2_000
EVAL_EVERY = 500
EVAL_HANDS = 200
FINAL_EVAL_HANDS = 400


def main():
    opponents = [
        tight_aggressive_agent,
        calling_station_agent,
        AgentWrapper(loose_equity_agent, name="loose_equity"),
    ]

    run_experiment(
        NAME,
        opponents,
        env_config=ENV_CONFIG,
        train_hands=TRAIN_HANDS,
        eval_every=EVAL_EVERY,
        eval_hands=EVAL_HANDS,
        final_eval_hands=FINAL_EVAL_HANDS,
    )


if __name__ == "__main__":
    main()
