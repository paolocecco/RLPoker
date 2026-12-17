"""Edit the settings below, then run python scripts/train_unified.py from the repo root."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from rlcard.utils import set_seed

from agents.dqn.agent import DQNAgent
from agents.opponents import OPPONENTS, make_opponent
from agents.sac_agent import SACAgent
from environments.experiment import run_experiment
from environments.rlcard_env import create_environment

ALGORITHM = "DQN"  # Change to "SAC" to run the same experiment with SAC.

# Available names for either opponent list:
# "random", "calling_station", "loose_aggressive", "tight_aggressive",
# "rule_based", "loose_equity", "tight_equity"
TRAINING_OPPONENTS = ["loose_equity"]
EVALUATION_OPPONENTS = list(OPPONENTS)  # All seven, independent of training.
SEED = 42
ENV_CONFIG = {"game": "limit-holdem"}
TRAIN_HANDS = 50_000
EVAL_EVERY = 10_000
EVAL_HANDS = 1_000
FINAL_EVAL_HANDS = 10_000
RUN_TAG = "run1"  # Change for repeat runs with the same algorithm, opponents and seed.


def build_opponents(names):
    if not names or len(set(names)) != len(names):
        raise ValueError("Each opponent list must be nonempty and contain unique names.")
    opponents = []
    for name in names:
        agent = make_opponent(name)
        agent.name = name  # Keep registry names in the CSV, including random.
        opponents.append(agent)
    return opponents


def main():
    algorithm = ALGORITHM.upper()
    if algorithm not in ("DQN", "SAC"):
        raise ValueError("ALGORITHM must be DQN or SAC")
    if min(TRAIN_HANDS, EVAL_EVERY, EVAL_HANDS) < 1:
        raise ValueError("Training hands, evaluation interval and evaluation hands must be positive.")
    if FINAL_EVAL_HANDS < 2 or FINAL_EVAL_HANDS % 2:
        raise ValueError("FINAL_EVAL_HANDS must split evenly between both seats.")

    name = f"{algorithm.lower()}_vs_{'_'.join(TRAINING_OPPONENTS)}_seed{SEED}_{RUN_TAG}"
    folder = Path("runs") / name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} already contains results. Change RUN_TAG for a new run.")

    torch.set_num_threads(1)
    set_seed(SEED)
    training = build_opponents(TRAINING_OPPONENTS)
    evaluation = build_opponents(EVALUATION_OPPONENTS)
    probe = create_environment(config=ENV_CONFIG, seed=SEED)
    state_dim = probe.state_shape[0][0]
    if algorithm == "DQN":
        learner = DQNAgent(state_dim=state_dim, num_actions=probe.num_actions)
    else:
        learner = SACAgent(
            state_dim=state_dim,
            num_actions=probe.num_actions,
            seed=SEED,
            env_config=ENV_CONFIG,
            buffer_size=100_000,  # Match scripts/train_sac.py.
        )

    return run_experiment(
        name,
        opponents=training,
        evaluation_opponents=evaluation,
        learner=learner,
        env_config=ENV_CONFIG,
        train_hands=TRAIN_HANDS,
        eval_every=EVAL_EVERY,
        eval_hands=EVAL_HANDS,
        final_eval_hands=FINAL_EVAL_HANDS,
        seed=SEED,
    )


if __name__ == "__main__":
    main()
