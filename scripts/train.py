"""Edit the settings below, then run python scripts/train.py from the repo root."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from rlcard.utils import set_seed

from agents.dqn.agent import DQNAgent
from agents.opponents import OPPONENTS, make_opponent
from agents.sac_agent import SACAgent
from environments.experiment import run_experiment
from environments.extended_rlcard_env import FULL_164, GROUP_131, GROUP_131_FIXED
from environments.rlcard_env import create_environment

ALGORITHM = "DQN"  # Change to "SAC" to run the same experiment with SAC.

# Available names for either opponent list:
# "random", "calling_station", "loose_aggressive", "tight_aggressive",
# "rule_based", "loose_equity", "tight_equity"
TRAINING_OPPONENTS = ["loose_equity"]
EVALUATION_OPPONENTS = list(OPPONENTS)  # All seven, independent of training.
SEED = 42
REPRESENTATION = "full"  # full (173), full164, group131 or group131_fixed
TRAIN_HANDS = 50_000
EVAL_EVERY = 10_000
EVAL_HANDS = 1_000
FINAL_EVAL_HANDS = 10_000
RUN_TAG = "run1"  # Change for repeat runs with the same algorithm, opponents and seed.


DQN_CONFIG = {
    "hidden": 128,
    "lr": 0.0001,
    "gamma": 0.99,
    "buffer_size": 100_000,
    "batch_size": 64,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_steps": 50_000,
    "target_update": 1_000,
    "warmup": 1_000,
    # C51 support, used with --distributional. Payoffs are in big blinds and heads-up limit
    # hold'em can win or lose at most 25 BB, so +-25 never clamps a return.
    "n_atoms": 51,
    "v_min": -25.0,
    "v_max": 25.0,
}

SAC_CONFIG = {
    "hidden_size": 256,
    "hidden_layers": 2,
    "lr": 0.0003,
    "batch_size": 128,
    "buffer_size": 100_000,
    "warmup": 1_000,
    "gamma": 1.0,
    "tau": 0.005,
    "initial_alpha": 0.1,
    "entropy_ratio": 0.1,
    "entropy_start_ratio": 0.3,
    "entropy_decay_steps": 1_000_000,
    "avoid_free_folds": True,
    "suit_augmentation": True,
}

REPRESENTATIONS = {"full": None, "full164": FULL_164, "group131": GROUP_131,
                   "group131_fixed": GROUP_131_FIXED}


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
    parser = argparse.ArgumentParser(description="Train DQN or SAC with shared evaluation settings.")
    parser.add_argument("--algorithm", type=str.upper, choices=["DQN", "SAC"], default=ALGORITHM)
    parser.add_argument("--opponents", "--opponent", nargs="+", choices=OPPONENTS, default=TRAINING_OPPONENTS)
    parser.add_argument("--evaluation-opponents", nargs="+", choices=OPPONENTS, default=EVALUATION_OPPONENTS)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default=REPRESENTATION)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--hands", "--episodes", type=int, default=TRAIN_HANDS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--eval-hands", type=int, default=EVAL_HANDS)
    parser.add_argument("--final-eval-hands", type=int, default=FINAL_EVAL_HANDS)
    parser.add_argument("--name", help="Override the generated run folder name")
    parser.add_argument("--log", type=Path, help="DQN diagnostics CSV (default: runs/<name>/dqn.csv)")
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--hidden-layers", type=int, help="Number of hidden layers (SAC only)")
    parser.add_argument("--lr", "--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--buffer-size", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--entropy-start-ratio", type=float, help="Starting SAC entropy target ratio")
    parser.add_argument("--entropy-ratio", type=float, help="Final SAC entropy target ratio")
    parser.add_argument("--entropy-decay-steps", type=int, help="SAC decisions after warmup to reach the final entropy ratio")
    parser.add_argument("--no-suit-augmentation", action="store_true", help="Disable SAC replay suit shuffling")
    parser.add_argument("--double", action="store_true", help="Use Double DQN")
    parser.add_argument("--dueling", action="store_true", help="Use a dueling network")
    parser.add_argument("--distributional", action="store_true", help="Use distributional DQN (C51)")
    parser.add_argument("--n-atoms", type=int, help="C51 support size (default 51)")
    parser.add_argument("--v-min", type=float, help="C51 lowest return, in big blinds (default -25)")
    parser.add_argument("--v-max", type=float, help="C51 highest return, in big blinds (default 25)")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--per", action="store_true", help="Use prioritised replay (DQN only)")
    replay.add_argument("--uniform-replay", action="store_true", help="Sample replay uniformly (SAC always does)")
    args = parser.parse_args()
    if min(args.hands, args.eval_every, args.eval_hands) < 1:
        parser.error("Training hands, evaluation interval and evaluation hands must be positive.")
    if args.final_eval_hands < 2 or args.final_eval_hands % 2:
        parser.error("Final evaluation hands must split evenly between both seats.")

    is_dqn = args.algorithm == "DQN"
    config = (DQN_CONFIG if is_dqn else SAC_CONFIG).copy()
    entropy_options = (args.entropy_start_ratio, args.entropy_ratio, args.entropy_decay_steps)
    if is_dqn and (any(value is not None for value in entropy_options) or args.no_suit_augmentation):
        parser.error("Entropy scheduling and suit augmentation options are only for SAC.")
    if not is_dqn:
        for key in ["entropy_start_ratio", "entropy_ratio", "entropy_decay_steps"]:
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        if not 0 <= config["entropy_start_ratio"] <= 1 or not 0 <= config["entropy_ratio"] <= 1:
            parser.error("Entropy target ratios must be between zero and one.")
        if config["entropy_decay_steps"] < 1:
            parser.error("Entropy decay steps must be positive.")
        if args.no_suit_augmentation:
            config["suit_augmentation"] = False
    for key in ("lr", "batch_size", "buffer_size", "warmup", "hidden_size"):
        value = getattr(args, key)
        if value is not None:
            config["hidden" if is_dqn and key == "hidden_size" else key] = value
    if args.hidden_layers is not None:
        if is_dqn:
            parser.error("--hidden-layers is only for SAC.")
        if args.hidden_layers < 1:
            parser.error("The number of hidden layers must be positive.")
        config["hidden_layers"] = args.hidden_layers
    if min(config["lr"], config["batch_size"], config["buffer_size"],
           config["hidden" if is_dqn else "hidden_size"]) <= 0:
        parser.error("Learning rate and network, batch and buffer sizes must be positive.")
    if config["buffer_size"] < config["batch_size"] or config["warmup"] < 0:
        parser.error("Buffer must fit a batch and warmup must be nonnegative.")
    if is_dqn and config["warmup"] < config["batch_size"]:
        parser.error("DQN warmup must be at least the batch size.")

    support_options = (args.n_atoms, args.v_min, args.v_max)
    if (args.double or args.dueling or args.per or args.distributional) and not is_dqn:
        parser.error("--double, --dueling, --per and --distributional are only for DQN.")
    if any(value is not None for value in support_options) and not args.distributional:
        parser.error("--n-atoms, --v-min and --v-max need --distributional.")
    if is_dqn:
        config["double"] = args.double
        config["dueling"] = args.dueling
        config["per"] = args.per
        config["distributional"] = args.distributional
        for key in ("n_atoms", "v_min", "v_max"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        if config["n_atoms"] < 2 or config["v_min"] >= config["v_max"]:
            parser.error("C51 needs at least two atoms and --v-min below --v-max.")

    name = args.name or f"{args.algorithm.lower()}_vs_{'_'.join(args.opponents)}_seed{args.seed}_{RUN_TAG}"
    folder = Path("runs") / name
    if folder.exists() and any(folder.iterdir()):
        parser.error(f"{folder} already contains results. Change RUN_TAG or --name.")
    if args.log and not is_dqn:
        parser.error("--log is only for DQN diagnostics.")
    log = (args.log or folder / "dqn.csv") if is_dqn else None
    if log and log.exists():
        parser.error(f"{log} already exists. Choose a new --log path.")

    torch.set_num_threads(1)
    set_seed(args.seed)
    training = build_opponents(args.opponents)
    evaluation = build_opponents(args.evaluation_opponents)
    env_config = REPRESENTATIONS[args.representation]
    probe = create_environment(config=env_config, seed=args.seed)
    config.update(state_dim=probe.state_shape[0][0], num_actions=probe.num_actions)
    if is_dqn:
        learner = DQNAgent(**config)
        learner.settings = config
    else:
        learner = SACAgent(**config, seed=args.seed, env_config=env_config)

    return run_experiment(
        name,
        opponents=training,
        evaluation_opponents=evaluation,
        learner=learner,
        env_config=env_config,
        train_hands=args.hands,
        eval_every=args.eval_every,
        eval_hands=args.eval_hands,
        final_eval_hands=args.final_eval_hands,
        seed=args.seed,
        dqn_log=log,
    )


if __name__ == "__main__":
    main()
