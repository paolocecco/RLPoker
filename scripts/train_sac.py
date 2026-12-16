# Train SAC through the repository's existing run_experiment() and TrainingEnv.train() functions.

import argparse
from pathlib import Path
import sys

# Prefer this checkout when another RLPoker version is installed in the environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from rlcard.utils import set_seed

from agents.opponents import OPPONENTS, make_opponent
from agents.sac_agent import SACAgent
from environments.experiment import run_experiment
from environments.extended_rlcard_env import GROUP_131, GROUP_131_FIXED
from environments.rlcard_env import create_environment


def main():
    parser = argparse.ArgumentParser(description="Train SAC using the shared experiment function.")
    parser.add_argument("--name", help="Folder name under runs/; choose a new name for each experiment")
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=["loose_equity"])
    parser.add_argument("--representation", choices=["full", "group131", "group131_fixed"], default="full")
    parser.add_argument("--hands", "--episodes", dest="hands", type=int, default=20000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-hands", type=int, default=500)
    parser.add_argument("--final-eval-hands", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lr", "--learning-rate", type=float, default=0.0003)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--warmup", type=int, default=1000)
    args = parser.parse_args()
    if args.hands < 1 or args.eval_every < 1 or args.eval_hands < 1:
        parser.error("hands, eval-every, and eval-hands must be positive")
    if args.lr <= 0:
        parser.error("lr must be positive")
    if args.final_eval_hands < 2 or args.final_eval_hands % 2:
        parser.error("final-eval-hands must be an even number of at least two")
    if len(set(args.opponents)) != len(args.opponents):
        parser.error("choose each opponent only once")
    if args.name is None:
        args.name = f"sac_{args.representation}_vs_{'_'.join(args.opponents)}_seed{args.seed}"
    folder = Path("runs") / args.name
    if folder.exists() and any(folder.iterdir()):
        parser.error("the run folder is not empty; choose a new --name")
    torch.set_num_threads(1)
    set_seed(args.seed)
    configurations = {"full": None, "group131": GROUP_131, "group131_fixed": GROUP_131_FIXED}
    env_config = configurations[args.representation]
    # Read the feature count from the environment instead of fixing it at 164.
    probe = create_environment(config=env_config, seed=args.seed)
    learner = SACAgent(
        state_dim=probe.state_shape[0][0],
        num_actions=probe.num_actions,
        hidden_size=args.hidden_size,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        warmup=args.warmup,
        seed=args.seed,
        env_config=env_config,
    )
    opponents = []
    for name in args.opponents:
        opponent = make_opponent(name)
        opponent.name = name
        opponents.append(opponent)

    # The existing experiment function handles the hand loop, evaluation, and saving.
    run_experiment(
        args.name, opponents, env_config=env_config, learner=learner,
        train_hands=args.hands, eval_every=args.eval_every, eval_hands=args.eval_hands,
        final_eval_hands=args.final_eval_hands, seed=args.seed,
    )


if __name__ == "__main__":
    main()
