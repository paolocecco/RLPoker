# Evaluate a saved SAC model through the existing detailed_evaluation() function.

import argparse
import json
from pathlib import Path
import sys

# Prefer this checkout when another RLPoker version is installed in the environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from rlcard.utils import set_seed

from agents.opponents import OPPONENTS, make_opponent
from agents.sac_agent import load_sac
from environments.experiment import detailed_evaluation


def main():
    parser = argparse.ArgumentParser(description="Evaluate SAC using the shared detailed evaluator.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=["loose_equity"])
    parser.add_argument("--hands", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20042)
    parser.add_argument("--output", type=Path, default=Path("results/sac_evaluation"))
    args = parser.parse_args()
    if args.hands < 2 or args.hands % 2:
        parser.error("hands must be an even number of at least two")
    if len(set(args.opponents)) != len(args.opponents):
        parser.error("choose each opponent only once")
    torch.set_num_threads(1)
    set_seed(args.seed)
    # Restore the same feature layout that the model was trained with.
    learner = load_sac(args.checkpoint)
    opponents = []
    for name in args.opponents:
        opponent = make_opponent(name)
        opponent.name = name
        opponents.append(opponent)
    args.output.mkdir(parents=True, exist_ok=True)
    # The shared evaluator plays both seats without feeding new training experience.
    metrics = detailed_evaluation(
        learner, opponents, env_config=learner.env_config, num_hands=args.hands, out_dir=str(args.output),
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "learner": type(learner).__name__,
        "seed": args.seed,
        "state_size": learner.observation_size,
        "env_config": learner.env_config,
        "final": metrics,
        "overall_bb_per_100": sum(item["bb_per_100"] for item in metrics.values()) / len(metrics),
    }
    text = json.dumps(report, indent=2, default=float)
    (args.output / "results.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
