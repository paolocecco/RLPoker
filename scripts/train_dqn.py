# Run from the repo root: python scripts/train_dqn.py --opponent random --hands 30000

import argparse
import csv
import os

import rlcard
from rlcard.utils import reorganize, tournament, set_seed

import environments.extended_rlcard_env  # registers "limit-holdem-ext" with RLCard

from agents.dqn.agent import DQNAgent
from agents.opponents import OPPONENTS, make_opponent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hands", type=int, default=30_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--eval-hands", type=int, default=5_000)
    parser.add_argument("--opponent", default="random", choices=list(OPPONENTS))
    parser.add_argument("--log", default=None, help="default: logs/dqn_vs_<opponent>_seed<seed>.csv")
    args = parser.parse_args()
    if args.log is None:
        args.log = f"logs/dqn_vs_{args.opponent}_seed{args.seed}.csv"

    set_seed(args.seed)
    # Separate envs so evaluation hands never mix with training hands.
    env = rlcard.make("limit-holdem-ext", config={"seed": args.seed})
    eval_env = rlcard.make("limit-holdem-ext", config={"seed": args.seed + 1000})

    agent = DQNAgent(state_dim=env.state_shape[0][0])
    # We are always seat 0. RLCard randomises the blinds each hand, so we still play both positions.
    env.set_agents([agent, make_opponent(args.opponent)])
    eval_env.set_agents([agent, make_opponent(args.opponent)])
    print(f"Training against {args.opponent}, logging to {args.log}")

    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    with open(args.log, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["hand", "steps", "epsilon", "loss", "eval_bb_per_hand"])

        for hand in range(1, args.hands + 1):
            trajectories, payoffs = env.run(is_training=True)
            transitions = reorganize(trajectories, payoffs)

            # Learn only from our own seat.
            for transition in transitions[0]:
                agent.feed(transition)

            if hand % args.eval_every == 0:
                # Greedy play; returns average payoff per hand for each seat.
                score = tournament(eval_env, args.eval_hands)[0]
                writer.writerow([hand, agent.total_steps, agent.epsilon(), agent.last_loss, score])
                f.flush()  # so a crash does not lose the curve
                print(f"hand {hand:>6}  eps {agent.epsilon():.2f}  "
                      f"loss {agent.last_loss}  eval {score:+.3f} BB/hand")


if __name__ == "__main__":
    main()
