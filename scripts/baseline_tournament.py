"""Run a heads-up round robin for the fixed Limit Hold'em opponents."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
import random

from agents.poker_agents import (
    calling_station_agent,
    loose_aggressive_agent,
    loose_equity_agent,
    random_agent,
    rule_based_agent,
    tight_aggressive_agent,
    tight_equity_agent,
)
from evaluation.metrics import calculate_metrics
from evaluation.runner import evaluate_agents


OPPONENTS = {
    "Random": random_agent,
    "Rule-based": rule_based_agent,
    "Always-call": calling_station_agent,
    "Tight-aggressive (TAG)": tight_aggressive_agent,
    "Loose-aggressive (LAG)": loose_aggressive_agent,
    "Tight equity-based": tight_equity_agent,
    "Loose equity-based": loose_equity_agent,
}


def report_row(hands, actions):
    metrics = calculate_metrics(hands, actions)
    distribution = metrics.pop("action_distribution")
    metrics.pop("action_counts")
    metrics.pop("player_id")
    return {
        **metrics,
        **{f"{action}_frequency": frequency for action, frequency in distribution.items()},
    }


def run_tournament(hands_per_seat, seed):
    matchups = []
    tournament_hands = {name: [] for name in OPPONENTS}
    tournament_actions = {name: [] for name in OPPONENTS}
    seeds = random.Random(seed)

    for first, second in combinations(OPPONENTS, 2):
        pair_hands = {first: [], second: []}
        pair_actions = {first: [], second: []}

        for seats in ((first, second), (second, first)):
            # Policies use Python's global RNG. Seed it independently of the deal.
            random.seed(seeds.getrandbits(32))
            hands, actions = evaluate_agents(
                *(OPPONENTS[name] for name in seats),
                num_hands=hands_per_seat,
                seed=seeds.getrandbits(32),
            )
            for seat, name in enumerate(seats):
                # Express each player's records from seat zero and use consecutive
                # hand IDs across the tournament so VPIP counts each hand once.
                offset = len(tournament_hands[name])
                player_hands = [
                    {
                        **hand,
                        "hand_id": offset + hand["hand_id"],
                        "player_0": name,
                        "payoff_0": hand[f"payoff_{seat}"],
                    }
                    for hand in hands
                ]
                player_actions = [
                    {
                        **action,
                        "hand_id": offset + action["hand_id"],
                        "player_id": 0,
                    }
                    for action in actions
                    if action["player_id"] == seat
                ]
                pair_hands[name].extend(player_hands)
                pair_actions[name].extend(player_actions)
                tournament_hands[name].extend(player_hands)
                tournament_actions[name].extend(player_actions)

        for name, opponent in ((first, second), (second, first)):
            row = report_row(pair_hands[name], pair_actions[name])
            matchups.append({"opponent": opponent, **row})
        print(f"Completed {first} vs {second}", flush=True)

    standings = [
        report_row(tournament_hands[name], tournament_actions[name])
        for name in OPPONENTS
    ]
    standings.sort(key=lambda row: row["average_profit_bb_per_hand"], reverse=True)
    return standings, matchups


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands-per-seat", type=int, default=10_000,
                        help="hands per seat order for each pair (default: 10000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/baseline_tournament"),
                        help="directory for the standings and matchup CSVs")
    args = parser.parse_args()
    if args.hands_per_seat < 1:
        parser.error("--hands-per-seat must be at least 1")

    standings, matchups = run_tournament(args.hands_per_seat, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "standings.csv", standings)
    write_csv(args.output_dir / "matchups.csv", matchups)
    print(f"Reports saved to {args.output_dir}")


if __name__ == "__main__":
    main()
