
from evaluation.runner import evaluate_agents
from evaluation.metrics import calculate_metrics
from evaluation.plots import (
    plot_cumulative_profit,
    plot_action_distribution
)

from agents.poker_agents import (
    tight_equity_agent,
    improved_rule_based_agent,
    loose_aggressive_agent
)


def main():

    # Agent we want to evaluate
    agent = tight_equity_agent

    # Opponents to evaluate against
    opponents = [
        ("Improved Rule-Based", improved_rule_based_agent),
        ("Loose Aggressive", loose_aggressive_agent)
    ]

    num_hands = 1000
    summary = []

    # Evaluate each opponent separately
    for opponent_name, opponent in opponents:

        print(f"\nEvaluating against {opponent_name}")

        hands, actions = evaluate_agents(
            agent,
            opponent,
            num_hands=num_hands
        )

        metrics = calculate_metrics(
            hands,
            actions,
            player_id=0
        )
        for category, counts in metrics["action_counts_by_hand_strength"].items():
            print(f"  {category}: {counts}")
        
        summary.append({
        "opponent": opponent_name,
        "bb_per_100": metrics["bb_per_100"],
        "win_rate": metrics["win_rate"]
    })
    print("\n--- EVALUATION SUMMARY ---")

    for result in summary:
        print(
            f"{result['opponent']}: "
            f"{result['bb_per_100']:.2f} BB/100, "
            f"{result['win_rate']:.1%} win rate"
        )

    print(f"Total profit: {metrics['total_profit']:.2f} BB")
    print(f"BB/100: {metrics['bb_per_100']:.2f}")
    print(f"Win rate: {metrics['win_rate']:.1%}")

    # Create separate plot files for each opponent
    filename = opponent_name.lower().replace(" ", "_").replace("-", "_")

    plot_cumulative_profit(
        hands,
        save_path=f"results/{filename}/cumulative_profit.png"
    )

    plot_action_distribution(
        actions,
        save_path=f"results/{filename}/action_distribution.png"
    )


if __name__ == "__main__":
    main()
