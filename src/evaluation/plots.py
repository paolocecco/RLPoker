
import matplotlib.pyplot as plt
from pathlib import Path


def plot_cumulative_profit(hand_results, save_path=None):

    player0_profit = [0]
    player1_profit = [0]

    for hand in hand_results:
        player0_profit.append(
            player0_profit[-1] + hand["payoff_0"]
        )
        player1_profit.append(
            player1_profit[-1] + hand["payoff_1"]
        )

    hands = range(len(player0_profit))

    plt.figure(figsize=(10, 5))

    plt.plot(hands, player0_profit, label="Player 0")
    plt.plot(hands, player1_profit, label="Player 1")

    plt.axhline(0, linestyle="--", linewidth=1)

    plt.xlabel("Hands played")
    plt.ylabel("Cumulative profit (BB)")
    plt.title("Cumulative Profit During Evaluation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)

    plt.close()



def plot_action_distribution(action_history, save_path=None):

    actions = ["fold", "check", "call", "raise"]

    player0_actions = [
        record["selected_action"]
        for record in action_history
        if record["player_id"] == 0
    ]

    player1_actions = [
        record["selected_action"]
        for record in action_history
        if record["player_id"] == 1
    ]

    def calculate_percentages(player_actions):
        if not player_actions:
            return [0] * len(actions)

        return [
            player_actions.count(action) / len(player_actions) * 100
            for action in actions
        ]

    player0_percentages = calculate_percentages(player0_actions)
    player1_percentages = calculate_percentages(player1_actions)

    import numpy as np

    x = np.arange(len(actions))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        x - width / 2,
        player0_percentages,
        width,
        label="Player 0"
    )

    plt.bar(
        x + width / 2,
        player1_percentages,
        width,
        label="Player 1"
    )

    plt.xticks(x, [action.capitalize() for action in actions])
    plt.xlabel("Action")
    plt.ylabel("Percentage of decisions (%)")
    plt.title("Action Distribution")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)


    plt.close()
