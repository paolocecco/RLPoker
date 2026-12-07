
def calculate_metrics(hand_results, action_history, player_id=0):
    """Calculate performance metrics for a player."""

    num_hands = len(hand_results)

    if num_hands == 0:
        raise ValueError("No hands available for evaluation")

    # 1. Extract the player's payoffs
    payoffs = [
        hand[f"payoff_{player_id}"]
        for hand in hand_results
    ]

    # 2. Calculate profitability
    total_profit = sum(payoffs)
    bb_per_100 = total_profit / num_hands * 100

    # 3. Calculate win/loss/tie rates
    wins = sum(payoff > 0 for payoff in payoffs)
    losses = sum(payoff < 0 for payoff in payoffs)
    ties = sum(payoff == 0 for payoff in payoffs)

    win_rate = wins / num_hands
    loss_rate = losses / num_hands
    tie_rate = ties / num_hands

    # 4. Count the player's actions
    actions = [
        record["selected_action"]
        for record in action_history
        if record["player_id"] == player_id
    ]

    action_counts = {
        action: actions.count(action)
        for action in ["fold", "check", "call", "raise"]
    }

    total_actions = len(actions)

    action_distribution = {
        action: count / total_actions if total_actions else 0
        for action, count in action_counts.items()
    }
    agent_name = hand_results[0][f"player_{player_id}"]

    return {
        "agent": agent_name,
        "player_id": player_id,
        "num_hands": num_hands,
        "total_profit": total_profit,
        "bb_per_100": bb_per_100,
        "win_rate": win_rate,
        "loss_rate": loss_rate,
        "tie_rate": tie_rate,
        "action_counts": action_counts,
        "action_distribution": action_distribution
    }
