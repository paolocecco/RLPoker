import random
import numpy as np
from agents.poker_agents import (
    random_agent,
    improved_random_agent,
    rule_based_agent,
    improved_rule_based_agent,
    calling_station_agent,
    loose_aggressive_agent,
    tight_aggressive_agent,
    loose_equity_agent,
    tight_equity_agent
)
from environments.extended_rlcard_env import describe_obs
from environments.rlcard_env import create_environment
from agents.equity_agent import EquityAgent
from evaluation.metrics import calculate_metrics
from utils.hand_evaluation import evaluate_hand_strength
from evaluation.plots import (
    plot_cumulative_profit,
    plot_action_distribution
)

ACTION_NAMES = {
    0: "Call",
    1: "Raise",
    2: "Fold",
    3: "Check",
}



def get_street(state):
    num_cards = len(state["raw_obs"]["public_cards"])

    streets = {
        0: "preflop",
        3: "flop",
        4: "turn",
        5: "river"
    }

    return streets[num_cards]

def get_agent_name(agent):
    return getattr(agent, "__name__", type(agent).__name__)




def evaluate_agents(player1, player2, num_hands=1000, env_config=None):
    player1profit = 0
    hand_results = []
    action_history = []
    # env_config must match the state encoding a learned agent was trained on
    env = create_environment(config=env_config)

    for episode in range(num_hands):
        for player in (player1, player2):
            if hasattr(player, "reset"):
                player.reset()

        state, player_id = env.reset()
        state = env.get_state(player_id)
        decision = 1

        while not env.is_over():

            legal_actions = get_legal_actions(
                env, state, player_id, decision
            )

            # Temporary random policy
            if ( player_id == 0 ):
                action = player1(state)
            else:
                action = player2(state)

            raw = state["raw_obs"]
            strength = evaluate_hand_strength(
                raw["hand"], raw["public_cards"], avoid_dummy_straights=True
            ) if raw["public_cards"] else None
            action_history.append({
                "hand_id": episode,
                "player_id": player_id,
                "street": get_street(state),
                "hand_strength": strength,
                "legal_actions": legal_actions,
                "selected_action": action
            })

            # Apply the action and obtain the next state
            state, player_id = env.step(action, raw_action = True)
            decision += 1
            


        
        player1profit += env.get_payoffs()[0]
        hand_results.append({
            "hand_id": episode,
            "player_0": get_agent_name(player1),
            "player_1":get_agent_name(player2),
            "payoff_0": float(env.get_payoffs()[0]),
        "payoff_1": float(env.get_payoffs()[1])
        })

    return hand_results, action_history



def get_legal_actions(env, state, player_id, decision):
    raw = state["raw_obs"]
    legal_actions = state["raw_legal_actions"].copy()

    return legal_actions


def main():

    hands, actions = evaluate_agents(
        tight_equity_agent,
        improved_rule_based_agent,
        num_hands=1000
    )

    player0_metrics = calculate_metrics(
        hands, actions, player_id=0
    )

    player1_metrics = calculate_metrics(
        hands, actions, player_id=1
    )

    print("\nPLAYER 0 METRICS")
    for metric, value in player0_metrics.items():
        print(f"{metric}: {value}")

    print("\nPLAYER 1 METRICS")
    for metric, value in player1_metrics.items():
        print(f"{metric}: {value}")

    plot_cumulative_profit(
        hands,
        save_path="results/plots/cumulative_profit.png"
    )

    plot_action_distribution(
        actions,
        save_path="results/plots/action_distribution.png"
    )



    
    
    


if __name__ == "__main__":
    main()



