"""
One call that trains a learner and evaluates it, writing everything to runs/<name>/.

    from environments.experiment import run_experiment
    run_experiment("dqn_164_vs_pool", opponents=[tight_aggressive_agent, calling_station_agent])

Output folder:
    eval_log.csv               BB/100 per opponent at each evaluation during training
    learning_curve.png         the CSV as a chart
    latest.pt / best.pt        checkpoints (best = highest overall BB/100 during training)
    final_results.json         settings + detailed final metrics for the best checkpoint
    final/<opponent>/*.png     cumulative profit and action distribution per opponent
"""

import copy
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from rlcard.agents import DQNAgent
from rlcard.utils import set_seed

from agents.dqn.agent import DQNAgent as ProjectDQNAgent
from agents.agent_wrapper import AgentWrapper
from environments.rlcard_env import create_environment
from environments.training_env import TrainingEnv
from evaluation.metrics import calculate_metrics
from evaluation.plots import plot_action_distribution, plot_cumulative_profit
from evaluation.runner import evaluate_agents


class LearnedAgentPlayer:
    """Lets runner.py call a learned agent like the heuristic agents.

    runner.py calls player(state) and expects an action name such as "raise".
    A learned agent has eval_step(state), which returns an action id, so this
    calls eval_step and turns the id into a name. DQN can act greedily; SAC
    samples its learned mixed strategy during evaluation.
    """

    def __init__(self, agent, actions, name="learner"):
        self.agent = agent
        self.actions = actions
        self.__name__ = name

    def __call__(self, state):
        action_id, _ = self.agent.eval_step(state)
        return self.actions[action_id]
    

class OpponentRunnerPlayer:
    def __init__(self, opponent):
        self.opponent = opponent
        self.__name__ = opponent.name

    def __call__(self, state):
        return self.opponent.step(state)

    def reset(self):
        if hasattr(self.opponent, "reset"):
            self.opponent.reset()


def _as_runner_player(opponent, actions):
    if isinstance(opponent, AgentWrapper):
        return opponent.fn

    if not getattr(opponent, "use_raw", True):
        return LearnedAgentPlayer(
            opponent, actions, name=opponent.name
        )

    return OpponentRunnerPlayer(opponent)

def _swap_seats(hand_results, action_history, hand_offset):
    """Relabel a run where the learner sat in seat 1 so the learner is player 0."""
    hands = [{
        "hand_id": h["hand_id"] + hand_offset,
        "player_0": h["player_1"], "player_1": h["player_0"],
        "payoff_0": h["payoff_1"], "payoff_1": h["payoff_0"],
    } for h in hand_results]
    actions = [{**a, "hand_id": a["hand_id"] + hand_offset, "player_id": 1 - a["player_id"]}
               for a in action_history]
    return hands, actions


def detailed_evaluation(learner, opponents, env_config=None, num_hands=2000, out_dir=None):
    """runner.py evaluation of `learner` against each opponent, half the hands from each seat.

    Returns {opponent name: metrics dict from calculate_metrics}. If out_dir is
    given, saves cumulative-profit and action-distribution plots per opponent.
    """
    actions = create_environment(config=env_config).actions
    me = LearnedAgentPlayer(learner, actions)
    half = num_hands // 2
    report = {}

    for opponent in opponents:
        other = _as_runner_player(opponent, actions)
        print(f"  final evaluation vs {opponent.name} ({2 * half} hands)...")

        hands0, actions0 = evaluate_agents(me, other, num_hands=half, env_config=env_config)
        hands1, actions1 = evaluate_agents(other, me, num_hands=half, env_config=env_config)
        hands1, actions1 = _swap_seats(hands1, actions1, hand_offset=half)

        hands, action_log = hands0 + hands1, actions0 + actions1
        metrics = calculate_metrics(hands, action_log, player_id=0)
        metrics["opponent"] = opponent.name
        report[opponent.name] = metrics

        if out_dir is not None:
            folder = os.path.join(out_dir, "final", opponent.name)
            plot_cumulative_profit(hands, save_path=os.path.join(folder, "cumulative_profit.png"))
            plot_action_distribution(action_log, save_path=os.path.join(folder, "action_distribution.png"))

    return report


def plot_learning_curve(csv_path, save_path):
    """Plot BB/100 against hands trained, one line per opponent plus overall."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    hands = [int(r["hands_played"]) for r in rows]
    plt.figure(figsize=(10, 5))
    for column in rows[0]:
        if column == "hands_played":
            continue
        values = [float(r[column]) for r in rows]
        if column == "overall":
            plt.plot(hands, values, label="overall", linewidth=2.5, color="black")
        else:
            plt.plot(hands, values, label=column, alpha=0.8)

    plt.axhline(0, linestyle="--", linewidth=1, color="grey")
    plt.xlabel("Training hands")
    plt.ylabel("BB/100 (evaluation)")
    plt.title("Learning curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_experiment(
    name,
    opponents,
    env_config=None,
    learner=None,
    train_hands=100_000,
    eval_every=5_000,
    eval_hands=1_000,
    final_eval_hands=2_000,
    seed=None,
    evaluation_opponents=None,
    dqn_log=None,
):
    """Train `learner` against `opponents`, then evaluate its best checkpoint in detail.

    name:              folder name under runs/ (use a new name for every run)
    opponents:         list of agents; plain functions are wrapped automatically
    evaluation_opponents: defaults to all seven registered opponents
    env_config:        state encoding, e.g. GROUP_131; None = full 164 inputs
    learner:           agent to train; None builds an RLCard DQN sized for env_config
    train_hands:       training hands
    eval_every:        evaluate (CSV row + checkpoint) every this many hands
    eval_hands:        hands per opponent in each evaluation during training
    final_eval_hands:  hands per opponent in the final evaluation (split across both seats)
    """
    if seed is not None:
        set_seed(seed)
    log_dir = os.path.join("runs", name)

    # 1. Learner, sized to this env's encoding
    if learner is None:
        probe = create_environment(config=env_config)
        learner = DQNAgent(num_actions=probe.num_actions,
                           state_shape=probe.state_shape[0],
                           mlp_layers=[128, 128])

    # 2. Train (writes eval_log.csv, latest.pt, best.pt)
    env = TrainingEnv(
        learner,
        opponents,
        env_config=env_config,
        seed=seed,
        log_dir=log_dir,
        evaluation_opponents=evaluation_opponents,
    )
    print(f"Training '{name}' for {train_hands} hands against "
          f"{[o.name for o in env.opponents]}")
    env.train(num_hands=train_hands, eval_every=eval_every, eval_hands=eval_hands, dqn_log=dqn_log)
    print()

    csv_path = os.path.join(log_dir, "eval_log.csv")
    if os.path.exists(csv_path):
        plot_learning_curve(csv_path, os.path.join(log_dir, "learning_curve.png"))

    # 3. Reload the best checkpoint (the learner in memory is the latest one)
    best_path = os.path.join(log_dir, "best.pt")
    evaluated = "latest (in memory)"
    if os.path.exists(best_path) and hasattr(type(learner), "from_checkpoint"):
        checkpoint = torch.load(best_path, weights_only=False)
        learner = type(learner).from_checkpoint(checkpoint)
        evaluated = "best.pt"
    elif os.path.exists(best_path) and isinstance(learner, ProjectDQNAgent):
        # Only the online network is needed for greedy evaluation.
        learner = copy.copy(learner)
        learner.q_net = copy.deepcopy(learner.q_net)
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        learner.q_net.load_state_dict(checkpoint["q_net"])
        evaluated = "best.pt"

    # 4. Detailed evaluation with runner.py + metrics.py + plots.py
    print(f"Final evaluation of {evaluated}:")
    report = detailed_evaluation(
        learner,
        env.evaluation_opponents,
        env_config=env_config,
        num_hands=final_eval_hands,
        out_dir=log_dir,
    )

    overall = sum(m["bb_per_100"] for m in report.values()) / len(report)

    best_training_eval = None
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            best_training_eval = max((float(r["overall"]) for r in csv.DictReader(f)), default=None)

    # 5. Save settings and results together
    results = {
        "name": name,
        "learner": type(learner).__name__,
        "learner_settings": getattr(learner, "settings", None),
        "seed": seed,
        "env_config": env_config,
        "state_size": env.env.state_shape[0][0],
        "training_opponents": [o.name for o in env.opponents],
        "evaluation_opponents": [o.name for o in env.evaluation_opponents],
        "train_hands": train_hands,
        "eval_every": eval_every,
        "eval_hands": eval_hands,
        "final_eval_hands": final_eval_hands,
        "evaluated_checkpoint": evaluated,
        "best_training_eval_bb_per_100": best_training_eval,
        "final_overall_bb_per_100": overall,
        "final": report,
    }
    with open(os.path.join(log_dir, "final_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    # 6. Summary
    print(f"\n=== {name}: final results ({evaluated}) ===")
    print(f"{'opponent':<26}{'BB/100':>9}{'win':>8}{'fold':>7}{'check':>7}{'call':>7}{'raise':>7}")
    for opp, m in report.items():
        d = m["action_distribution"]
        print(f"{opp:<26}{m['bb_per_100']:>9.1f}{m['win_rate']:>8.1%}"
              f"{d['fold']:>7.0%}{d['check']:>7.0%}{d['call']:>7.0%}{d['raise']:>7.0%}")
    print(f"{'overall':<26}{overall:>9.1f}")
    print(f"\nEverything saved in {log_dir}")

    return results
