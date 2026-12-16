"""Turn our opponent functions into RLCard agents, and look them up by name.

(poker_agents.py) are plain functions: state in, action
string ("raise", "call", ...) out. RLCard's env.set_agents() wants objects
with step(), eval_step() and use_raw. OpponentAgent is that adapter.
"""

import contextlib
import io

from rlcard.agents import RandomAgent

from agents import poker_agents


class OpponentAgent:
    use_raw = True  # we return action strings like "raise", not ids

    def __init__(self, policy, name, quiet=True):
        self.policy = policy
        self.name = name
        self.quiet = quiet  # the equity agents print on every new card

    def step(self, state):
        if self.quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                return self.policy(state)
        return self.policy(state)

    def eval_step(self, state):
        return self.step(state), {}
    def reset(self):
        if hasattr(self.policy, "reset"):
            self.policy.reset()


# Name -> RLCard agent. Add new opponents here and they become available to
# --opponent in scripts/train_dqn.py.
OPPONENTS = {
    "random": lambda: RandomAgent(num_actions=4),
    "calling_station": lambda: OpponentAgent(poker_agents.calling_station_agent, "calling_station"),
    "loose_aggressive": lambda: OpponentAgent(poker_agents.loose_aggressive_agent, "loose_aggressive"),
    "tight_aggressive": lambda: OpponentAgent(poker_agents.tight_aggressive_agent, "tight_aggressive"),
    "rule_based": lambda: OpponentAgent(poker_agents.improved_rule_based_agent, "rule_based"),
    "loose_equity": lambda: OpponentAgent(poker_agents.loose_equity_agent, "loose_equity"),
    "tight_equity": lambda: OpponentAgent(poker_agents.tight_equity_agent, "tight_equity"),
}


def make_opponent(name):
    if name not in OPPONENTS:
        raise ValueError(f"Unknown opponent {name!r}. Choose from: {', '.join(OPPONENTS)}")
    return OPPONENTS[name]()
