# RLPoker

An experimental reinforcement-learning project for Limit Texas Hold'em, built
with [RLCard](https://github.com/datamllab/rlcard).

## Getting started

Create and activate a virtual environment, then install the project and its
dependencies in editable mode. Run these commands from the repository root:

```zsh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Editable installation makes the `environments` package importable without
setting `PYTHONPATH`. Repeat the install command after cloning the repository or
creating a new virtual environment.

## Run the example

```zsh
python scripts/test_script.py
```

The script creates a Limit Hold'em environment, assigns an RLCard
`RandomAgent` to each player, runs one game, and prints the player count,
available actions, state shapes, and payoffs. The payoff values vary between
runs.

## Project layout

```text
src/environments/rlcard_env.py  Creates the RLCard environment
src/agents/sac_agent.py        Discrete SAC with line-by-line comments
src/training/sac_helpers.py   Connects SAC to the environment and existing opponents
scripts/test_script.py         Runs a sample game
scripts/train_sac_agent.py     Trains SAC and saves a local checkpoint
scripts/evaluate_sac_agent.py  Evaluates a saved SAC model on fresh hands
tests/test_sac.py              Checks the SAC mathematics and poker integration
requirements.txt               Project dependencies
pyproject.toml                 Packaging configuration
```

## Dependencies

Dependencies are listed in `requirements.txt` and are installed by
`python -m pip install -e .`.

## Local Soft Actor-Critic

SAC uses the existing PyTorch dependency from `rlcard[torch]`.

Run these commands from the repository root after activating the virtual
environment described above:

```zsh
python scripts/train_sac_agent.py --episodes 20000  # Train a fresh model against improved random.
python scripts/evaluate_sac_agent.py --hands 10000  # Evaluate the saved model on fresh seeded hands.
python -m unittest discover -s tests -v  # Run the SAC mathematics and integration checks.
```

The defaults save `checkpoints/sac_agent.pt` and
`experiments/outputs/sac_training.csv`. These folders are already ignored by
Git. Training starts from a fresh model each time; `--checkpoint` and
`--log-file` let you choose different paths to keep separate runs.

A shorter functionality check is:

```zsh
python scripts/train_sac_agent.py --episodes 300 --warmup-steps 50 --batch-size 32 --buffer-size 5000 --eval-hands 200  # Exercise learning and saving quickly.
```

### How the model connects to this repository

`SACAgent` reads `state["obs"]` directly. Its input size comes from
`env.state_shape[0][0]`, so the default model uses the existing 164-feature
extended observation. It does not implement another poker encoder or read
hidden opponent cards. Its actor and two critics each have two 128-unit ReLU
hidden layers and four outputs, one for each action.

The training option `--representation` accepts `full` (164 features),
`group131` (the original comparison variant), `group131_fixed` (131 features
with corrected raise counts), and `standard` (RLCard's original 72 features).
The checkpoint records the chosen representation, and evaluation recreates
the same environment. Different representations require separate trained
models, including the two 131-feature variants because their meanings differ.
The previous model in the sibling `RLPoker` folder used a different 128-feature
encoding and is not loaded by this implementation.

There are two ways to connect a trained agent to existing code:

```python
from agents.sac_agent import load_sac  # Import the local checkpoint loader.
from environments.rlcard_env import create_environment  # Import the existing environment factory.
from rlcard.agents import RandomAgent  # Import an opponent using RLCard's numeric-action interface.

agent = load_sac("checkpoints/sac_agent.pt")  # Load a model trained with the default full representation.
env = create_environment(seed=42)  # Create the matching 164-feature environment.
env.set_agents([agent, RandomAgent(env.num_actions)])  # Connect SAC using step() and eval_step().
trajectories, payoffs = env.run(is_training=False)  # Play a hand without changing the model.
player1 = agent.raw_action  # Use this callable in the inspector, visualiser, or callable-based evaluator.
```

`step(state)` returns a numeric action ID, and `eval_step(state)` returns
`(action_id, info)` for RLCard. `raw_action(state)` converts that result to the
string expected by the existing player functions. Sampling and both learning
losses exclude illegal actions using `state["legal_actions"]`.

### How training works

The helper loop plays the learner and a fixed opponent in alternating turns.
It stores transitions from one learner decision to its next learner decision,
including opponent moves in between. It copies observations before stepping the
environment, so later changes cannot overwrite past experience.

Intermediate transitions receive reward zero. The final learner action receives
`env.get_payoffs()[learner_seat]`, which is net profit in big blinds. Terminal
transitions do not bootstrap. If the opponent folds before the learner acts,
the payoff counts toward performance but no imaginary learner action is stored.
The discount `gamma=1` preserves the value of the final payoff across the hand.

The first 1,000 learner decisions use random legal actions. After warmup, the
agent makes one update per stored decision once 128 replay entries exist:

1. Sample past decisions from the replay list.
2. Update both critics toward the reward plus the next state's soft value.
3. Update the actor toward high-value actions while rewarding some randomness.
4. Update the positive entropy temperature, `alpha`.
5. Move each target critic slightly toward its learned critic.

For the exact discrete SAC targets and actor objective, sums run over legal
actions only:

```text
V(next) = sum_a pi(a|next) * [min(Q1_target, Q2_target)(next,a) - alpha * log pi(a|next)]
y = reward + gamma * (1 - done) * V(next)
actor_loss = mean(sum_a pi(a|state) * [alpha * log pi(a|state) - min(Q1, Q2)(state,a)])
```

Using two critics helps limit optimistic value estimates. Replay reuses past
experience, while slow target updates make the learning targets less volatile.
The actor's entropy bonus encourages exploration. Alpha rises when policy
entropy is below its target and falls when entropy is above it. The target is
half the maximum entropy of the current legal-action set by default.

The defaults use Adam with learning rate `0.0003`, target update rate
`tau=0.005`, initial `alpha=0.1`, and actor/critic gradient clipping at norm 10.
These simple settings are visible in the agent's constructor. This follows
[the discrete SAC formulation](https://arxiv.org/abs/1910.07207).

### Evaluation and limitations

Training prints an initial frozen-policy evaluation, periodic evaluations,
and a final evaluation. The separate evaluation script uses a different
default seed. Evaluation alternates player IDs, preserves training randomness,
does not collect replay, and reports BB/100 with an approximate normal 95%
confidence interval. It samples the learned mixed strategy by default;
`--deterministic` chooses the most probable legal action instead.

Opponent options are `random`, `improved_random`, `calling_station`,
`rule_based`, `improved_rule_based`, `loose_equity`, and `tight_equity`.
The equity opponents retain their existing simulation cost and debugging
prints. Their caches are reset at the start of each hand. The aggressive
opponents that use dummy-card hand evaluation are not included in this runner.

```zsh
python scripts/evaluate_sac_agent.py --opponent calling_station --hands 10000  # Evaluate against another existing policy.
python scripts/evaluate_sac_agent.py --output experiments/outputs/sac_evaluation.json  # Save the fresh-hand report locally.
```

The new scripts calculate BB/100 using the actual hand count. They do not use
the inspector's existing fixed-divisor calculation. Existing poker opponents,
environments, the inspector, and the visualiser have not been edited.

A checkpoint contains network weights, optimiser state, temperature, model
settings, representation, and counters. Replay and random-generator states
are not saved, so loading is not an exact continuation of a training run.
The training script has no resume option; it always starts a fresh learner.

This is a CPU implementation intended to be readable. A short run checks the
implementation, while poker strength needs longer training and evaluation over
several opponents and seeds. The observation summarises betting history and
does not describe a full poker belief state. Good results against one baseline
do not establish equilibrium play or performance against arbitrary opponents.
