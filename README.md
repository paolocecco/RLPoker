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

## Baseline tournament

```zsh
python scripts/baseline_tournament.py --hands-per-seat 1000 --seed 42
```

The seven fixed opponents play 21 pairings, with both seat orders for each
pair. The script writes `standings.csv` (ranked by average profit per hand)
and `matchups.csv` (one row per opponent in each pairing) to
`results/baseline_tournament/`. Use `--output-dir` to save a run elsewhere.

Profit and pot size are measured in big blinds. Pot size is the total
committed at the end of the hand, including blinds and any unmatched bet.
Showdown frequency is the share of hands that end without a fold. VPIP is
the share in which the player calls or raises preflop. Forced blinds and
checks do not count toward VPIP. Action frequencies are shares of decisions.

## Project layout

```text
src/environments/rlcard_env.py  Creates the RLCard environment
scripts/test_script.py         Runs a sample game
requirements.txt               Project dependencies
pyproject.toml                 Packaging configuration
```

## Dependencies

Dependencies are listed in `requirements.txt` and are installed by
`python -m pip install -e .`.
