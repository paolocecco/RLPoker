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
scripts/test_script.py         Runs a sample game
requirements.txt               Project dependencies
pyproject.toml                 Packaging configuration
```

## Dependencies

Dependencies are listed in `requirements.txt` and are installed by
`python -m pip install -e .`.

## Train DQN or SAC

Edit `ALGORITHM`, the two opponent lists, and the shared experiment settings in
`scripts/train.py`, then run `python scripts/train.py`. The default trains against
loose equity and evaluates against all seven opponents. Edit `DQN_CONFIG` or
`SAC_CONFIG` to tune one learner. Command-line options override file settings.

```bash
python scripts/train.py --algorithm DQN --name dqn_loose_equity --opponents loose_equity --hands 20000
python scripts/train.py --algorithm SAC --name sac_loose_equity --opponents loose_equity --hands 20000
python scripts/train.py --algorithm SAC --name sac_pool --opponents loose_equity calling_station rule_based --hands 20000
```

Use `--representation full`, `group131` or `group131_fixed` for either learner.
Run `python scripts/train.py --help` for all options. For repeat runs, change
`RUN_TAG` or pass a fresh `--name`. Each `runs/<name>/` contains the learner
settings in `final_results.json`, plots, evaluation scores and checkpoints.
`best.pt` has the highest overall evaluation score and `latest.pt` is the final model.
DQN also logs steps, epsilon, loss and overall BB/hand in `dqn.csv` (override
with `--log`). The main evaluation CSV uses BB/100.

### Test a saved SAC model

```bash
python scripts/evaluate_sac.py --checkpoint runs/sac_loose_equity/best.pt --opponents loose_equity --hands 2000 --output results/sac_test
```

Use an even number of test hands so both seats are tested equally. Results and
plots go into the chosen output folder. BB/100 means big blinds won or lost per
100 hands.
