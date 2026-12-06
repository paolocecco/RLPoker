# Connect SAC's numeric actions to the existing poker environments and opponents.

import random  # Seed and preserve the randomness used by the existing opponents.

import numpy as np  # Sample warmup actions and calculate evaluation statistics.

from agents import poker_agents  # Reuse the repository's existing opponent policies.
from environments.extended_rlcard_env import GROUP_131, GROUP_131_FIXED  # Reuse the existing observation variants.
from environments.rlcard_env import create_environment  # Create the existing RLCard poker environment.


REPRESENTATIONS = ["full", "group131", "group131_fixed", "standard"]  # Name the supported observation layouts.
OPPONENTS = {  # Offer existing opponents that do not use the dummy-card hand evaluator.
    "random": poker_agents.random_agent,  # Choose uniformly from all legal actions.
    "improved_random": poker_agents.improved_random_agent,  # Avoid folding when checking is available.
    "calling_station": poker_agents.calling_station_agent,  # Prefer checking and calling.
    "rule_based": poker_agents.rule_based_agent,  # Use RLCard's original rule-based opponent.
    "improved_rule_based": poker_agents.improved_rule_based_agent,  # Add the check-instead-of-fold safeguard.
    "loose_equity": poker_agents.loose_equity_agent,  # Use the existing loose simulation-based opponent.
    "tight_equity": poker_agents.tight_equity_agent,  # Use the existing tight simulation-based opponent.
}  # Finish the opponent lookup table.


def make_environment(representation="full", seed=42):  # Build the requested existing observation variant.
    if representation == "standard":  # Select RLCard's original 72-feature environment.
        return create_environment(game="limit-holdem", seed=seed)  # Keep the standard game configuration.
    if representation == "group131":  # Select the group's original 131-feature comparison variant.
        return create_environment(seed=seed, config=GROUP_131)  # Preserve that variant's original raise counts.
    if representation == "group131_fixed":  # Select the corrected 131-feature comparison variant.
        return create_environment(seed=seed, config=GROUP_131_FIXED)  # Use the environment's own action record.
    if representation == "full":  # Select the default extended observation.
        return create_environment(seed=seed)  # Supply all 164 features without changing the environment.
    raise ValueError("Unknown observation representation.")  # Reject misspelled or unsupported variants.


def copy_state(state):  # Keep only the two state entries needed by SAC.
    return {  # Snapshot observations before the environment takes another action.
        "obs": np.array(state["obs"], dtype=np.float32, copy=True),  # Copy the numerical features.
        "legal_actions": dict(state["legal_actions"]),  # Copy the allowed numeric action IDs.
    }  # Avoid keeping references to mutable raw observations and action histories.


def play_hand(  # Play one hand and optionally train the learner after its decisions.
    env, agent, opponent, learner_seat=0, training=False, warmup_steps=1000, deterministic=False, rng=None,  # Control one hand explicitly.
):  # Use explicit arguments to keep training and evaluation behaviour visible.
    if learner_seat not in [0, 1]:  # This environment and runner are for two-player poker.
        raise ValueError("learner_seat must be 0 or 1.")  # Explain an invalid seat choice.
    if rng is None:  # Let callers provide an independent evaluation random generator.
        rng = agent.rng  # Otherwise use the learner's usual random generator.
    if hasattr(opponent, "reset"):  # Equity opponents cache their current cards and estimated equity.
        opponent.reset()  # Start each hand with a fresh opponent cache.
    state, player_id = env.reset()  # Deal a new hand and find who acts first.
    previous_state = None  # There is no learner action waiting for a result yet.
    previous_action = None  # Initialise the matching pending action.
    latest_metrics = None  # Remember the most recent successful update in this hand.
    while not env.is_over():  # Continue until someone folds or the showdown finishes.
        if player_id == learner_seat:  # Only the learner's own turns form SAC decision states.
            if training and previous_state is not None:  # Resolve the learner's preceding action at its next turn.
                agent.remember(previous_state, previous_action, 0.0, state, False)  # Store a zero-reward live transition.
                if agent.environment_steps >= warmup_steps:  # Begin learning once random warmup is complete.
                    latest_metrics = agent.learn()  # Make one replay update if a full minibatch exists.
            if training and agent.environment_steps < warmup_steps:  # Collect varied initial experience first.
                action = int(rng.choice(list(state["legal_actions"])))  # Sample a uniformly random legal action.
            else:  # Use the learned actor after warmup or during evaluation.
                action = agent.choose_action(state, deterministic=deterministic, rng=rng)  # Choose a masked action ID.
            previous_state = copy_state(state)  # Freeze this decision's features before advancing the game.
            previous_action = action  # Remember which learner action needs the next reward and state.
            state, player_id = env.step(action)  # Apply the numeric SAC action using RLCard's normal interface.
        else:  # Let the fixed opponent act without recording its observation as a learner state.
            action = opponent(state)  # Obtain the string action used by the existing opponent functions.
            if action not in state["raw_legal_actions"]:  # Catch an invalid opponent action explicitly.
                raise ValueError("The opponent returned an illegal action.")  # Explain a broken opponent policy.
            state, player_id = env.step(action, raw_action=True)  # Apply that string action and continue.
    payoff = float(env.get_payoffs()[learner_seat])  # Read net profit, already expressed in big blinds.
    if training and previous_state is not None:  # Train the last learner action if it had a chance to act.
        agent.remember(previous_state, previous_action, payoff, None, True)  # Store the real terminal payoff once.
        if agent.environment_steps >= warmup_steps:  # Respect the same warmup rule at the end of a hand.
            latest_metrics = agent.learn()  # Propagate the final outcome through a replay update.
    return payoff, latest_metrics  # Return profit and optional learning diagnostics to the caller.


def evaluate_agent(agent, hands=1000, opponent_name="improved_random", seed=10042, deterministic=False):  # Evaluate frozen weights.
    if hands < 2:  # A sample standard deviation needs at least two completed hands.
        raise ValueError("Evaluation needs at least two hands.")  # Explain an invalid evaluation length.
    opponent = OPPONENTS[opponent_name]  # Select the existing opponent policy by its name.
    python_random_state = random.getstate()  # Remember the training opponents' random state.
    numpy_random_state = np.random.get_state()  # Remember NumPy's global random state as well.
    try:  # Restore those states even if an evaluation hand raises an error.
        random.seed(seed)  # Make existing opponent functions reproducible for this evaluation.
        np.random.seed(seed)  # Seed any library code that uses NumPy's global generator.
        rng = np.random.default_rng(seed)  # Keep evaluation action sampling separate from replay sampling.
        env = make_environment(agent.representation, seed)  # Recreate the model's saved feature layout.
        payoffs = []  # Collect one learner payoff for each completed hand.
        for hand in range(hands):  # Run the requested number of evaluation hands.
            seat = hand % 2  # Alternate the learner's player ID across the two seats.
            payoff, _ = play_hand(env, agent, opponent, seat, deterministic=deterministic, rng=rng)  # Play without learning.
            payoffs.append(payoff)  # Keep the result even when the opponent folds before the learner acts.
    finally:  # Return normal training randomness to exactly where it was before evaluation.
        random.setstate(python_random_state)  # Restore the existing opponents' random generator.
        np.random.set_state(numpy_random_state)  # Restore NumPy's global random generator.
    mean = float(np.mean(payoffs) * 100.0)  # Convert average big blinds per hand into BB per 100 hands.
    standard_error = float(np.std(payoffs, ddof=1) / np.sqrt(hands) * 100.0)  # Estimate sampling uncertainty.
    return {  # Return simple values that can be printed or saved as JSON.
        "hands": hands,  # Record how many fresh hands were evaluated.
        "opponent": opponent_name,  # Record which baseline was tested.
        "representation": agent.representation,  # Record which observation layout was used.
        "seed": seed,  # Record the evaluation seed for repeatability.
        "deterministic": deterministic,  # Record whether action sampling was disabled.
        "bb_per_100": mean,  # Report the correctly scaled net profit rate.
        "ci95_low": mean - 1.96 * standard_error,  # Give the lower approximate normal 95-percent bound.
        "ci95_high": mean + 1.96 * standard_error,  # Give the upper approximate normal 95-percent bound.
    }  # Finish the evaluation report without changing weights, replay, or the agent's generator.
