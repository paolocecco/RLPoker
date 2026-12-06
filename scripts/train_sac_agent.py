# Train a local discrete SAC model against one of the existing poker opponents.

import argparse  # Read simple settings from the command line.
import csv  # Save readable training progress for later inspection.
from pathlib import Path  # Create output folders when needed.
import random  # Seed the existing opponent functions.

import numpy as np  # Create a repeatable generator for training actions.
import torch  # Limit CPU threads for these small neural networks.

from agents.sac_agent import SACAgent  # Import the commented discrete SAC implementation.
from training.sac_helpers import OPPONENTS, REPRESENTATIONS, evaluate_agent, make_environment, play_hand  # Reuse the poker loop.


def main():  # Run this script's training experiment.
    parser = argparse.ArgumentParser(description="Train discrete SAC locally.")  # Create the command-line parser.
    parser.add_argument("--episodes", type=int, default=20000)  # Choose how many poker hands to train on.
    parser.add_argument("--opponent", choices=OPPONENTS, default="improved_random")  # Choose a fixed existing opponent.
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="full")  # Choose the observation layout.
    parser.add_argument("--seed", type=int, default=42)  # Choose a repeatable training seed.
    parser.add_argument("--hidden-size", type=int, default=128)  # Choose the hidden-layer width.
    parser.add_argument("--batch-size", type=int, default=128)  # Choose the replay minibatch size.
    parser.add_argument("--buffer-size", type=int, default=100000)  # Choose the replay memory limit.
    parser.add_argument("--warmup-steps", type=int, default=1000)  # Choose the number of initial random decisions.
    parser.add_argument("--log-every", type=int, default=100)  # Choose how often to print training progress.
    parser.add_argument("--eval-every", type=int, default=1000)  # Use zero to disable intermediate evaluations.
    parser.add_argument("--eval-hands", type=int, default=1000)  # Choose the size of each held-out evaluation.
    parser.add_argument("--checkpoint", default="checkpoints/sac_agent.pt")  # Choose where to save the trained weights.
    parser.add_argument("--log-file", default="experiments/outputs/sac_training.csv")  # Choose the progress CSV path.
    args = parser.parse_args()  # Read the requested settings or their defaults.
    if args.episodes < 1 or args.log_every < 1 or args.eval_hands < 2:  # Validate the run and reporting lengths.
        parser.error("episodes/log-every must be positive and eval-hands must be at least two")  # Explain invalid lengths.
    if args.warmup_steps < 0 or args.eval_every < 0:  # Keep optional intervals nonnegative.
        parser.error("warmup-steps and eval-every must be nonnegative")  # Explain an invalid interval.
    random.seed(args.seed)  # Reproduce the existing opponents' random choices.
    np.random.seed(args.seed)  # Reproduce any global NumPy randomness used by libraries.
    torch.set_num_threads(1)  # Avoid extra CPU-thread overhead for small fully connected networks.
    rng = np.random.default_rng(args.seed)  # Separate game action sampling from replay minibatch sampling.
    env = make_environment(args.representation, args.seed)  # Build the existing requested poker environment.
    agent = SACAgent(  # Match the SAC model to that environment without hard-coding 164 inputs.
        observation_size=env.state_shape[0][0],  # Read 164, 131, or 72 directly from the environment.
        num_actions=env.num_actions,  # Read the four-action output size.
        hidden_size=args.hidden_size,  # Apply the requested network width.
        batch_size=args.batch_size,  # Apply the requested replay minibatch size.
        buffer_size=args.buffer_size,  # Apply the requested replay capacity.
        seed=args.seed,  # Initialise repeatable weights and replay sampling.
        representation=args.representation,  # Save the feature-layout name with the model.
    )  # Finish creating the learner.
    opponent = OPPONENTS[args.opponent]  # Reuse the selected existing opponent without changing its code.
    initial = evaluate_agent(agent, args.eval_hands, args.opponent, args.seed + 10000)  # Measure the untrained actor.
    print("Before training:", initial, flush=True)  # Show a baseline for the later evaluations.
    log_path = Path(args.log_file)  # Prepare the output CSV path.
    log_path.parent.mkdir(parents=True, exist_ok=True)  # Create the log folder if it does not exist.
    fields = ["episode", "decisions", "updates", "recent_bb_per_100", "overall_bb_per_100", "critic_loss", "actor_loss", "alpha", "entropy", "evaluation_bb_per_100"]  # Name each CSV column.
    total_profit = 0.0  # Track all training-hand payoffs.
    recent_profit = 0.0  # Track payoffs since the most recent progress row.
    recent_hands = 0  # Count hands in the current progress interval.
    metrics = {}  # Keep the most recent actor and critic diagnostics.
    with log_path.open("w", newline="") as log_file:  # Start a new CSV for this fresh training run.
        writer = csv.DictWriter(log_file, fieldnames=fields)  # Write rows by column name instead of column position.
        writer.writeheader()  # Label the file for people and plotting tools.
        writer.writerow({"episode": 0, "evaluation_bb_per_100": initial["bb_per_100"]})  # Record initial evaluation.
        log_file.flush()  # Make the initial row visible immediately.
        try:  # Save the current model even if the user interrupts training.
            for episode in range(1, args.episodes + 1):  # Count completed training hands starting from one.
                seat = (episode - 1) % 2  # Alternate the learner's player ID.
                payoff, latest = play_hand(env, agent, opponent, seat, True, args.warmup_steps, rng=rng)  # Play and learn.
                total_profit += payoff  # Add the current hand to total training profit.
                recent_profit += payoff  # Add it to the current progress interval.
                recent_hands += 1  # Record one more completed hand in that interval.
                if latest is not None:  # A hand may finish before any learning update is possible.
                    metrics = latest  # Keep the most recent available learning diagnostics.
                evaluation = ""  # Leave the evaluation cell empty unless an evaluation runs now.
                if episode == args.episodes or (args.eval_every > 0 and episode % args.eval_every == 0):  # Evaluate periodically and at the end.
                    result = evaluate_agent(agent, args.eval_hands, args.opponent, args.seed + 10000)  # Use separate evaluation randomness.
                    evaluation = result["bb_per_100"]  # Add the held-out return to the progress row.
                    print("Evaluation:", result, flush=True)  # Show uncertainty alongside the estimated return.
                    agent.save(args.checkpoint)  # Keep a local checkpoint at each evaluation.
                if episode % args.log_every == 0 or evaluation != "":  # Print regular progress and every evaluation.
                    recent_rate = recent_profit / recent_hands * 100.0  # Divide by the actual number of completed hands.
                    row = {  # Collect the progress values using the CSV's column names.
                        "episode": episode,  # Record the number of completed training hands.
                        "decisions": agent.environment_steps,  # Record the number of stored SAC decisions.
                        "updates": agent.updates,  # Record the number of completed gradient updates.
                        "recent_bb_per_100": recent_rate,  # Record recent training profit per 100 hands.
                        "overall_bb_per_100": total_profit / episode * 100.0,  # Record the overall training rate.
                        "evaluation_bb_per_100": evaluation,  # Record an optional frozen-policy evaluation.
                    }  # Finish the progress fields that are independent of a minibatch.
                    row.update(metrics)  # Add the latest losses, temperature, and entropy when available.
                    writer.writerow(row)  # Append this readable progress record.
                    log_file.flush()  # Preserve progress if the run is stopped later.
                    print(f"Hand {episode}: {recent_rate:.2f} recent BB/100; {agent.updates} updates", flush=True)  # Show concise progress.
                    recent_profit = 0.0  # Start a fresh payoff interval after reporting.
                    recent_hands = 0  # Start a fresh hand counter after reporting.
        except KeyboardInterrupt:  # Handle an intentional Ctrl+C during a long run.
            print("Training stopped; saving the current model.", flush=True)  # Explain the graceful stop.
        finally:  # Save on successful completion, interruption, or a later runtime error.
            agent.save(args.checkpoint)  # Preserve the current local weights and optimiser state.
    print("Saved checkpoint:", args.checkpoint, flush=True)  # Show where the model can be loaded.
    print("Saved training log:", args.log_file, flush=True)  # Show where the learning progress was recorded.


if __name__ == "__main__":  # Run training only when this file is executed as a script.
    main()  # Start the requested local training experiment.
