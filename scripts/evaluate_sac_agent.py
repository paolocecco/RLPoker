# Load a local SAC checkpoint and evaluate it without changing its weights.

import argparse  # Read the checkpoint and evaluation settings from the command line.
import json  # Print and optionally save the evaluation report in a readable format.
from pathlib import Path  # Handle an optional report file path.

import torch  # Configure CPU execution for the small neural networks.

from agents.sac_agent import load_sac  # Rebuild the saved model with its recorded input size.
from training.sac_helpers import OPPONENTS, evaluate_agent  # Reuse the same evaluation and opponent interfaces.


def main():  # Run this script's frozen-policy evaluation.
    parser = argparse.ArgumentParser(description="Evaluate a saved discrete SAC model.")  # Create the argument parser.
    parser.add_argument("--checkpoint", default="checkpoints/sac_agent.pt")  # Select the checkpoint to read.
    parser.add_argument("--hands", type=int, default=10000)  # Select how many fresh hands to evaluate.
    parser.add_argument("--opponent", choices=OPPONENTS, default="improved_random")  # Select an existing baseline.
    parser.add_argument("--seed", type=int, default=20042)  # Use a different default seed from training evaluations.
    parser.add_argument("--deterministic", action="store_true")  # Optionally choose the most probable legal action.
    parser.add_argument("--output", type=Path)  # Optionally save the JSON report to a file.
    args = parser.parse_args()  # Read the requested settings.
    if args.hands < 2:  # Ensure evaluation can estimate sampling uncertainty.
        parser.error("hands must be at least two")  # Explain an invalid hand count.
    torch.set_num_threads(1)  # Avoid CPU-thread overhead for these small networks.
    agent = load_sac(args.checkpoint)  # Load weights and the saved observation-layout name.
    result = evaluate_agent(agent, args.hands, args.opponent, args.seed, args.deterministic)  # Run without learning updates.
    report = json.dumps(result, indent=2)  # Make the report easy to inspect.
    print(report)  # Display BB/100 and its approximate confidence interval.
    if args.output is not None:  # Save a report only when the caller requests one.
        args.output.parent.mkdir(parents=True, exist_ok=True)  # Create the report folder if necessary.
        args.output.write_text(report + "\n")  # Write a local JSON file with a final newline.


if __name__ == "__main__":  # Run evaluation only when this file is executed directly.
    main()  # Start the requested checkpoint evaluation.
