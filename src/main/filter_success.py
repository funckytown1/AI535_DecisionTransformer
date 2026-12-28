"""Keep only the expert trajectories that reach the goal."""
import argparse
import os

from .data import TASKS, goal_distances, load_buffer, save_buffer
from .evaluate import GOAL_RADIUS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="Slide")
    parser.add_argument(
        "--at", choices=("any", "end"), default="end",
        help="Keep runs that are at the goal at any point, or on the last step",
    )
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    path = os.path.join("expert", f"Fetch{args.task}", "buffer.pkl")
    buffer = load_buffer(os.path.join(args.dataset_dir, path))
    close = goal_distances(buffer) <= GOAL_RADIUS
    keep = close.any(axis=1) if args.at == "any" else close[:, -1]
    save_buffer({name: x[keep] for name, x in buffer.items()}, os.path.join(args.output_dir, path))
    print(f"Kept {keep.sum()} of {len(keep)} trajectories")


if __name__ == "__main__":
    main()
