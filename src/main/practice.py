"""Let a model practice in the simulator and add its successful runs to a dataset."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from transformers import DecisionTransformerModel

from .data import TASKS, load_buffer, load_stats, save_buffer
from .evaluate import GOAL_RADIUS, flatten, make_envs, next_actions

STEPS = 49  # As in the expert data: 50 observations and 49 actions.
BATCH = 100
SEEDS_PER_JOB = 100_000


def collect(folder, task, noise, first_seed, episodes):
    """Run a model with noise on its actions. Returns the runs that end at the goal."""
    torch.set_num_threads(1)
    gym.register_envs(gymnasium_robotics)
    stats, model = load_stats(folder), DecisionTransformerModel.from_pretrained(folder).eval()
    envs = make_envs(task, BATCH, STEPS)
    rng = np.random.default_rng(first_seed)
    kept = []
    for seed in range(first_seed, first_seed + episodes, BATCH):
        states = [np.stack([flatten(env.reset(seed=seed + i)[0]) for i, env in enumerate(envs)])]
        targets, actions = [np.full(BATCH, stats["target_return"])], []
        for _ in range(STEPS):
            action = next_actions(model, stats, states, actions, targets, "cpu")
            action = np.clip(action + rng.normal(0, noise, action.shape), -1, 1)
            actions.append(action.astype(np.float32))
            results = [env.step(a) for env, a in zip(envs, actions[-1])]
            states.append(np.stack([flatten(r[0]) for r in results]))
            distance = -np.array([r[1] for r in results])
            targets.append(targets[-1] + distance)
        runs, moves = np.stack(states, axis=1), np.stack(actions, axis=1)
        start = np.linalg.norm(runs[:, 0, -6:-3] - runs[:, 0, -3:], axis=1)
        # A run that starts at the goal teaches nothing about getting there.
        keep = (distance <= GOAL_RADIUS) & (start > GOAL_RADIUS)
        kept.append((runs[keep].astype(np.float32), moves[keep]))

    runs, moves = (np.concatenate(x) for x in zip(*kept))
    return {
        "observations": runs[..., :-6],
        "achieved_goal": runs[..., -6:-3],
        "goal": runs[:, :STEPS, -3:],
        "actions": moves,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Checkpoint folder of the model that practices")
    parser.add_argument("--task", choices=TASKS, default="Slide")
    parser.add_argument("--dataset-dir", required=True, help="Dataset to add the runs to")
    parser.add_argument("--output-dir", required=True, help="Where to save the larger dataset")
    parser.add_argument("--seed", type=int, required=True, help="First seed; use a new million each time")
    parser.add_argument("--jobs", type=int, default=6, help="Half of the jobs add noise")
    parser.add_argument("--episodes", type=int, default=6700, help="Episodes per job")
    parser.add_argument("--noise", type=float, default=0.1, help="Std of the noise on actions")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count()))
    args = parser.parse_args()
    if args.seed < 1_000_000:
        parser.error("--seed must be at least 1000000, to stay clear of the evaluation seeds")
    if args.episodes % BATCH or args.episodes > SEEDS_PER_JOB:
        parser.error(f"--episodes must be a multiple of {BATCH}, up to {SEEDS_PER_JOB}")

    path = os.path.join("expert", f"Fetch{args.task}", "buffer.pkl")
    parts = [load_buffer(os.path.join(args.dataset_dir, path))]
    before = len(parts[0]["actions"])
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(
                collect, args.model, args.task, args.noise * (i % 2),
                args.seed + i * SEEDS_PER_JOB, args.episodes,
            )
            for i in range(args.jobs)
        ]
        parts += [job.result() for job in jobs]

    buffer = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    save_buffer(buffer, os.path.join(args.output_dir, path))
    total = len(buffer["actions"])
    print(
        f"{total - before} of {args.jobs * args.episodes} practice runs ended at the goal, "
        f"{total} trajectories in total"
    )


if __name__ == "__main__":
    main()
