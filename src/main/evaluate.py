"""Measure success rates of trained models in the Fetch simulator."""
import argparse
import glob
import json
import os

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from transformers import DecisionTransformerModel

from .data import CONTEXT_LENGTH, MAX_TIMESTEP, PAD_ACTION, REWARD_SCALE, load_stats, normalize

GOAL_RADIUS = 0.05  # metres
ENV_NAMES = {
    "Reach": "FetchReachDense-v4",
    "Push": "FetchPushDense-v4",
    "Pick": "FetchPickAndPlaceDense-v4",
    "Slide": "FetchSlideDense-v4",
}


def flatten(obs):
    return np.concatenate([obs["observation"], obs["achieved_goal"], obs["desired_goal"]])


@torch.no_grad()
def next_actions(model, stats, states, actions, targets, device):
    """Predict the next action for every episode from its recent history.

    The history length, padding and return scale must match training.
    """
    step = len(states) - 1
    length = min(CONTEXT_LENGTH, step + 1)
    padding = CONTEXT_LENGTH - length
    n = len(states[0])

    def window(history, pad):
        recent = np.stack(history[-length:], axis=1)
        blank = np.full((n, padding, recent.shape[2]), pad)
        return torch.tensor(np.concatenate([blank, recent], axis=1)).float().to(device)

    times = np.minimum(np.arange(step + 1 - length, step + 1), MAX_TIMESTEP)
    times = np.concatenate([np.zeros(padding, dtype=np.int64), times])
    mask = np.concatenate([np.zeros(padding, dtype=np.int64), np.ones(length, dtype=np.int64)])
    return model(
        states=window([normalize(s, stats) for s in states[-length:]], 0.0),
        # The current action is not known yet; the model never looks at it.
        actions=window([*actions[-length:], np.zeros((n, model.config.act_dim))], PAD_ACTION),
        rewards=None,
        returns_to_go=window([t[:, None] / REWARD_SCALE for t in targets[-length:]], 0.0),
        timesteps=torch.tensor(times).repeat(n, 1).to(device),
        attention_mask=torch.tensor(mask).repeat(n, 1).to(device),
        return_dict=False,
    )[1][:, -1].cpu().numpy()


def run_episodes(model, stats, envs, steps, device, seed=0, frames=None):
    """Run one episode per environment. Returns distance to goal, [episode, step]."""
    states = [np.stack([flatten(env.reset(seed=seed + i)[0]) for i, env in enumerate(envs)])]
    targets = [np.full(len(envs), stats["target_return"])]
    actions, distances = [], []
    for _ in range(steps):
        if frames is not None:
            frames.append([env.render() for env in envs])
        actions.append(next_actions(model, stats, states, actions, targets, device))
        results = [env.step(a) for env, a in zip(envs, actions[-1])]
        states.append(np.stack([flatten(r[0]) for r in results]))
        rewards = np.array([r[1] for r in results])  # Minus the distance to the goal.
        targets.append(targets[-1] - rewards)
        distances.append(-rewards)
    return np.stack(distances, axis=1)


def summarize(distances):
    """Success at any point, and at the final step, after 50 and 100 steps."""
    close = distances <= GOAL_RADIUS
    summary = {}
    for steps in (50, 100):
        if close.shape[1] >= steps:
            summary[f"reached_{steps}"] = float(close[:, :steps].any(axis=1).mean())
            summary[f"held_{steps}"] = float(close[:, steps - 1].mean())
    return summary


def make_envs(task, count, steps, **kwargs):
    # Ending an episode is up to run_episodes, not the environment's time limit.
    return [
        gym.make(ENV_NAMES[task], max_episode_steps=steps + 1, **kwargs) for _ in range(count)
    ]


def save_clip(model, stats, path, args):
    import imageio.v2 as imageio

    frames = []
    envs = make_envs(stats["task"], args.clips, 50, render_mode="rgb_array")
    # Seeds that the success rates did not use.
    run_episodes(model, stats, envs, 50, args.device, seed=args.seed + 10_000, frames=frames)
    for env in envs:
        env.close()
    with imageio.get_writer(path, fps=25) as writer:
        for episode in range(args.clips):
            for frame in frames:
                writer.append_data(frame[episode])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--clips", type=int, default=0, help="Episodes to film for each final model")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.steps < 50:
        parser.error("--steps must be at least 50")

    gym.register_envs(gymnasium_robotics)
    metrics = sorted(glob.glob(os.path.join(args.runs_dir, "*", "metrics.json")))
    if not metrics:
        raise SystemExit(f"No finished runs in {args.runs_dir}")

    results = {}
    print("Success rate of the final model: reached the goal at any point (still there at the end)")
    for run_dir in map(os.path.dirname, metrics):
        name = os.path.basename(run_dir)
        folders = sorted(
            glob.glob(os.path.join(run_dir, "epoch_*")), key=lambda f: int(f.rsplit("_", 1)[1])
        )
        envs = make_envs(load_stats(folders[-1])["task"], args.episodes, args.steps)
        results[name] = {}
        for folder in folders:
            stats = load_stats(folder)
            model = DecisionTransformerModel.from_pretrained(folder).to(args.device).eval()
            distances = run_episodes(model, stats, envs, args.steps, args.device, args.seed)
            results[name][os.path.basename(folder)] = summarize(distances)
        for env in envs:
            env.close()

        final = results[name][os.path.basename(folders[-1])]
        print(f"{name:18}" + "".join(
            f"  {steps} steps: {final[f'reached_{steps}']:4.0%} ({final[f'held_{steps}']:4.0%})"
            for steps in (50, 100) if f"reached_{steps}" in final
        ))
        if args.clips:
            save_clip(model, stats, os.path.join(run_dir, f"{name}.mp4"), args)

        with open(os.path.join(args.runs_dir, "results.json"), "w") as file:
            json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
