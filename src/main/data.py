"""Loading, mixing and sampling the offline Fetch trajectories."""
import json
import os
import pickle

import numpy as np
import torch

TASKS = ("Reach", "Push", "Pick", "Slide")
REWARD_SCALE = 50.0
CONTEXT_LENGTH = 4
MAX_TIMESTEP = 48
PAD_ACTION = -10.0
# Inputs that barely vary in the training data (such as the height of the goal
# on a table) are zeroed. Dividing by their tiny std would turn a sub-millimetre
# difference between simulator versions into a huge input.
MIN_STD = 3e-4
BUFFER_KEYS = {"observations": "o", "achieved_goal": "ag", "goal": "g", "actions": "u"}


class _ArrayUnpickler(pickle.Unpickler):
    """Unpickles numpy arrays and nothing else, since the data is third party."""

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Refusing to load {module}.{name}")
        return super().find_class(module, name)


def load_buffer(source):
    """Load a WGCSL buffer (path or open file) as observations, goals and actions."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as file:
            return load_buffer(file)
    raw = _ArrayUnpickler(source).load()
    # Look the arrays up by name: their order differs between copies of the data.
    return {name: np.asarray(raw[key], dtype=np.float32) for name, key in BUFFER_KEYS.items()}


def save_buffer(buffer, path):
    """Save a buffer in the format that load_buffer reads."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump({key: buffer[name] for name, key in BUFFER_KEYS.items()}, file, protocol=4)


def mixing_order(n_random, n_expert, p_random, rng):
    """Draw from each source in turn until one runs out.

    Returns a list of (is_random, index). This matches the 2023 runs, which used
    datasets.interleave_datasets(..., stopping_strategy="first_exhausted").
    """
    picks = rng.random(n_random + n_expert) < p_random
    random_index = np.cumsum(picks) - 1
    expert_index = np.cumsum(~picks) - 1
    done = (random_index == n_random - 1) | (expert_index == n_expert - 1)
    end = int(np.argmax(done)) + 1
    return picks[:end], np.where(picks, random_index, expert_index)[:end]


def load_dataset(dataset_dir, task, p_random, seed=0, scaling=None):
    """Build states, actions and returns-to-go for one task and data mix.

    States are scaled by their own mean and std, or by those in scaling (the
    stats of another model) if given.
    """
    parts = {}
    for kind, share in (("random", p_random), ("expert", 1.0 - p_random)):
        if share > 0:
            parts[kind] = load_buffer(
                os.path.join(dataset_dir, kind, f"Fetch{task}", "buffer.pkl")
            )

    if len(parts) == 1:
        data = next(iter(parts.values()))
    else:
        rng = np.random.default_rng(seed)
        picks, index = mixing_order(
            len(parts["random"]["actions"]), len(parts["expert"]["actions"]), p_random, rng
        )
        data = {}
        for name in parts["random"]:
            expert, random = parts["expert"][name], parts["random"][name]
            mixed = np.empty((len(picks), *expert.shape[1:]), dtype=np.float32)
            mixed[picks] = random[index[picks]]
            mixed[~picks] = expert[index[~picks]]
            data[name] = mixed

    # There is one more observation than there are actions; drop the last one.
    steps = data["actions"].shape[1]
    achieved, goal = data["achieved_goal"][:, :steps], data["goal"][:, :steps]
    states = np.concatenate([data["observations"][:, :steps], achieved, goal], axis=2)
    rewards = -np.linalg.norm(achieved.astype(np.float64) - goal, axis=2)
    returns_to_go = np.cumsum(rewards[:, ::-1], axis=1)[:, ::-1]

    flat = states.reshape(-1, states.shape[2]).astype(np.float64)
    stats = {
        "task": task,
        "p_random": p_random,
        "n_trajectories": len(states),
        "state_mean": flat.mean(axis=0).tolist(),
        "state_std": flat.std(axis=0).tolist(),
        "target_return": float(returns_to_go[:, 0].mean()),
    }
    if scaling:
        stats.update({key: scaling[key] for key in ("state_mean", "state_std")})
    return {
        "states": normalize(states, stats).astype(np.float32),
        "actions": data["actions"],
        "returns_to_go": (returns_to_go / REWARD_SCALE).astype(np.float32),
    }, stats


def normalize(states, stats):
    mean, std = np.array(stats["state_mean"]), np.array(stats["state_std"])
    varies = std >= MIN_STD
    return np.where(varies, (states - mean) / np.where(varies, std, 1.0), 0.0)


def goal_distances(buffer):
    """Distance to the goal after every action, [trajectory, step]."""
    steps = buffer["actions"].shape[1]
    achieved = buffer["achieved_goal"][:, 1:steps + 1].astype(np.float64)
    return np.linalg.norm(achieved - buffer["goal"][:, :1], axis=2)


def save_stats(stats, folder):
    with open(os.path.join(folder, "stats.json"), "w") as file:
        json.dump(stats, file, indent=2)


def load_stats(folder):
    with open(os.path.join(folder, "stats.json")) as file:
        return json.load(file)


class BatchSampler:
    """Samples left-padded windows of trajectories, entirely on the training device."""

    def __init__(self, data, device, seed=0):
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.data = {name: torch.from_numpy(x.copy()).to(device) for name, x in data.items()}
        self.n_trajectories, self.n_steps = data["actions"].shape[:2]

    def sample(self, batch_size):
        def randint(high):
            return torch.randint(
                high, (batch_size, 1), device=self.device, generator=self.generator
            )

        trajectory, start = randint(self.n_trajectories), randint(self.n_steps)
        # Windows that run past the end of an episode are padded on the left.
        length = torch.clamp(self.n_steps - start, max=CONTEXT_LENGTH)
        offset = torch.arange(CONTEXT_LENGTH, device=self.device) - (CONTEXT_LENGTH - length)
        mask = offset >= 0
        timesteps = (start + offset).clamp(min=0) * mask

        def window(name, pad):
            values = self.data[name][trajectory, timesteps]
            keep = mask if values.dim() == 2 else mask.unsqueeze(-1)
            return torch.where(keep, values, torch.full_like(values, pad))

        return {
            "states": window("states", 0.0),
            "actions": window("actions", PAD_ACTION),
            "returns_to_go": window("returns_to_go", 0.0).unsqueeze(-1),
            "timesteps": timesteps,
            "attention_mask": mask.long(),
        }
