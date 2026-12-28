"""Compare the improved Slide model with the original one over 1,000 episodes."""
import gymnasium as gym
import gymnasium_robotics
import numpy as np
from transformers import DecisionTransformerModel

from .data import load_stats
from .evaluate import make_envs, run_episodes, summarize

MODELS = {
    "Original": "models/FetchSlide_expert/epoch_100",
    "Improved": "models/FetchSlide_improved/epoch_211",
}
BATCH = 100
STEPS = 50
FIRST_SEEDS = [*range(1000, 1500, BATCH), *range(5000, 5500, BATCH)]


def main():
    gym.register_envs(gymnasium_robotics)
    envs = make_envs("Slide", BATCH, STEPS)
    print(f"Slide over {len(FIRST_SEEDS) * BATCH} episodes")
    for name, folder in MODELS.items():
        stats, model = load_stats(folder), DecisionTransformerModel.from_pretrained(folder).eval()
        result = summarize(np.concatenate([
            run_episodes(model, stats, envs, STEPS, "cpu", seed) for seed in FIRST_SEEDS
        ]))
        print(
            f"{name}: at the goal on the last step {result['held_50']:.1%}, "
            f"at any point {result['reached_50']:.1%}"
        )


if __name__ == "__main__":
    main()
