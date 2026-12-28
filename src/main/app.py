"""Train Decision Transformers on the Fetch tasks. Trains all ten models by default."""
import argparse
import json
import os
import shutil
import time

import torch
from transformers import DecisionTransformerConfig, DecisionTransformerModel

from .data import MAX_TIMESTEP, TASKS, BatchSampler, load_dataset, load_stats, save_stats

# Share of trajectories that come from the random policy.
MIXES = {"expert": 0.0, "90_10": 0.9, "random": 1.0}
# The random Reach data from 2023 is no longer available in full, so by default
# Reach is only trained on expert data.
DEFAULT_RUNS = [("Reach", "expert")] + [
    (task, mix) for task in ("Push", "Pick", "Slide") for mix in MIXES
]


def add_training_args(parser):
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save-every", type=int, default=10, help="Epochs between checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-from", help="Checkpoint folder of a model to train further")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def make_optimizer(model, total_steps):
    # As in the HuggingFace Trainer: no weight decay on biases and layer norms.
    decay = [p for p in model.parameters() if p.dim() > 1]
    no_decay = [p for p in model.parameters() if p.dim() <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0.0}],
        lr=1e-4,
    )
    warmup = max(1, int(0.1 * total_steps))

    def scale(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def train(task, mix, args):
    """Train one model. Returns False if it was already finished."""
    run_dir = os.path.join(args.output_dir, f"Fetch{task}_{mix}")
    metrics_path = os.path.join(run_dir, "metrics.json")
    if os.path.exists(metrics_path):
        print(f"{run_dir} is already trained, skipping. Delete the folder to train it again.")
        return False
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)  # Left over from an interrupted run.

    torch.manual_seed(args.seed)
    # A model that is trained further needs its inputs scaled the way it learned them.
    scaling = load_stats(args.start_from) if args.start_from else None
    data, stats = load_dataset(args.dataset_dir, task, MIXES[mix], args.seed, scaling)
    stats.update(mix=mix, seed=args.seed)
    if args.start_from:
        stats["started_from"] = args.start_from
    sampler = BatchSampler(data, args.device, args.seed)

    if args.start_from:
        model = DecisionTransformerModel.from_pretrained(args.start_from)
    else:
        model = DecisionTransformerModel(DecisionTransformerConfig(
            state_dim=data["states"].shape[2],
            act_dim=data["actions"].shape[2],
            max_ep_len=MAX_TIMESTEP + 1,
            n_layer=3,
            n_head=1,
        ))
    model.to(args.device).train()

    steps_per_epoch = -(-sampler.n_trajectories // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    optimizer, scheduler = make_optimizer(model, total_steps)
    print(
        f"Fetch{task} {mix}: {sampler.n_trajectories} trajectories, "
        f"{total_steps} steps on {args.device}"
    )

    history, started = [], time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = torch.zeros((), device=args.device)
        for _ in range(steps_per_epoch):
            batch = sampler.sample(args.batch_size)
            predicted = model(**batch, rewards=None, return_dict=False)[1]
            real = batch["attention_mask"].bool()
            loss = torch.mean((predicted[real] - batch["actions"][real]) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.detach()

        history.append({"epoch": epoch, "loss": epoch_loss.item() / steps_per_epoch})
        if epoch % args.save_every == 0 or epoch == args.epochs:
            folder = os.path.join(run_dir, f"epoch_{epoch:03d}")
            model.save_pretrained(folder)
            save_stats(stats, folder)
            minutes = (time.time() - started) / 60
            print(f"  epoch {epoch}/{args.epochs}  loss {history[-1]['loss']:.4f}  {minutes:.1f} min")

    with open(metrics_path, "w") as file:
        json.dump({**stats, "seconds": time.time() - started, "history": history}, file, indent=2)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, help="Train only this task")
    parser.add_argument("--mix", choices=list(MIXES), help="Train only on this data mix")
    add_training_args(parser)
    args = parser.parse_args()

    if args.task and args.mix:
        runs = [(args.task, args.mix)]
    else:
        runs = [
            (task, mix)
            for task, mix in DEFAULT_RUNS
            if args.task in (None, task) and args.mix in (None, mix)
        ]
    for task, mix in runs:
        train(task, mix, args)


if __name__ == "__main__":
    main()
