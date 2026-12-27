"""Pull the seven Fetch buffers out of the WGCSL Google Drive zips."""
import argparse
import glob
import os
import shutil
import zipfile

import numpy as np

from .data import load_buffer

# Average return of each dataset used in the 2023 runs.
RETURNS_2023 = {
    ("expert", "Reach"): -2.029989355941465,
    ("expert", "Push"): -3.8630065284043273,
    ("expert", "Pick"): -7.915132197510427,
    ("expert", "Slide"): -20.37208572901309,
    ("random", "Push"): -8.586089636844338,
    ("random", "Pick"): -11.763010237967496,
    ("random", "Slide"): -22.685298620755212,
}


def average_return(buffer):
    steps = buffer["actions"].shape[1]
    distance = buffer["achieved_goal"][:, :steps].astype(np.float64) - buffer["goal"][:, :steps]
    return float(-np.linalg.norm(distance, axis=2).sum(axis=1).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_dir", help="Folder that holds the offline_data-*.zip files")
    parser.add_argument("--dataset-dir", default="dataset")
    args = parser.parse_args()

    members = {}
    for path in sorted(glob.glob(os.path.join(args.zip_dir, "offline_data-*.zip"))):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                members.setdefault(name, path)

    missing = []
    for kind, task in RETURNS_2023:
        folder = "" if task == "Reach" else "hard_tasks_2e6/"
        name = f"offline_data/{folder}{kind}/Fetch{task}/buffer.pkl"
        target = os.path.join(args.dataset_dir, kind, f"Fetch{task}", "buffer.pkl")
        if not os.path.exists(target):
            if name not in members:
                missing.append(name)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zipfile.ZipFile(members[name]) as archive, archive.open(name) as source:
                with open(target + ".part", "wb") as file:
                    shutil.copyfileobj(source, file, 1 << 20)
            os.replace(target + ".part", target)

        buffer = load_buffer(target)
        same = np.isclose(average_return(buffer), RETURNS_2023[kind, task], rtol=1e-6, atol=0)
        note = "same data as 2023" if same else "differs from the 2023 data"
        print(f"{kind:6} {task:5} {len(buffer['actions']):6} trajectories, {note}")

    if missing:
        raise SystemExit("Not found in any zip:\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    main()
