# Decision Transformers for Robotic Control 

A project for AI-535 Deep Learning, Spring 2023, Oregon State University.
Ali Martz, Nathan Funckes, Aidan Beery

# Setup

These steps are for Windows with an NVIDIA GPU. Run everything from the root of this repo, in an Anaconda Prompt.

```
conda create -n fetch-dt python=3.13 -y
conda activate fetch-dt
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

The last command should print `True`. If it doesn't, pick a different CUDA version on the [PyTorch install page](https://pytorch.org/get-started/locally/).

# Data

We use the offline Fetch data from [WGCSL](https://github.com/YangRui2015/AWGCSL). Download the `offline_data` folder from [Google Drive](https://drive.google.com/drive/folders/1SIo3qFmMndz2DAnUpnCozP8CpG420ANb), which arrives as several zips, and leave them zipped. Then point this command at the folder they are in:

```
python -m src.main.prepare_data C:\path\to\Downloads
```

It copies the seven buffers we need (about 3.4 GB) into `dataset/` and checks that they match the data used in 2023. The random Reach data from 2023 (about 40,000 trajectories) isn't in this download, which has only 2,000, so Reach is trained on expert data only.

# Training

```
python -m src.main.app
```

This trains ten models into `runs/`: Reach on expert data, and Push, Pick and Slide on expert, 90% random / 10% expert, and random data. If you stop it, run it again and it skips the models that are already finished. To train just one:

```
python -m src.main.app --task Push --mix expert
```

# Trained models

The ten trained models are in `models/`, about 3 MB each, so you can evaluate them without the data or any training:

```
python -m src.main.evaluate --runs-dir models
```

Success rates over 100 episodes of 50 steps:

| Task | Expert | 90% random / 10% expert | Random |
|---|---|---|---|
| Reach | 100% | not trained | not trained |
| Push | 95% | 23% | 9% |
| Pick and place | 100% | 34% | 8% |
| Slide | 3% | 0% | 0% |

Each model's folder has its weights in `epoch_100/` and its loss history in `metrics.json`. `models/results.json` has the full results, and the command above overwrites it. These models were trained in 2026 with the code in this repo. They are not the ones from the 2023 class report.

# Evaluation

```
python -m src.main.evaluate --clips 3
```

This runs every saved checkpoint for 100 episodes in the simulator, prints the success rates of the final models, and writes all of them to `runs/results.json`. `--clips 3` also saves a video of three episodes in each model's folder.

An episode succeeds if it gets within 5 cm of the goal at any point. The number in brackets is the share still there on the last step.

`server_inference.py` is the original 2023 evaluation script. It doesn't work with models trained by this version.
