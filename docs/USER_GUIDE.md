# ARIA: user guide

ARIA studies how **model pruning** interacts with **privacy**: it trains a baseline model, prunes it (one-shot, iterative AGP, or lottery ticket), fine-tunes it, and runs membership inference attacks (RMIA) on it along the way. It can also apply defenses such as PPB. ARIA covers tabular, image and audio datasets, in a standard ML setting (one client) and a federated setting (several clients).

ARIA is built on top of [ARMLET](https://sara-bouchenak.github.io/ARMLET/). Every experiment is launched with ARMLET's `armlet` command and configured with [Hydra](https://hydra.cc/docs/intro/). ARIA adds:

- its own config files (`configs/`), which Hydra finds through `hydra_plugins/link_configs_folder.py`;
- the pruning pipeline (`src/pipeline.py`, `src/pruning/`);
- defenses (`src/defense/`);
- a logger that also tracks pruning (`src/utils/logger.py`);
- a plotting script (`src/plotting/plot_results.py`).

---

## 1. Installation

```bash
# 1. Conda environment
conda create -n armlet python=3.13.5
conda activate armlet

# 2. ARMLET, from source, in editable mode
cd ARMLET_DIR
pip install -e .

# 3. ARIA's extra dependencies (NNI 2.6 for pruning, rtdl for the tabular ResNet)
cd ARIA_DIR
pip install nni==2.6 torch-pruning==1.5.2 rtdl_revisiting_models==0.0.2
```

> `requirements.txt` also lists `armlet==0.3.3`. Install ARMLET from source (step 2) rather than from that line.

Throughout this guide, `ARIA_DIR` is the `aria/` folder that contains `configs/`, `src/` and `hydra_plugins/`.

## 2. Before your first run

1. **Activate the environment:** `conda activate armlet`. The `armlet` command only works inside it.
2. **Run every command from `ARIA_DIR`.** ARIA's configs, the `src.*` imports, and the `./outputs/...` checkpoint paths are all relative to this folder.
3. **Point ARIA to the raw datasets.** `configs/experiment/ML/default.yaml` sets:
   ```yaml
   paths:
     data_dir: ../../ARMLET/armlet/datasets   # TO ADJUST
   ```
   Each dataset is read from `<data_dir>/<DatasetName>/raw_data`. You can also override it for a single run with `paths.data_dir=/abs/path/to/datasets`.
4. **GPU:** experiments run on `cuda` by default. To run on CPU, add `exp=cpu` (or `exp.device=cpu`).

## 3. How experiments are organised

An experiment is chosen with `+experiment=ML/<modality>/<dataset>/<experiment_file>`:

| Modality | `<dataset>` folder | Output name (`dataset=...`) |
|---|---|---|
| tabular | `heart`, `kdd`, `purchase` | `Heart`, `KDD`, `Purchase` |
| image | `cifar10`, `celeba`, `fairface` | `CIFAR_10`, `CelebA`, `FairFace` |
| audio | `audiomnist`, `speech_commands`, `voxceleb` | `AudioMNIST`, `Speech_commands`, `VoxCeleb` |

| `<experiment_file>` | What it does |
|---|---|
| `no_pruning` | Trains the baseline (dense) model and saves its checkpoint. **Run this first.** |
| `pruning_oneshot` | Loads the baseline checkpoint, prunes it once, then fine-tunes it. |
| `pruning_iterative` | Iterative pruning (NNI AGP): `total_iteration` × (prune → fine-tune `epochs` epochs). |
| `pruning_lottery_ticket` | Lottery ticket: `total_iteration` × (train → prune → rewind weights). |
| `*_slim` (image only) | The same three strategies with the Slim pruner (BatchNorm-based). |
| `ppb` | One-shot pruning with the PPB defense. |
| `FL_no_pruning` | Federated baseline (5 clients, 5 local epochs). See [section 9](#9-federated-experiments). |
| `FL_fedlth` (image/audio) | Federated lottery ticket (FedLTH). See [section 9](#9-federated-experiments). |

Configs inherit from each other:

```
ML/default.yaml → ML/<modality>/default.yaml → <dataset>/no_pruning.yaml → pruning_oneshot.yaml → pruning_iterative.yaml → pruning_lottery_ticket.yaml
```

To change a setting for one dataset, edit the most specific file. To change it everywhere, edit `ML/default.yaml`.

Main pruning parameters (`configs/method/pruning/default.yaml`, overridden per dataset):

| Key | Meaning |
|---|---|
| `method.pruning.algorithm` | `l1_unstructured`, `l1_structured`, `l2_structured`, `slim` |
| `method.pruning.strategy` | `oneshot`, `agp`, `lottery_ticket` |
| `method.pruning.sparsity` | Final fraction of weights/filters pruned per layer (default `0.5`) |
| `method.pruning.epochs` | Fine-tuning epochs after each pruning step |
| `method.pruning.total_iteration` | Number of pruning steps (`agp` and `lottery_ticket` only) |

Two seeds control randomness:

- `data.seed` controls the data split and shuffling. It is fixed per dataset (e.g. Heart = 707, CIFAR-10 = 505); leave it alone.
- `exp.seed` controls model initialization and training (default `42`). Vary this one to repeat an experiment.

## 4. Run a single experiment

```bash
# Baseline (no pruning)
armlet +experiment=ML/tabular/heart/no_pruning

# One-shot pruning of that baseline (default algorithm: l1_structured)
armlet +experiment=ML/tabular/heart/pruning_oneshot

# Choose the pruning algorithm, sparsity, etc.
armlet +experiment=ML/tabular/heart/pruning_oneshot method.pruning.algorithm=l2_structured method.pruning.sparsity=0.7

# Iterative and lottery-ticket pruning
armlet +experiment=ML/image/cifar10/pruning_iterative method.pruning.algorithm=l1_unstructured
armlet +experiment=ML/image/cifar10/pruning_lottery_ticket method.pruning.algorithm=l1_unstructured

# Pruning + PPB defense
armlet +experiment=ML/tabular/heart/ppb

# Another seed
armlet +experiment=ML/tabular/heart/no_pruning exp.seed=1
```

**Pruning needs a baseline checkpoint with the same `exp.seed`.** Pruning experiments load the baseline from:

```
./outputs/dataset=<Dataset>/scenario=ML/method=no_pruning/exp_seed=<exp.seed>/models
```

so run `no_pruning` with `exp.seed=1` before `pruning_* exp.seed=1`. To use a checkpoint stored elsewhere, override `method.resume.path=<path/to/models>`.

Override syntax:

- `key=value` changes an existing value.
- `+key=value` adds a key that has no default (e.g. `+experiment=...`, `+data/saving=...`).
- `group=option` swaps a whole config group (e.g. `exp=cpu`).
- Values that contain `=` or `${...}` must be quoted for Hydra *and* the shell: `'hydra.run.dir="outputs/my_run"'`.

Quick smoke test (only a few rounds, to check that everything runs):

```bash
armlet +experiment=ML/tabular/heart/no_pruning protocol.n_rounds=2
```

## 5. Run several experiments (multirun)

Add `-m` and give comma-separated values. Hydra runs every combination, one after the other.

```bash
# Baseline with 5 seeds
armlet -m +experiment=ML/tabular/heart/no_pruning exp.seed=1,2,3,4,5

# Several datasets
armlet -m +experiment=ML/tabular/heart/no_pruning,ML/tabular/kdd/no_pruning,ML/tabular/purchase/no_pruning

# Several sparsities × seeds
armlet -m +experiment=ML/tabular/heart/pruning_oneshot method.pruning.sparsity=0.3,0.5,0.7 exp.seed=1,2,3
```

**Sweeps built into the config files.** Some experiment files already define a sweep in `hydra.sweeper.params`, which only runs with `-m`:

- `pruning_oneshot` (and the `pruning_iterative` and `pruning_lottery_ticket` files that inherit from it) sweeps `method.pruning.algorithm` over `l1_unstructured, l1_structured, l2_structured`.
- The `ppb` files use `method.pruning.algorithm: l1_unstructured` only. Heart's `ppb` also sweeps the PPB weight lambda (`method.hyperparameters.client.defense.defend_arg`) over `1,2,4,8,16`, with one `lambda=<value>` subfolder per run.
- The `*_slim` files sweep `method.pruning.algorithm: slim`.
- The audio `no_pruning` files sweep `exp.seed: 1,2,3,4,5`.

So this single command runs 3 algorithms × 5 seeds = 15 pruning runs:

```bash
armlet -m +experiment=ML/tabular/heart/pruning_iterative exp.seed=1,2,3,4,5
```

**Typical full pipeline for one dataset:**

```bash
# 1. Baselines
armlet -m +experiment=ML/tabular/heart/no_pruning exp.seed=1,2,3,4,5

# 2. Pruning: 3 strategies × 3 algorithms × 5 seeds
armlet -m +experiment=ML/tabular/heart/pruning_oneshot        exp.seed=1,2,3,4,5
armlet -m +experiment=ML/tabular/heart/pruning_iterative      exp.seed=1,2,3,4,5
armlet -m +experiment=ML/tabular/heart/pruning_lottery_ticket exp.seed=1,2,3,4,5

# 3. Plots
python src/plotting/plot_results.py -p outputs/dataset=Heart
```

## 6. Save processed data (and reuse it)

Processing some datasets (especially image and audio) takes a long time. You can process the data once, save it, and then load it directly in later runs. This uses ARMLET's `data/saving=after_processing` and `data/loading=static` configs.

### 6.1 Save the processed data

Run the experiment's data pipeline only, without training (`exp.train=False`):

```bash
armlet +experiment=ML/image/cifar10/no_pruning +data/saving=after_processing exp.train=False \
  'hydra.run.dir="outputs/data_saving/CIFAR_10"'
```

The `hydra.run.dir` override is optional. Without it, Hydra writes the run's `config.yaml`, `.hydra/` and `run.log` into the baseline's output folder and overwrites those files if a baseline already ran with that seed.

This writes the processed tensors to `<data_dir>/<Dataset>/after_processing/` (by default `../../ARMLET/armlet/datasets/CIFAR_10/after_processing/`):

```
after_processing/
├── data_config.yaml        # data config used to produce these files (checked at load time)
├── clients_train/          # client_0_X.pt, client_0_y.pt, ...
├── server_test/            # X.pt, y.pt
├── shadow_.../             # shadow data for the attack
└── ...
```

> ARMLET never overwrites saved data. If `after_processing/` already exists, it prints `Subdir "..." already exists! Data is not saved!` and continues. Rename or delete the old folder first.

### 6.2 Train with the processed data

Add `+data/loading=static`; it reads from the same `<data_dir>/<Dataset>/after_processing/` folder:

```bash
armlet +experiment=ML/image/cifar10/no_pruning +data/loading=static
armlet -m +experiment=ML/image/cifar10/pruning_oneshot +data/loading=static exp.seed=1,2,3,4,5
```

Good to know:

- **The data config must match.** At load time, ARMLET compares the current data config (dataset, splitter, processing, `data.seed`, number of clients) with the saved `data_config.yaml` and stops with an `AssertionError` if they differ.
- **`exp.seed` does not affect the data**, so the same processed data serves every seed and every pruning experiment of that dataset.
- **ML and FL need different processed data**, because the number of clients differs (1 vs 5). Both are saved to the same `after_processing/` folder by default, so only one can be there at a time. To keep both, save and load the FL data from another folder: `data.saving.save_dir=<dir>` when saving (the data goes to `<dir>/after_processing`), and `data.loading.load_dir=<dir>/after_processing` when loading.
- **CelebA loads processed data by default.** `celeba/no_pruning.yaml` already includes `data/loading: static`, so CelebA experiments need no `+data/loading=static`.

## 7. Outputs

Each run writes to a folder under `ARIA_DIR/outputs/`:

| Experiment | Folder |
|---|---|
| `no_pruning` | `outputs/dataset=<D>/scenario=ML/method=no_pruning/exp_seed=<S>/` |
| `pruning_*`, `ppb` | `outputs/dataset=<D>/scenario=ML/method=<strategy>_<algorithm>/defense=<defense>/exp_seed=<S>/` |
| `FL_no_pruning` | `outputs/dataset=<D>/scenario=FL/method=no_pruning/exp_seed=<S>/` |
| `FL_fedlth` | `outputs/dataset=<D>/FedLTH_<date>_<time>/` |

Contents of a run folder:

| File | Content |
|---|---|
| `config.yaml` | Full resolved config of the run (copy it to reproduce the run) |
| `.hydra/` | Hydra's config, overrides and settings |
| `results.json` | All metrics per round/epoch: utility, attack (`attack_*`), communication costs, pruning info. `comp_costs` holds the times in seconds: `training_time` (baseline runs), the pruning times, and `fine_tuning_time` (pruning runs), stored once per fine-tuning stage at the round where the stage starts, plus the run total at round `-1` |
| `run.log` | Console log |
| `run_info.json` | Host, GPU, start/end time and duration |
| `models/` | `init_server.pth` (initial weights) and `r<round>_server.pth`, `r<round>_client_0.pth` (last-round checkpoints) |

**Running the same command twice overwrites the previous run** (same dataset, method and seed means the same folder). To keep both, send the second run elsewhere:

```bash
armlet +experiment=ML/tabular/heart/no_pruning 'hydra.run.dir="outputs/dataset=Heart/scenario=ML/method=no_pruning_test/exp_seed=42"'
```

## 8. Plot the results

```bash
# One experiment, or a whole folder (searches results.json files recursively)
python src/plotting/plot_results.py -p outputs/dataset=Heart
python src/plotting/plot_results.py -p outputs/dataset=Heart/scenario=ML/method=no_pruning/exp_seed=1

# Several folders
python src/plotting/plot_results.py -p outputs/dataset=Heart -p outputs/dataset=KDD

# Everything under an outputs root (default root: outputs_g5k/)
python src/plotting/plot_results.py --outputs-dir outputs
```

| Option | Effect |
|---|---|
| `-p, --path DIR` | Folder(s) to plot; can be repeated |
| `--outputs-dir DIR` | Root to scan when `-p` is not given (default `outputs_g5k/`) |
| `--plots-dir DIR` | Where plots are saved (default `plots/`) |
| `--max-epochs N` | Plot up to round/epoch N only |
| `--attack-last N` | Plot the attack metrics over the last N rounds only (default 10; `0` = all) |
| `--attack-range START END` | Plot the attack metrics from round START to END. Pruning runs continue the baseline's round numbering, e.g. `--attack-range 60 70`. |

## 9. Federated experiments

> FL support is still in progress. Check the outputs carefully.

```bash
# FL baseline: 5 clients, 5 local epochs
armlet +experiment=ML/tabular/heart/FL_no_pruning

# FedLTH (image/audio): loads the FL baseline with the same exp.seed
armlet +experiment=ML/audio/audiomnist/FL_fedlth
```

FL runs are saved under `scenario=FL/`, separately from the ML runs. The pruning pipeline (`AriaMLPipeline`) only supports one client, so `pruning_*` experiments are ML-only.

## 10. Useful Hydra commands

```bash
# Print the final composed config without running anything
armlet --cfg job +experiment=ML/tabular/heart/pruning_oneshot

# Print Hydra's settings (output dir, sweep params) without running anything
armlet --cfg hydra +experiment=ML/tabular/heart/pruning_oneshot

# Full error stack traces
HYDRA_FULL_ERROR=1 armlet +experiment=...
```

Use `--cfg job` before launching a long multirun to check that your overrides were applied, and `--cfg hydra` to check where the outputs will go.

## 11. Hyperparameter tuning (HPO)

ARMLET's HPO mode (Ray Tune + Optuna) can be combined with any ARIA experiment. ARIA's HPO settings are in `configs/hpo/aria.yaml` (minimizes the `loss`):

```bash
armlet -cn hpo +experiment=ML/tabular/heart/no_pruning hpo=aria
```

See the [ARMLET HPO docs](https://sara-bouchenak.github.io/ARMLET/user_guide/hpo/run.html) for the search space and score function.

## 12. Results branch

Final results are kept on the `aria_results` branch, checked out as a git worktree in `ARIA_DIR/results/` (ignored by the `main` branch):

```bash
cd ARIA_DIR
git worktree add -f results aria_results
```

Commit and push results from inside `results/`; it is on the `aria_results` branch.

## 13. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'armlet'` | The `armlet` env is not active: run `conda activate armlet`. |
| `Could not find 'experiment/ML/...'` or `No module named 'src'` | Not run from `ARIA_DIR`. |
| `This pipeline requires an ARMLET checkpoint...` / file not found under `.../models` | No baseline for this `exp.seed`. Run `no_pruning` with the same seed, or set `method.resume.path`. |
| `Unknown pruning algorithm '...'` | `method.pruning.algorithm` must be one of `l1_unstructured`, `l1_structured`, `l2_structured`, `slim`. |
| `AssertionError` while loading processed data | The saved `data_config.yaml` doesn't match the current experiment (ML vs FL, other dataset/seed/processing). Save the data again with this experiment. |
| `assert os.path.exists(load_dir)` fails | No processed data at `<data_dir>/<Dataset>/after_processing` (section 6). |
| `mismatched input '=' expecting <EOF>` | A value containing `=` needs quotes: `'key="a=b"'`. |
| Results of a previous run disappeared | Same dataset/method/seed means the same folder. Use `hydra.run.dir` to keep both (section 7). |
