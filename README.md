# hepsetreg

A small PyTorch Lightning package for **regressing observables (e.g. the
ttbar invariant mass) from a variable-length set of reconstructed physics
objects** (jets, leptons, MET, ...) using a transformer encoder.



| | DIRECTOR | hepsetreg |
|---|---|---|
| Jets per event | Fixed `feature_groups` column slices in a flat `X` vector; changing the jet count means re-deriving column indices and retraining the projection layers. | Any number of jets (or other repeated objects) per event, handled by padding + an attention mask. One linear projection is shared across every instance of an object type. |
| Loss functions | Huber + KL + a ttbar-specific hard-coded mass formula, all wired together in one training script. | Modular named terms (`regression`, `distribution_kl`, `flow_matching`, `consistency`) combined by `CompositeLoss`, each with its own weight and optional ramp -- include any subset. |
| Physics-consistency loss | A specific formula reconstructing top/antitop/ttbar mass from 8 fixed output columns. | A user-supplied callable (`PhysicsConsistencyLoss(fn)`); works for any process/target layout. |
| Training loop | Hand-written `for epoch in range(...)` loop, duplicated between `transformer_train.py` and `flowmatch_train.py`. | `pytorch_lightning.LightningModule` + `Trainer`, standard checkpointing/early-stopping/logging. |

## What's here

```
src/hepsetreg/
  datasets/    parquet-backed Dataset/DataModule classes
  backbones/   encoders, decoder, regression heads, flow-matching velocity fields
  losses/      per-event regression losses and batch shape-matching losses
  training/    LightningModules wiring a model + loss into a training loop
  physics/     spin-correlation observables and ROOT -> parquet data prep
  runs/        standalone train/predict scripts, one per model + task
  config.py    the --config <path.yaml> loader every run script uses
configs/       one YAML file per run script (see "Config files" below)
```

**Datasets** (`datasets/`) read parquet files with an `inputs` group
(global features, jets, electrons, muons) and a `targets` group, z-score
everything, and pad jets to a fixed count per batch.
- `EventDatasetBase.py` -- `EventDataset` / `EventDataModule`. The shared
  base: fixed global features, padded jets, exactly-two leptons, one target
  vector per event.
- `EventDatasetSlot.py` -- `SlotEventDataset` / `SlotEventDataModule`. Same
  inputs, but the target is per-slot: index 0 is always the top, index 1
  the antitop (a fixed physical order, not an arbitrary one).
- `EventVectorScalarDataset.py` -- splits jet/lepton features into
  4-momentum ("vector") and auxiliary ("scalar") groups, for backbones that
  need real physical momenta to compute pairwise quantities.

**Backbones** (`backbones/`):
- `backbone.py` / `backbone_cls.py` -- `TransformerBackbone` (attention
  pooling) and `TransformerBackboneCLS` (CLS-token pooling). Plain
  self-attention over global + jet + lepton tokens.
- `backbone_ParT.py` -- `TransformerBackboneParT`, which adds a
  Particle-Transformer-style pairwise attention bias computed from each
  jet/lepton's 4-momentum (angular separation, relative pT, pairwise
  invariant mass), on top of the same token setup.
- `backbone_covariant.py` -- `CovariantParticleTransformer`, inspired by the
  Covariant Particle Transformer (arXiv:2203.05687). Works in boost/rotation
  *invariant* quantities (pT, mass, and an invariant relative-rapidity/phi
  descriptor between object pairs) instead of raw (px, py, pz, E), so the
  pooled event embedding -- and anything regressed from it -- is exactly
  unaffected by which equivalent lab-frame view of the collision you
  measured from. Needs the *unscaled* jet/lepton four-vectors
  (`EventDataset(..., keep_unscaled_data=True)`), since z-scoring would
  destroy the physical relationships it reconstructs them from.
- `backbone_pairformer.py` -- `PairformerBackbone`, an AlphaFold3-style
  Pairformer: a pair representation refined block-by-block via triangle
  multiplicative updates, used to bias ordinary self-attention over the
  global/jet/lepton tokens. Optionally takes explicit pairwise physics
  features (ΔR, k_T, pair mass, ...) the same way `backbone_ParT.py` does.
- `decoder.py` -- `CrossAttentionDecoder`: N fixed learned queries
  cross-attending over the encoded tokens, for predicting N objects with a
  fixed, known order (e.g. top then antitop).
- `slot_attention.py` -- `SlotAttention` / `FixedSlotAttention`, an
  alternative to the decoder for permutation-invariant or fixed-slot
  per-object prediction.
- `head.py` -- `RegressionHead` (MLP) plus the wrapper classes that combine
  a backbone (+ decoder/slot-attention) with a head: `EventRegressor`,
  `SetEventRegressor`, `SlotEventRegressor`.
- `flow_matching.py` -- conditional flow matching: three interchangeable
  velocity-field architectures (`DNNVelocityField`, `TransformerVelocityField`,
  `DiTVelocityField`), `flow_matching_loss`, `sample_flow` (ODE sampler), and
  `FlowRegressor` (backbone + velocity field).

**Losses** (`losses/`):
- `losses.py` -- `RegressionLoss` (MSE/Huber/MAE) and `SetRegressionLoss`
  (Hungarian matching, for permutation-invariant set prediction).
- `shape_losses.py` -- distances between the *distribution* of predictions
  and targets over a batch, not just the per-event error: `emd`, `mmd`,
  `kl` (per output column), plus `mmd_joint` and `sliced_emd` (matching the
  joint distribution across columns, so correlations between targets are
  constrained too).

**Training** (`training/`):
- `lightning_module.py` -- `EventRegressionModule` (point regression) and
  `FlowMatchingModule` (flow matching, with ODE-sampled validation/predict).
  Both support an optional LR scheduler via `scheduler_fn`.
- `shape_module.py` -- `ShapeRegressionModule`, `EventRegressionModule` plus
  a shape-matching term from `shape_losses.py`.

**Physics** (`physics/`):
- `reco_spins.py` -- boosts tops/leptons into the ttbar rest frame and
  computes the helicity-basis spin-correlation observables (`cos_phi`,
  `cos_han`, and the K/N/R projections).
- `prep_data.py` -- builds the parquet files this package reads, from ROOT
  ntuples.

**Runs** (`runs/`) -- each script is self-contained: a `build_model`, a
`train`, and a `predict`. No argparse beyond the `--train`/`--predict`
switch and a required `--config <path.yaml>` -- see "Config files" below
for what goes in that file.

| script | backbone | task |
|---|---|---|
| `run_regression.py` | `TransformerBackbone` (default), `PairformerBackbone`, or `CovariantParticleTransformer` -- set via `backbone: transformer \| pairformer \| covariant` in the config | system-level targets (ttbar mass, spin observables) |
| `run_regression_ParT.py` | `TransformerBackboneParT` | same task, with the pairwise attention bias |
| `run_regression_flow.py` | `TransformerBackbone` + flow matching | same task, sampled rather than predicted directly |
| `run_slot_model.py` | `TransformerBackbone` + `CrossAttentionDecoder` | per-object (top, antitop) four-momenta |
| `run_slot_model_aim.py` | same as `run_slot_model.py` | same, logged to Aim instead of TensorBoard |

`run_regression.py`'s `backbone:` choice also decides which other config
keys `build_model()` reads (see `BACKBONE_HYPERPARAM_KEYS` in the script):
`pairformer` needs `d_pair`, `nhead_single`, `nhead_pair`, `num_blocks`
(plus `d_model`, `pooling`); `covariant` needs `num_blocks` (plus `d_model`,
`nhead`, `pooling`). Whichever one is used is saved alongside the
checkpoint, so `--predict` always rebuilds the same architecture it trained.

Every script caps `torch` to 4 threads and sets TF32 matmul precision
regardless of model size -- this machine has many CPU cores, and letting
PyTorch use all of them for small per-op work is much slower, not faster.
`compile_model: true` in the config wraps the model in `torch.compile`;
`precision="bf16-mixed"` is set in the `Trainer` for GPU runs.

## Config files

Each run script reads one YAML file, given with `--config <path.yaml>`.
`configs/` has one per script, matching the script's name
(`configs/run_regression.yaml` for `run_regression.py`, and so on) --
start from those. A config file has three kinds of section:

- `train:` / `predict:` -- everything specific to that stage: data paths,
  hyperparameters, `accelerator`, and (for `predict:`) the checkpoint/stats
  paths and output file.
- `features:` -- the field names to read from the parquet file (global/jet/
  lepton/target, or jet_vector/jet_scalar/... for `run_regression_ParT.py`).
  Shared by both stages, so it only needs to be written once.
- anything else at the top level (`slot_target_features:` for the two slot
  scripts, `aim_repo:`/`experiment_name:` for `run_slot_model_aim.py`) is
  also shared by both stages.

`train()` saves the `features:` section (and `slot_target_features:`,
where it applies) into `stats.pt` alongside the checkpoint, so `predict()`
always rebuilds the model with the exact field list it was trained with,
even if you've since edited the config file.

Point `--config` at a copy of the file to try different hyperparameters
without touching the original.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

This creates `.venv` and installs everything needed to run the scripts
below (torch, pytorch-lightning, awkward, pyarrow, uproot, vector, aim,
...). If you also want to work in the notebooks or plot things
(`ipykernel`, `jupyter-client`, `matplotlib`) or run the test suite
(`pytest`), use:

```bash
uv sync --extra dev
```

`uv sync` without `--extra dev` will *remove* those packages if they're
already installed, since it makes the environment match `pyproject.toml`
exactly -- run `uv sync --extra dev` again afterwards if that happens.

## Running things with `uv run`

Each run script is a module inside the `hepsetreg` package, so it's run
with `-m`, not as a bare file path:

```bash
uv run python -m hepsetreg.runs.run_regression --train --config configs/run_regression.yaml
uv run python -m hepsetreg.runs.run_regression --predict --config configs/run_regression.yaml
```

Same pattern for the others:

```bash
uv run python -m hepsetreg.runs.run_regression_ParT --train --config configs/run_regression_ParT.yaml
uv run python -m hepsetreg.runs.run_slot_model --train --config configs/run_slot_model.yaml
uv run python -m hepsetreg.runs.run_slot_model_aim --train --config configs/run_slot_model_aim.yaml
uv run python -m hepsetreg.runs.run_regression_flow --train --config configs/run_regression_flow.yaml
```

Before `--predict` will work, open the config file and fill in the
checkpoint and stats paths that training printed at the end (Lightning
names checkpoints `epoch=X-step=Y.ckpt`).

To build the parquet files from ROOT ntuples (edit the path/filenames at
the bottom of the file first):

```bash
uv run python -m hepsetreg.physics.prep_data
```

To look at a finished or running training job:

```bash
uv run tensorboard --logdir tb_logs          # run_regression / run_regression_ParT / run_regression_flow / run_slot_model
uv run aim up --repo aim_logs                # run_slot_model_aim
```

### Interactive GPU session

<!-- fill in: how to request an interactive GPU node on this cluster -->

## Running via Slurm

`submit_run_regression` is a template Slurm submit script. It requests one
GPU, activates nothing (it calls `.venv/bin/python` directly), and runs:

```bash
.venv/bin/python -m hepsetreg.runs.run_regression --train --config configs/run_regression.yaml
```

Submit it with:

```bash
sbatch submit_run_regression
```

For a different script, copy the file and change the partition/job name at
the top and the module path + config on the last line, e.g.:

```bash
.venv/bin/python -m hepsetreg.runs.run_slot_model --train --config configs/run_slot_model.yaml
```

Check `--mem` before submitting a training run on the full dataset -- the
train parquet is loaded into memory in one go when the dataset is built.
