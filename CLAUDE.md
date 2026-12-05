# HepSetReg

A PyTorch Lightning package that regresses physics observables (e.g.
`ttbar_mass`, `cos_phi`) from variable-length sets of reconstructed objects
per event -- global event features, jets, leptons, and (on some branches)
extra modalities like EllipseMethod top/antitop candidates (`EMtops`). A
transformer-style backbone pools the object set into one embedding; a small
MLP regression head maps that to the target vector. It runs on the
University of Manchester CSF3 cluster and is used for BSc/MSc student
projects, so it is read and extended by junior developers far more often
than it is read by its original author.

## Development principle 1: readability for junior developers comes first

**Every line here will be read by a student who has not seen this codebase
before. If a choice trades a few lines of cleverness for a lot of
obviousness, take the obvious option.**

- Prefer plain, explicit code over clever code: a few extra lines that are
  easy to read beat a one-liner that needs explaining.
- Short functions. A function should do one thing a reader can name.
- Comments explain *why*, not *what* -- the code already says what it does
  if it's well-named. A comment is for the non-obvious reason behind a
  choice (a physics convention, a numerical gotcha, a workaround).
- Match the existing style in the file you're editing before introducing a
  new one. Consistency across the codebase matters more than any individual
  file being "improved."
- Don't add abstractions, base classes, config flags, or "flexibility" that
  nothing currently needs. A student extending this code should be able to
  trace a config value to where it's used without jumping through layers of
  indirection that exist for hypothetical future cases.
- Don't add defensive checks, fallbacks, or error handling for situations
  that can't happen in this codebase's actual usage.
- Change as few lines as possible for the task at hand. Don't refactor,
  rename, or reformat code the task doesn't touch.
- Before starting a large change, say so and agree the scope with the user
  first.

## Development principle 2: one script per architecture, not one script with a selector

**When a new backbone, loss, or data modality needs its own training logic,
give it its own `run_*.py` script. Do not add a `backbone: X | Y | Z`-style
config switch inside an existing script's `build_model()`.**

This was tried the other way on this project and reverted: an earlier
version of `run_regression.py` had a `backbone: transformer | pairformer |
covariant` config key, with `build_model()` branching on it and a
`BACKBONE_HYPERPARAM_KEYS` dict tracking which hyperparameters each backbone
needed. It was split back out into `run_regression_covariant.py` and
`run_regression_pairformer.py` -- each a plain, linear script with its own
`build_model()`/`train()`/`predict()`, no branching. The reason: a student
reading `run_regression_covariant.py` top to bottom sees exactly what that
architecture does, with no other architecture's logic mixed in and no need
to mentally substitute `backbone_kind == "covariant"` everywhere. The cost
of some duplicated train()/predict() boilerplate across scripts is much
smaller than the cost of a config-driven if/elif ladder that every reader
has to parse to find the one branch they care about.

The scripts are deliberately similar to each other -- each one is a
plausible copy-paste-and-adapt starting point for the next variant. When
you add a new architecture, copy the closest existing `run_*.py`, not
`run_regression.py` specifically; adapt its `build_model()`,
dataset/`keep_unscaled_data` choice, and TensorBoard logger name, and leave
everything else (the train/val-split training loop, the predict/MAE/parquet
output logic) the same.

## Layout

- `src/hepsetreg/runs/`: entry points. Each is a standalone script with
  `build_model(config)`, `train(config)`, `predict(config)`, and an
  `if __name__ == "__main__":` dispatching on `--train`/`--predict`. Run as
  a module: `python -m hepsetreg.runs.<name> --train --config <path>`.
  Current live scripts (verified they import and run):
  - `run_regression.py` -- the "basic" model: plain `TransformerBackbone`
    over global/jet/lepton self-attention, no extra modality.
  - `run_regression_ParT.py` -- `TransformerBackboneParT`: pairwise
    attention bias from raw (unscaled) jet/lepton four-vectors.
  - `run_regression_covariant.py` -- `CovariantParticleTransformer`:
    boost/rotation-covariant attention; also needs unscaled four-vectors.
  - `run_regression_pairformer.py` -- `PairformerBackbone`: AlphaFold3-style
    pair-representation attention bias.
  - `run_regression_flow.py` -- conditional flow matching instead of a
    direct regression head (`FlowMatchingModule`).
  - `run_slot_flow_covariant.py` -- per-slot (top, antitop) samples from a
    covariant flow: `CovariantParticleTransformer` encoder +
    `CovariantFlowDecoder` (`backbones/covariant_flow.py`), flow matching in
    beam coordinates (log pT, y, phi, log m). Exact boost/rotation
    covariance is tested in `tests/test_covariant_flow.py`.
  - `run_slot_model.py` / `run_slot_model_aim.py` -- slot-attention,
    per-object (not system-level) prediction.
  - `export_onnx.py` -- exports a trained `run_regression.py` checkpoint to
    ONNX and validates it against the original PyTorch model.
  - Branch-specific additions follow the same pattern, e.g. `ttbar_EM` adds
    `run_regression_EM.py` (EMtops mixed into the main self-attention) and
    `run_regression_EM_decoder.py` (EMtops cross-attended into the pooled
    CLS via a separate step instead).
- `src/hepsetreg/backbones/`: the backbones (`backbone.py`,
  `backbone_ParT.py`, `backbone_covariant.py`, `backbone_pairformer.py`,
  `flow_matching.py`, `slot_attention.py`) and `head.py` (the regression
  head + `EventRegressor`/`SetEventRegressor`/`SlotEventRegressor` wiring).
- `src/hepsetreg/datasets/`: `EventDatasetBase.py` is the one every plain
  `run_*.py` uses (global/jet/lepton, fixed per-model `max_jets` padding,
  optional `keep_unscaled_data=True` for backbones that need raw
  four-vectors). `EventVectorScalarDataset.py` is ParT's variant (splits
  jet/lepton into vector+scalar feature groups). Branch-specific datasets
  (e.g. `TTbarEventDataset.py` for EMtops) follow the same pattern: a new
  dataset file per modality, not new modes bolted onto `EventDatasetBase`.
- `src/hepsetreg/losses/losses.py`: `RegressionLoss(kind="huber"|"mse"|"mae")`
  for direct regression; `src/hepsetreg/losses/shape_losses.py`:
  distribution-matching losses (`emd`, `mmd`, `kl`, `mmd_joint`,
  `sliced_emd`), selected via each config's `shape_metric`.
- `src/hepsetreg/training/lightning_module.py`: `EventRegressionModule`
  (plain regression) and `FlowMatchingModule`. `shape_module.py`:
  `ShapeRegressionModule` (regression + a shape-matching term).
- `src/hepsetreg/config.py`: the YAML loader every `run_*.py` uses.
  `load_config(stage)` reads `--config <path>`, returns that file's
  `train:` or `predict:` section, and merges in anything outside those two
  blocks (e.g. `features:`) as shared keys. `check_args()` is called before
  the heavy `torch`/`pytorch_lightning` imports so a malformed command line
  fails in milliseconds, not after the (often tens-of-seconds, see below)
  import cost.
- `configs/*.yaml`: one config per run script/experiment, matched by name
  (`run_regression_huber.yaml` -> `run_regression.py`, etc.).
- Repo root: `submit_*` Slurm scripts, one per run script/experiment, same
  naming convention as the configs. Also home to a lot of old scratch
  scripts, notebooks, and stray `.out`/`.parquet` files from past
  experiments (`.gitignore` doesn't cover these yet) -- ignore them unless
  specifically asked about them.

### What's stale, not live

Not everything under `src/hepsetreg/` is maintained. `cli.py` (the
`hepsetreg-train` console script) and `src/hepsetreg/factory.py` are
currently broken -- `factory.py` imports a `hepsetreg.data.datamodule`
module that doesn't exist. `src/hepsetreg/lightning_modules/` (plural, not
to be confused with the live `src/hepsetreg/training/`) appears to be a
leftover from the same abandoned refactor. Most of `tests/` fails to even
collect, for the same reason (`test_backbone.py`, `test_datamodule.py`,
`test_end_to_end.py`, `test_flow_matching.py`, `test_losses.py` all import
names -- e.g. `CompositeLoss` -- that don't exist in the current `losses/`
package). `test_backbone_covariant.py`, `test_backbone_pairformer.py` and
`test_covariant_flow.py` are the exception and do pass (`uv run pytest
tests/test_backbone_covariant.py tests/test_backbone_pairformer.py
tests/test_covariant_flow.py`, verified: 28 passed) -- run those three
by name, not `uv run pytest tests/`, until someone deliberately fixes or
removes the other five. None of the stale modules (`cli.py`, `factory.py`,
`lightning_modules/`) are used by any `run_*.py` script -- don't build on
them.

## Running

- `python -m hepsetreg.runs.<script> --train --config configs/<name>.yaml`
  (or `--predict`). Checkpoints and `stats.pt` go to
  `tb_logs/<logger name>/<run_name or version_N>/`; `predict()` needs both
  (`stats.pt` holds the z-score stats, `max_jets`, and the saved
  `model_config` needed to rebuild the exact architecture that was
  trained). Set `run_name:` in a config's `train:` block to get a named
  folder instead of an auto-incrementing `version_N`.
- The working machine is usually a CSF3 **login node**: no GPU, limited and
  shared CPU, and the project's `.venv` lives on a networked (Isilon NFS)
  filesystem. A first `import pytorch_lightning` there can take several
  seconds to minutes (measured: ~18,500 small-file opens for one import;
  cheap once the filesystem cache is warm, but every fresh Slurm compute
  node starts cold). Don't mistake this for a hang. Any GPU or heavy-CPU run
  on the login node will silently fail or not reflect real performance --
  use `sbatch submit_*` for anything real; keep login-node checks tiny
  (`max_epochs=1`, CPU accelerator, a handful of events).
- Performance "fixes" (DataLoader `num_workers`, thread caps, etc.) must be
  measured in a real GPU Slurm job before being kept -- a past attempt at
  this made training slower, not faster, and that only showed up off the
  login node.
