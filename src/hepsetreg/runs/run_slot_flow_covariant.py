"""
Train or run inference for the per-slot (top, antitop) task with a covariant
flow: CovariantParticleTransformer encodes the event, and CovariantFlowDecoder
samples the top and antitop four-vectors by flow matching in beam
coordinates (log pT, y, phi, log m). Boosting the event along the beam or
rotating it about the beam moves every sample by exactly the same amount;
every sample is an on-shell four-vector. See backbones/covariant_flow.py.

Same data as run_slot_model.py (slot 0 = top, slot 1 = antitop), but the
output is a set of samples per event rather than one point estimate.

Usage:
    python -m hepsetreg.runs.run_slot_flow_covariant --train --config configs/run_slot_flow_covariant.yaml
    python -m hepsetreg.runs.run_slot_flow_covariant --predict --config configs/run_slot_flow_covariant.yaml
"""

import sys

from hepsetreg.config import check_args

# Checked here, before the heavy imports below, so a bad command line
# (missing --train/--predict or --config) fails in milliseconds rather than
# only being reported after paying the full torch/pytorch_lightning/... import cost.
if __name__ == "__main__":
    check_args("usage: python -m hepsetreg.runs.run_slot_flow_covariant --train | --predict --config <path.yaml>")

import logging

import awkward as ak
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from hepsetreg.backbones.backbone_covariant import CovariantParticleTransformer, four_vector_idx
from hepsetreg.backbones.covariant_flow import CovariantFlowDecoder, CovariantTopFlow
from hepsetreg.config import load_config
from hepsetreg.datasets.EventDatasetSlot import SLOT_NAMES, SlotEventDataModule, SlotEventDataset, _identity_collate
from hepsetreg.training.covariant_flow_module import CovariantFlowModule, _ttbar_mass

MODEL_KEYS = ["d_model", "nhead", "num_blocks", "num_decoder_blocks", "base_y_width"]

# Extra, already boost/rotation-invariant per-object scalars the encoder
# folds in alongside pT/mass, if the feature is present in the config.
_JET_EXTRA_CANDIDATES = ["jet_bTag"]
_LEPTON_EXTRA_CANDIDATES = ["charge", "is_electron"]

# MET enters the decoder as its own token: magnitude (invariant) + phi (covariant)
_MET_FIELD = "global_met_met"
_MET_PHI_FIELD = "global_met_phi"


def build_model(config):
    """Builds the model architecture from a config dict (see MODEL_KEYS,
    config["features"] and config["slot_target_features"]). train() and
    predict() both call this with the same model settings, so a saved
    checkpoint's weights always match the model they're loaded into."""
    features = config["features"]
    if config["slot_target_features"] != ["px", "py", "pz", "E"]:
        raise ValueError("run_slot_flow_covariant.py needs slot_target_features: [px, py, pz, E]")

    jet_extra = [n for n in _JET_EXTRA_CANDIDATES if n in features["jet"]]
    lepton_extra = [n for n in _LEPTON_EXTRA_CANDIDATES if n in features["lepton"]]
    encoder = CovariantParticleTransformer(
        jet_four_vector_idx=four_vector_idx(features["jet"], "jet_px", "jet_py", "jet_pz", "jet_e"),
        lepton_four_vector_idx=four_vector_idx(features["lepton"], "px", "py", "pz", "e"),
        jet_extra_idx=[features["jet"].index(n) for n in jet_extra],
        lepton_extra_idx=[features["lepton"].index(n) for n in lepton_extra],
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_blocks=config["num_blocks"],
    )

    # every global feature except MET phi is unchanged by a boost/rotation
    global_invariant_idx = [i for i, name in enumerate(features["global"]) if name != _MET_PHI_FIELD]
    decoder = CovariantFlowDecoder(
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_blocks=config["num_decoder_blocks"],
        n_global_features=len(global_invariant_idx),
    )
    return CovariantTopFlow(
        encoder, decoder,
        global_invariant_idx=global_invariant_idx,
        met_idx=features["global"].index(_MET_FIELD),
        met_phi_idx=features["global"].index(_MET_PHI_FIELD),
        base_y_width=config["base_y_width"],
    )


def train(config):
    # Not a hyperparameter -- an environment setting. PyTorch defaults to
    # using every visible CPU core for every op, even tiny ones; on a
    # many-core shared machine that causes severe thread-oversubscription
    # overhead (measured ~20x slower elsewhere in this project for small
    # per-op work). Capping it avoids that regardless of model size.
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("medium")  # allows TF32 matmuls on Ampere+ GPUs

    # keep_unscaled_data=True is not optional here: the encoder needs real
    # four-vectors, and the flow is trained on the real (unscaled) tops.
    dm = SlotEventDataModule(
        config["train_path"], config["val_path"], features=config["features"],
        slot_target_features=config["slot_target_features"], batch_size=config["batch_size"],
        keep_unscaled_data=True,
    )

    model = build_model(config)
    # halve the learning rate when val_loss stops improving
    scheduler_fn = lambda optimizer: torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=config["lr_patience"],
    )
    module = CovariantFlowModule(
        model, learning_rate=config["learning_rate"], scheduler_fn=scheduler_fn,
        val_n_steps=config["val_n_steps"], val_n_samples=config["val_n_samples"],
    )

    # stop once val_loss hasn't improved for early_stop_patience epochs, and
    # keep the best-val_loss checkpoint rather than the last one
    early_stop = pl.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=config["early_stop_patience"])
    best_checkpoint = pl.callbacks.ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1)

    logger = TensorBoardLogger(save_dir="tb_logs", name="slot_flow_covariant", version=config.get("run_name"))
    logging.getLogger("torch.fx.experimental.symbolic_shapes").setLevel(logging.ERROR)
    trainer = pl.Trainer(
        max_epochs=config["max_epochs"], accelerator=config["accelerator"],
        logger=logger, precision=config["precision"], callbacks=[early_stop, best_checkpoint],
    )
    trainer.fit(module, datamodule=dm)

    # Save the input z-score stats, max_jets and model architecture alongside
    # the checkpoint. (The tops' own standardisation is a buffer inside the
    # model, so it's already in the checkpoint.)
    model_config = {key: config[key] for key in MODEL_KEYS}
    model_config["features"] = config["features"]
    model_config["slot_target_features"] = config["slot_target_features"]
    torch.save(
        {"stats": dm.stats, "max_jets": dm.train_dataset.max_jets, "model_config": model_config},
        f"{logger.log_dir}/stats.pt",
    )
    print(f"done training. checkpoint + stats saved under {logger.log_dir}")


def predict(config):
    torch.set_num_threads(4)  # see the comment in train()

    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=False)
    saved = torch.load(config["stats"], map_location="cpu")
    stats, max_jets, model_config = saved["stats"], saved["max_jets"], saved["model_config"]

    model = build_model(model_config)
    module = CovariantFlowModule(
        model, predict_n_steps=config["n_steps"], predict_n_samples=config["n_samples"],
    )
    module.load_state_dict(checkpoint["state_dict"])

    ds = SlotEventDataset(
        config["data_path"], features=model_config["features"],
        slot_target_features=model_config["slot_target_features"],
        stats=stats, max_jets=max_jets, keep_unscaled_data=True,
    )
    loader = DataLoader(ds, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

    trainer = pl.Trainer(accelerator=config["accelerator"], devices=1, logger=False)
    outputs = trainer.predict(module, dataloaders=loader)
    samples = torch.cat([out["samples"] for out in outputs])  # (N, n_samples, 2, 4)
    targets = torch.cat([out["target"] for out in outputs])  # (N, 2, 4)

    mtt_median = _ttbar_mass(samples.double()).median(dim=1).values
    mtt_true = _ttbar_mass(targets.double())
    print(f"m_ttbar MAE (median of {samples.shape[1]} samples): {(mtt_median - mtt_true).abs().mean():.2f} GeV")

    # save to parquet, nested by slot -- e.g. arr.targets.top.px (one number
    # per event), arr.samples.antitop.E (n_samples numbers per event)
    components = ["px", "py", "pz", "E"]

    def slot_group(values):
        return ak.zip(
            {
                slot: ak.zip(
                    {name: ak.Array(values[..., i, j].contiguous().numpy()) for j, name in enumerate(components)}
                )
                for i, slot in enumerate(SLOT_NAMES)
            },
            depth_limit=1,
        )

    out = ak.zip({"targets": slot_group(targets), "samples": slot_group(samples)}, depth_limit=1)
    ak.to_parquet(out, config["output"])
    print(f"saved samples to {config['output']}")


if __name__ == "__main__":
    if "--train" in sys.argv:
        train(load_config("train"))
    elif "--predict" in sys.argv:
        predict(load_config("predict"))
    else:
        print("usage: python -m hepsetreg.runs.run_slot_flow_covariant --train | --predict --config <path.yaml>")
        sys.exit(1)
