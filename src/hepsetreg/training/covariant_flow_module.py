"""
LightningModule for `CovariantTopFlow` (backbones/covariant_flow.py): the
covariant flow-matching model for the top and antitop four-vectors.

The loss and the sampler live on the model itself (`model.loss(batch)`,
`model.sample(batch, ...)`), because both need the beam-coordinate
conversions and the phi wrapping; this module only wires them into a
training loop and adds validation metrics in physical units.
"""

from __future__ import annotations

import pytorch_lightning as pl
import torch


def _ttbar_mass(four_vectors):
    """(..., 2, 4) top/antitop (px, py, pz, E) -> (...,) invariant mass of the pair."""
    ttbar = four_vectors.sum(dim=-2)
    return torch.sqrt((ttbar[..., 3] ** 2 - (ttbar[..., :3] ** 2).sum(-1)).clamp(min=0.0))


class CovariantFlowModule(pl.LightningModule):
    def __init__(
        self, model, learning_rate=1e-3, weight_decay=0.0,
        val_n_steps=10, val_n_samples=4, predict_n_steps=50, predict_n_samples=16, scheduler_fn=None,
    ):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.val_n_steps = val_n_steps
        self.val_n_samples = val_n_samples
        self.predict_n_steps = predict_n_steps
        self.predict_n_samples = predict_n_samples
        self.scheduler_fn = scheduler_fn  # optimizer -> LR scheduler, or None for a constant LR
        self.save_hyperparameters(ignore=["model", "scheduler_fn"])

    def on_fit_start(self):
        # Fit the (log pT, log m) standardisation on the training targets
        # here, once the datamodule has loaded them, rather than loading the
        # training file a second time in the run script just for this.
        targets = self.trainer.datamodule.train_dataset.target_unscaled_tensor
        self.model.set_scaling(targets.to(self.device))

    def training_step(self, batch, batch_idx):
        loss = self.model.loss(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch["jet_mask"].shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        batch_size = batch["jet_mask"].shape[0]
        loss = self.model.loss(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)

        # The flow-matching loss depends on the random noise draw, so also
        # report something in GeV: the m_ttbar error of the per-event median
        # over a few samples (the median, not the mean, since the samples can
        # have several separate solutions).
        samples = self.model.sample(batch, n_steps=self.val_n_steps, n_samples=self.val_n_samples)
        mtt_pred = _ttbar_mass(samples.double()).median(dim=1).values
        mtt_true = _ttbar_mass(batch["target_unscaled"].double())
        self.log("val_mtt_mae", (mtt_pred - mtt_true).abs().mean(), on_step=False, on_epoch=True, batch_size=batch_size)
        return loss

    def predict_step(self, batch, batch_idx):
        """All samples, not a point estimate: (B, n_samples, 2, 4) four-vectors
        in GeV, plus the true (B, 2, 4) four-vectors, both on the CPU."""
        samples = self.model.sample(batch, n_steps=self.predict_n_steps, n_samples=self.predict_n_samples)
        return {"samples": samples.cpu(), "target": batch["target_unscaled"].cpu()}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.scheduler_fn is None:
            return optimizer
        scheduler = self.scheduler_fn(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}
