"""
Loss functions for the regressors in head.py.

- `RegressionLoss`: plain pointwise loss (Huber/MSE/MAE) for
  `EventRegressor`'s single (B, output_dim) prediction against a single
  (B, output_dim) target.
- `BarronLoss`: Barron's general and adaptive robust loss -- another
  pointwise loss, same (B, output_dim) vs (B, output_dim) shape as
  `RegressionLoss`, but with a shape parameter that controls how strongly
  large residuals are down-weighted (it covers MSE/Cauchy/Welsch-like
  behaviour as special cases of one formula).
- `SetRegressionLoss`: permutation-invariant loss for `SetEventRegressor`/
  `SlotEventRegressor`'s (B, N, output_dim) per-query/per-slot predictions,
  matched via the Hungarian algorithm against (B, M, output_dim) per-object
  ground truth -- e.g. per-top-quark kinematics -- so query/slot identity
  doesn't need to line up with any particular target ordering.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class RegressionLoss(nn.Module):
    """Pointwise regression loss: pred (B, output_dim) vs target (B, output_dim)."""

    def __init__(self, kind="huber", delta=1.0):
        super().__init__()
        kind = kind.lower()
        if kind not in {"huber", "mse", "mae"}:
            raise ValueError(f"Unknown regression loss kind '{kind}'.")
        self.kind = kind
        self.delta = delta

    def forward(self, pred, target):
        if self.kind == "huber":
            return F.huber_loss(pred, target, delta=self.delta)
        if self.kind == "mse":
            return F.mse_loss(pred, target)
        return F.l1_loss(pred, target)


class BarronLoss(nn.Module):
    """Barron's general and adaptive robust loss (Barron, "A General and
    Adaptive Robust Loss Function", CVPR 2019): pred (B, output_dim) vs
    target (B, output_dim), same shape as `RegressionLoss`.

    One formula that smoothly covers several classic robust losses,
    selected by the shape parameter `alpha`: alpha=2 is (scaled) MSE,
    alpha=1 is a smooth, Huber-like loss, alpha=0 is the Cauchy/Lorentzian
    loss, and large negative alpha behaves like Welsch/Geman-McClure --
    strongly suppressing the pull of outliers rather than just capping it
    the way Huber does. `c` is a scale: residuals much smaller than `c` are
    treated as inliers (roughly quadratic there regardless of alpha);
    residuals much larger are down-weighted according to `alpha`.

    alpha and c are fixed hyperparameters here, not learned. The paper's
    fully "adaptive" version treats alpha as a learned parameter, which
    needs an extra log-partition normalization term to stay a proper
    (negative-log-likelihood-shaped) loss -- not needed for a fixed alpha.
    """

    def __init__(self, alpha=1.0, c=1.0):
        super().__init__()
        self.alpha = alpha
        self.c = c

    def forward(self, pred, target):
        squared_scaled_residual = ((pred - target) / self.c) ** 2
        # alpha=2 and alpha=0 are removable singularities of the general
        # formula below (a 0/0 at alpha=2, a division by zero at alpha=0),
        # so they need their own closed forms rather than being left to it.
        if self.alpha == 2:
            loss = 0.5 * squared_scaled_residual
        elif self.alpha == 0:
            loss = torch.log1p(0.5 * squared_scaled_residual)
        else:
            beta = abs(self.alpha - 2)
            loss = (beta / self.alpha) * ((squared_scaled_residual / beta + 1) ** (self.alpha / 2) - 1)
        return loss.mean()


class SetRegressionLoss(nn.Module):
    """Permutation-invariant loss between N predicted objects and M true
    objects per event, via per-event Hungarian (bipartite) matching.

    For each event: build an (N, M) pairwise cost matrix (pointwise
    distance between every predicted/target pair), solve the assignment
    problem for the lowest-cost one-to-one pairing
    (`scipy.optimize.linear_sum_assignment`, run under `torch.no_grad()` --
    it's a discrete combinatorial step with no gradient of its own), then
    compute the actual (differentiable) loss only over the matched pairs.

    N and M need not be equal: for a rectangular cost matrix,
    `linear_sum_assignment` matches `min(N, M)` pairs optimally, so extra
    predictions (N > M) simply go unmatched and unpenalized here, and extra
    targets (M > N) go uncovered. If you want unmatched predictions to be
    actively suppressed, add your own "no-object" / objectness term on top
    of this loss -- that's a separate concern from the matching itself.

    `target_mask` (B, M) bool, True = real target, lets M vary per event
    (same padding convention as `jet_mask`/`lepton_mask` elsewhere in this
    repo).
    """

    def __init__(self, kind="huber", delta=1.0):
        super().__init__()
        kind = kind.lower()
        if kind not in {"huber", "mse", "mae"}:
            raise ValueError(f"Unknown regression loss kind '{kind}'.")
        self.kind = kind
        self.delta = delta

    def _pairwise_cost(self, pred, target):
        # pred: (N, D), target: (M, D) -> (N, M) matrix of per-pair losses.
        diff = pred.unsqueeze(1) - target.unsqueeze(0)  # (N, M, D)
        if self.kind == "mae":
            return diff.abs().mean(dim=-1)
        if self.kind == "huber":
            abs_diff = diff.abs()
            quadratic = torch.clamp(abs_diff, max=self.delta)
            linear = abs_diff - quadratic
            return (0.5 * quadratic.pow(2) + self.delta * linear).mean(dim=-1)
        return diff.pow(2).mean(dim=-1)  # mse

    def forward(self, pred, target, target_mask=None):
        """
        pred : (B, N, D) per-query/per-slot predictions.
        target : (B, M, D) per-object ground truth.
        target_mask : (B, M) bool or None, True = real target object.
        """
        losses = []
        for b in range(pred.shape[0]):
            p = pred[b]  # (N, D)
            t = target[b]  # (M, D)
            if target_mask is not None:
                t = t[target_mask[b]]
            if t.shape[0] == 0:
                continue  # no real targets this event -- nothing to match

            cost = self._pairwise_cost(p, t)  # (N, M_valid)
            with torch.no_grad():
                row_idx, col_idx = linear_sum_assignment(cost.detach().cpu().numpy())

            matched_cost = cost[row_idx, col_idx]  # differentiable w.r.t. `pred`
            losses.append(matched_cost.mean())

        if not losses:
            return pred.sum() * 0.0  # keep the autograd graph well-defined, with zero grad
        return torch.stack(losses).mean()


if __name__ == "__main__":
    batch_size, n_pred, n_targets, d = 4, 3, 2, 5

    pred = torch.randn(batch_size, n_pred, d, requires_grad=True)
    target = torch.randn(batch_size, n_targets, d)

    reg_loss = RegressionLoss(kind="huber")
    pooled_pred = torch.randn(batch_size, d, requires_grad=True)
    pooled_target = torch.randn(batch_size, d)
    loss = reg_loss(pooled_pred, pooled_target)
    print(f"RegressionLoss: {loss.item():.4f}")

    set_loss = SetRegressionLoss(kind="huber")
    loss = set_loss(pred, target)
    loss.backward()
    print(f"SetRegressionLoss: {loss.item():.4f}, grad flows: {pred.grad is not None}")

    # Permutation-invariance check: shuffling the N predicted slots (a pure
    # relabeling of query identity) must not change the loss.
    perm = torch.randperm(n_pred)
    loss_perm = set_loss(pred.detach()[:, perm], target)
    print(f"loss after permuting predicted slots: {loss_perm.item():.4f} (should match {set_loss(pred.detach(), target).item():.4f})")

    # target_mask: pad targets to a common M within a batch, mask off the padding.
    padded_target = torch.randn(batch_size, 4, d)
    target_mask = torch.zeros(batch_size, 4, dtype=torch.bool)
    target_mask[:, :n_targets] = True
    padded_target[:, :n_targets] = target
    loss_masked = set_loss(pred.detach(), padded_target, target_mask=target_mask)
    print(f"loss with padded+masked targets: {loss_masked.item():.4f} (should match {set_loss(pred.detach(), target).item():.4f})")
