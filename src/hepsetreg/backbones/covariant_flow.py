"""
Covariant flow matching for the top and antitop four-vectors: the decoder
that `backbone_covariant.py`'s encoder was missing.

What it does
------------
The model draws samples of (top, antitop) given the reconstructed event,
using flow matching. Three things are different from the plain flow matching
in `flow_matching.py`:

1. **The tops live in beam coordinates** (log pT, y, phi, log m), see
   `physics/beam_coords.py`. Every sample is an on-shell four-vector, and
   phi is treated as an angle: paths between noise and data go the short
   way round the circle, and phi is wrapped back into (-pi, pi] after every
   step. Mathematically this is flow matching on the space R x R x S^1 x R
   per top (a cylinder in (y, phi), times two ordinary lines), using its
   straight lines / great circles as the paths -- Riemannian flow matching
   in the sense of Chen & Lipman (arXiv:2302.03660) for this flat geometry.

2. **The velocity is exactly covariant** under the beam symmetry (boost
   along z: y -> y + beta; rotation about z: phi -> phi + alpha). The
   network never sees an absolute y or phi. Each top slot looks at the
   event's objects only through their position *relative to the slot's
   current (y, phi)* -- "where is this jet, seen from where the top is
   right now" -- and only outputs velocities, which are shifts. So if the
   whole event is boosted and rotated, the whole flow moves with it and
   every sample comes out boosted and rotated by the same amount.

3. **The starting noise moves with the event too.** phi starts uniform
   around the dilepton phi, and y starts as a Gaussian around the dilepton
   rapidity. Together with (2), this makes the distribution of samples
   transform exactly with the event (the standard result for equivariant
   flows: covariant base + covariant velocity => covariant samples, e.g.
   Koehler, Klein & Noe, arXiv:2006.02425).

Everything that sets the *scale* of the problem (pT, masses, b-tags, MET
magnitude, object counts) is invariant, so the network uses it freely.

How the pieces fit
------------------
    event -> CovariantParticleTransformer (run ONCE per event)
          -> per-object tokens + their (y, phi) + pooled embedding
    noise -> CovariantFlowDecoder (run at every ODE step)
          -> velocity for (log pT, y, phi, log m) of top and antitop
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hepsetreg.backbones.backbone_covariant import CovariantAttention, CovariantTransition, _pairwise_omega
from hepsetreg.backbones.flow_matching import SinusoidalTimeEmbedding
from hepsetreg.physics.beam_coords import beam_coords_to_four_vector, four_vector_to_beam_coords, wrap_angle

# column order of the flow state, per top: (log pT, y, phi, log m)
LOG_PT, RAPIDITY, PHI, LOG_MASS = 0, 1, 2, 3
N_SLOTS = 2  # slot 0 = top, slot 1 = antitop (same fixed order as EventDatasetSlot.py)


def wrap_phi_column(x: Tensor) -> Tensor:
    """Returns `x` (..., 4) with only its phi column wrapped into (-pi, pi]."""
    return torch.cat([x[..., :PHI], wrap_angle(x[..., PHI:PHI + 1]), x[..., PHI + 1:]], dim=-1)


def geodesic_path(x0: Tensor, x1: Tensor, t: Tensor):
    """The flow-matching training path from noise `x0` to data `x1`.

    Straight lines in log pT, y and log m; the shorter arc of the circle in
    phi. Returns the point `xt` at time `t` and the (constant) velocity along
    the path, which is what the network is trained to predict.
    """
    velocity = wrap_phi_column(x1 - x0)  # phi difference taken the short way round
    xt = wrap_phi_column(x0 + t * velocity)
    return xt, velocity


def relative_omega(slot_y, slot_cos, slot_sin, obj_y, obj_cos, obj_sin, obj_has_y):
    """omega[b, s, n] = (y_n - y_s, cos(phi_n - phi_s), sin(phi_n - phi_s)):
    where object n sits as seen from top slot s's current position. All three
    are unchanged by a common boost + rotation, so anything computed from them
    is too. Objects with no rapidity (MET) get y_n - y_s = 0 via `obj_has_y`.
    """
    dy = (obj_y.unsqueeze(1) - slot_y.unsqueeze(2)) * obj_has_y.unsqueeze(1).to(obj_y.dtype)
    cos_diff = obj_cos.unsqueeze(1) * slot_cos.unsqueeze(2) + obj_sin.unsqueeze(1) * slot_sin.unsqueeze(2)
    sin_diff = obj_sin.unsqueeze(1) * slot_cos.unsqueeze(2) - obj_cos.unsqueeze(1) * slot_sin.unsqueeze(2)
    return torch.stack([dy, cos_diff, sin_diff], dim=-1)  # (B, n_slots, n_objects, 3)


class CovariantCrossAttention(nn.Module):
    """The top slots attend to the event's objects. Same idea as
    `CovariantAttention` in backbone_covariant.py, but queries come from the
    slots and keys/values from the objects, and the relative position is the
    object as seen from the slot (`relative_omega`)."""

    def __init__(self, d_model: int, nhead: int):
        super().__init__()
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.norm_slots = nn.LayerNorm(d_model)
        self.norm_objects = nn.LayerNorm(d_model)
        self.rel_mlp = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_rel_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_rel_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, slots: Tensor, objects: Tensor, omega: Tensor, object_padding_mask: Tensor) -> Tensor:
        # slots: (B, S, D); objects: (B, N, D); omega: (B, S, N, 3); object_padding_mask: (B, N), True = pad
        batch_size, n_slots, _ = slots.shape
        n_objects = objects.shape[1]
        rel = self.rel_mlp(omega)  # (B, S, N, D)
        objects = self.norm_objects(objects)

        q = self.q_proj(self.norm_slots(slots)).view(batch_size, n_slots, self.nhead, self.d_head)
        k = self.k_proj(objects).view(batch_size, 1, n_objects, self.nhead, self.d_head)
        v = self.v_proj(objects).view(batch_size, 1, n_objects, self.nhead, self.d_head)
        k = k + self.k_rel_proj(rel).view(batch_size, n_slots, n_objects, self.nhead, self.d_head)
        v = v + self.v_rel_proj(rel).view(batch_size, n_slots, n_objects, self.nhead, self.d_head)

        logits = torch.einsum("bshc,bsnhc->bhsn", q, k) / (self.d_head**0.5)
        logits = logits.masked_fill(object_padding_mask.view(batch_size, 1, 1, n_objects), float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhsn,bsnhc->bshc", attn, v).reshape(batch_size, n_slots, -1)
        return self.out_proj(out)


class CovariantDecoderBlock(nn.Module):
    """One decoder block: add the (time + event) conditioning, attend to the
    event's objects, let top and antitop attend to each other, then an MLP.
    The slots' (y, phi) are fixed inside one velocity evaluation, so -- unlike
    the encoder's blocks -- nothing covariant is updated here."""

    def __init__(self, d_model: int, nhead: int):
        super().__init__()
        self.cond_proj = nn.Linear(d_model, d_model)
        self.cross_attn = CovariantCrossAttention(d_model, nhead)
        self.self_attn = CovariantAttention(d_model, nhead)
        self.transition = CovariantTransition(d_model)

    def forward(self, slots, cond, slot_omega, object_omega, objects, object_padding_mask):
        no_padding = torch.zeros(slots.shape[:2], dtype=torch.bool, device=slots.device)
        slots = slots + self.cond_proj(cond).unsqueeze(1)
        slots = slots + self.cross_attn(slots, objects, object_omega, object_padding_mask)
        slots = slots + self.self_attn(slots, slot_omega, no_padding)
        slots = slots + self.transition(slots)
        return slots


class CovariantFlowDecoder(nn.Module):
    """The velocity field v(x_t, t | event) for the two top slots.

    Input per slot: only its invariant coordinates (standardised log pT and
    log m) plus a top/antitop label. Its (y, phi) enter only through relative
    positions (`relative_omega`, `_pairwise_omega`). Output: one velocity per
    coordinate. The y and phi velocities are shifts, and they are computed
    from invariants only, which is what makes the flow covariant.
    """

    def __init__(self, d_model: int = 64, nhead: int = 4, num_blocks: int = 3, n_global_features: int = 0):
        super().__init__()
        self.slot_in = nn.Linear(2, d_model)
        self.slot_embedding = nn.Embedding(N_SLOTS, d_model)
        self.time_embed = SinusoidalTimeEmbedding(d_model)
        self.time_proj = nn.Linear(d_model, d_model)
        self.event_proj = nn.Linear(d_model + n_global_features, d_model)
        self.met_in = nn.Linear(1, d_model)
        self.met_type = nn.Parameter(torch.zeros(d_model))
        self.blocks = nn.ModuleList([CovariantDecoderBlock(d_model, nhead) for _ in range(num_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4))

    def forward(self, xt: Tensor, t: Tensor, context: Dict[str, Tensor]) -> Tensor:
        # xt: (B, 2, 4) flow state; t: (B, 1); context: see CovariantTopFlow.encode()
        batch_size = xt.shape[0]
        slot_ids = torch.arange(N_SLOTS, device=xt.device)
        slots = self.slot_in(xt[..., [LOG_PT, LOG_MASS]]) + self.slot_embedding(slot_ids)

        cond = self.time_proj(self.time_embed(t)) + self.event_proj(
            torch.cat([context["pooled"], context["global_invariant"]], dim=-1)
        )

        # MET joins the encoder's objects as one extra token: an invariant
        # magnitude plus a phi (it has no rapidity, see relative_omega).
        met_token = self.met_in(torch.log1p(context["met"]).unsqueeze(-1)) + self.met_type
        objects = torch.cat([context["tokens"], met_token.unsqueeze(1)], dim=1)
        ones = torch.ones(batch_size, 1, dtype=torch.bool, device=xt.device)
        object_padding_mask = ~torch.cat([context["valid_mask"], ones], dim=1)
        obj_y = torch.cat([context["y"], torch.zeros_like(context["met"]).unsqueeze(1)], dim=1)
        obj_cos = torch.cat([context["cos_phi"], context["met_cos_phi"].unsqueeze(1)], dim=1)
        obj_sin = torch.cat([context["sin_phi"], context["met_sin_phi"].unsqueeze(1)], dim=1)
        obj_has_y = torch.cat([context["valid_mask"], ~ones], dim=1)

        slot_y = xt[..., RAPIDITY]
        slot_cos, slot_sin = torch.cos(xt[..., PHI]), torch.sin(xt[..., PHI])
        object_omega = relative_omega(slot_y, slot_cos, slot_sin, obj_y, obj_cos, obj_sin, obj_has_y)
        slot_omega = _pairwise_omega(slot_y, slot_cos, slot_sin)

        for block in self.blocks:
            slots = block(slots, cond, slot_omega, object_omega, objects, object_padding_mask)
        return self.out(slots)  # (B, 2, 4)


class CovariantTopFlow(nn.Module):
    """Encoder + covariant flow decoder, plus the flow-matching loss and the
    ODE sampler. Works on the batches `SlotEventDataset(...,
    keep_unscaled_data=True)` produces.

    Parameters
    ----------
    encoder : CovariantParticleTransformer
    decoder : CovariantFlowDecoder
    global_invariant_idx : list of int
        Columns of the (z-scored) "global" batch tensor that are unchanged by
        a boost/rotation (object counts, MET magnitude, ...). Never MET phi.
    met_idx, met_phi_idx : int
        Columns of "global_unscaled" holding the MET magnitude and phi.
    base_y_width : float
        Width of the starting Gaussian in rapidity, around the dilepton rapidity.
    """

    def __init__(self, encoder, decoder, global_invariant_idx, met_idx, met_phi_idx, base_y_width=1.0):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.global_invariant_idx = list(global_invariant_idx)
        self.met_idx = met_idx
        self.met_phi_idx = met_phi_idx
        self.base_y_width = base_y_width
        # mean/std of (log pT, log m) of the tops, set from the training set
        # with set_scaling(). Buffers, so they're saved in the checkpoint.
        self.register_buffer("invariant_mean", torch.zeros(2))
        self.register_buffer("invariant_std", torch.ones(2))

    def set_scaling(self, target_four_vectors: Tensor):
        """Fits the (log pT, log m) standardisation on the training targets (N, 2, 4)."""
        coords = four_vector_to_beam_coords(target_four_vectors.double())[..., [LOG_PT, LOG_MASS]].reshape(-1, 2)
        self.invariant_mean.copy_(coords.mean(dim=0))
        self.invariant_std.copy_(coords.std(dim=0))

    # ---- coordinates -------------------------------------------------------

    def to_flow_coords(self, four_vectors: Tensor) -> Tensor:
        """(..., 4) four-vectors -> flow state: standardised log pT and log m;
        y and phi left as they are (scaling them would be fine too, but
        leaving them alone keeps "a boost is a shift in y" literally true)."""
        coords = four_vector_to_beam_coords(four_vectors)
        log_pt = (coords[..., LOG_PT] - self.invariant_mean[0]) / self.invariant_std[0]
        log_mass = (coords[..., LOG_MASS] - self.invariant_mean[1]) / self.invariant_std[1]
        return torch.stack([log_pt, coords[..., RAPIDITY], coords[..., PHI], log_mass], dim=-1)

    def from_flow_coords(self, x: Tensor) -> Tensor:
        log_pt = x[..., LOG_PT] * self.invariant_std[0] + self.invariant_mean[0]
        log_mass = x[..., LOG_MASS] * self.invariant_std[1] + self.invariant_mean[1]
        coords = torch.stack([log_pt, x[..., RAPIDITY], x[..., PHI], log_mass], dim=-1)
        return beam_coords_to_four_vector(coords)

    # ---- event encoding (once per event) -----------------------------------

    def encode(self, batch) -> Dict[str, Tensor]:
        pooled, tokens, valid_mask, covariant = self.encoder(batch, return_tokens=True)

        # the dilepton system: an anchor for the starting noise that moves
        # with the event (exactly two leptons per event in this dataset)
        leptons = batch["lepton_unscaled"][..., self.encoder.lepton_four_vector_idx]
        dilepton = four_vector_to_beam_coords(leptons.sum(dim=1))

        global_unscaled = batch["global_unscaled"]
        met_phi = global_unscaled[:, self.met_phi_idx]
        return {
            "pooled": pooled,
            "tokens": tokens,
            "valid_mask": valid_mask,
            "y": covariant["rapidity"],
            "cos_phi": covariant["cos_phi"],
            "sin_phi": covariant["sin_phi"],
            "global_invariant": batch["global"][:, self.global_invariant_idx],
            "met": global_unscaled[:, self.met_idx],
            "met_cos_phi": torch.cos(met_phi),
            "met_sin_phi": torch.sin(met_phi),
            "anchor_y": dilepton[:, RAPIDITY],
            "anchor_phi": dilepton[:, PHI],
        }

    def sample_base(self, context: Dict[str, Tensor]) -> Tensor:
        """Starting noise (B, 2, 4): standard normal in the standardised
        log pT / log m; Gaussian in y around the dilepton rapidity; uniform
        in phi (written as dilepton phi + a uniform angle, which is still
        uniform, but means a rotated event gets exactly rotated noise)."""
        anchor_y = context["anchor_y"]
        normal = torch.randn(anchor_y.shape[0], N_SLOTS, 3, device=anchor_y.device, dtype=anchor_y.dtype)
        uniform = (torch.rand(anchor_y.shape[0], N_SLOTS, device=anchor_y.device, dtype=anchor_y.dtype) * 2 - 1) * math.pi
        y = anchor_y.unsqueeze(1) + self.base_y_width * normal[..., 1]
        phi = wrap_angle(context["anchor_phi"].unsqueeze(1) + uniform)
        return torch.stack([normal[..., 0], y, phi, normal[..., 2]], dim=-1)

    # ---- training ----------------------------------------------------------

    def loss(self, batch) -> Tensor:
        context = self.encode(batch)
        x1 = self.to_flow_coords(batch["target_unscaled"])
        x0 = self.sample_base(context)
        t = torch.rand(x1.shape[0], 1, 1, device=x1.device, dtype=x1.dtype)
        xt, target_velocity = geodesic_path(x0, x1, t)
        # .to(): under bf16-mixed precision the network output is bf16; compare in full precision
        velocity = self.decoder(xt, t.view(-1, 1), context).to(target_velocity.dtype)
        return F.mse_loss(velocity, target_velocity)

    # ---- sampling ----------------------------------------------------------

    @torch.no_grad()
    def sample(self, batch, n_steps: int = 50, n_samples: int = 1) -> Tensor:
        """Midpoint-method ODE integration from noise to data, wrapping phi
        after every step. Returns four-vectors of shape (B, n_samples, 2, 4)."""
        context = self.encode(batch)
        batch_size = context["anchor_y"].shape[0]
        # repeat every event n_samples times, consecutively (event 0 x n, event 1 x n, ...)
        context = {key: value.repeat_interleave(n_samples, dim=0) for key, value in context.items()}

        x = self.sample_base(context)
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t = torch.full((x.shape[0], 1), step * dt, device=x.device, dtype=x.dtype)
            v1 = self.decoder(x, t, context).to(x.dtype)
            x_half = wrap_phi_column(x + 0.5 * dt * v1)
            v2 = self.decoder(x_half, t + 0.5 * dt, context).to(x.dtype)
            x = wrap_phi_column(x + dt * v2)

        return self.from_flow_coords(x).reshape(batch_size, n_samples, N_SLOTS, 4)
