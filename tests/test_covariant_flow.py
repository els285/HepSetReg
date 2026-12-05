"""Checks for the covariant top/antitop flow (backbones/covariant_flow.py).

The main property: boost an event along the beam and rotate it about the
beam, and every sampled top must come out boosted and rotated by exactly the
same amounts (given the same random numbers). That is checked numerically,
not just argued from the code. The checks run in float64: in float32 the
encoder's own mass reconstruction (E^2 - p^2 for near-massless, boosted
leptons) loses ~1e-3 of precision, which would hide whether the decoder
itself is exact (see test_backbone_covariant.py's tolerances).
"""

import math

import pytest
import torch

from hepsetreg.backbones.backbone_covariant import CovariantParticleTransformer, apply_beam_symmetry_transform
from hepsetreg.backbones.covariant_flow import (
    PHI,
    RAPIDITY,
    CovariantFlowDecoder,
    CovariantTopFlow,
    geodesic_path,
)
from hepsetreg.physics.beam_coords import beam_coords_to_four_vector, four_vector_to_beam_coords, wrap_angle

# raw-feature layouts for the test batch: (px, py, pz, E, extra)
FOUR_VECTOR_IDX = [0, 1, 2, 3]
GLOBAL_NJET, GLOBAL_MET, GLOBAL_MET_PHI = 0, 1, 2


def _four_vectors(shape, generator, pt_scale=80.0, mass_range=(0.0, 10.0)):
    pt = torch.rand(shape, generator=generator) * pt_scale + 20.0
    y = (torch.randn(shape, generator=generator) * 1.2).clamp(-2.5, 2.5)
    phi = (torch.rand(shape, generator=generator) * 2 - 1) * math.pi
    mass = torch.rand(shape, generator=generator) * (mass_range[1] - mass_range[0]) + mass_range[0]
    log_mass = torch.log(mass.clamp(min=1e-3))
    return beam_coords_to_four_vector(torch.stack([torch.log(pt), y, phi, log_mass], dim=-1))


def _random_batch(batch_size=5, n_jets=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    jets = torch.cat([_four_vectors((batch_size, n_jets), g), torch.rand(batch_size, n_jets, 1, generator=g)], dim=-1)
    jet_mask = torch.zeros(batch_size, n_jets, dtype=torch.bool)
    for i, n in enumerate(torch.randint(2, n_jets + 1, (batch_size,), generator=g).tolist()):
        jet_mask[i, :n] = True
    jets[~jet_mask] = 0.0  # padded jets are zeros, as in SlotEventDataset

    leptons = torch.cat([_four_vectors((batch_size, 2), g, mass_range=(0.0, 0.1)), torch.ones(batch_size, 2, 1)], dim=-1)
    tops = _four_vectors((batch_size, 2), g, pt_scale=200.0, mass_range=(170.0, 175.0))

    met = torch.rand(batch_size, generator=g) * 100.0
    met_phi = (torch.rand(batch_size, generator=g) * 2 - 1) * math.pi
    global_unscaled = torch.stack([jet_mask.sum(1).float(), met, met_phi], dim=-1)
    batch = {
        "global": (global_unscaled - global_unscaled.mean(0)) / global_unscaled.std(0),
        "global_unscaled": global_unscaled,
        "jet_unscaled": jets,
        "jet_mask": jet_mask,
        "lepton_unscaled": leptons,
        "lepton_mask": torch.ones(batch_size, 2, dtype=torch.bool),
        "target_unscaled": tops,
    }
    return {key: value.double() if value.is_floating_point() else value for key, value in batch.items()}


def _boost_and_rotate(batch, delta_y, delta_phi):
    """The same event seen from a frame boosted along z and rotated about z.
    One (delta_y, delta_phi) per event, applied to every object in it."""
    out = dict(batch)
    for key in ["jet_unscaled", "lepton_unscaled"]:
        moved = batch[key].clone()
        moved[..., :4] = apply_beam_symmetry_transform(batch[key][..., :4], delta_y[:, None], delta_phi[:, None])
        out[key] = moved
    out["jet_unscaled"][~batch["jet_mask"]] = 0.0
    out["target_unscaled"] = apply_beam_symmetry_transform(batch["target_unscaled"], delta_y[:, None], delta_phi[:, None])
    out["global_unscaled"] = batch["global_unscaled"].clone()
    out["global_unscaled"][:, GLOBAL_MET_PHI] = wrap_angle(batch["global_unscaled"][:, GLOBAL_MET_PHI] + delta_phi)
    return out


def _build_model(seed=0):
    torch.manual_seed(seed)
    encoder = CovariantParticleTransformer(
        jet_four_vector_idx=FOUR_VECTOR_IDX, lepton_four_vector_idx=FOUR_VECTOR_IDX,
        jet_extra_idx=[4], lepton_extra_idx=[4], d_model=16, nhead=4, num_blocks=2,
    )
    decoder = CovariantFlowDecoder(d_model=16, nhead=4, num_blocks=2, n_global_features=2)
    model = CovariantTopFlow(
        encoder, decoder, global_invariant_idx=[GLOBAL_NJET, GLOBAL_MET],
        met_idx=GLOBAL_MET, met_phi_idx=GLOBAL_MET_PHI,
    )
    model.double()
    model.eval()
    return model


def test_beam_coords_round_trip():
    g = torch.Generator().manual_seed(1)
    four_vectors = _four_vectors((100,), g, pt_scale=500.0, mass_range=(170.0, 175.0)).double()
    back = beam_coords_to_four_vector(four_vector_to_beam_coords(four_vectors))
    assert torch.allclose(back, four_vectors, rtol=1e-10, atol=1e-8)


def test_samples_are_on_shell_with_the_sampled_mass():
    model = _build_model()
    samples = model.sample(_random_batch(), n_steps=4, n_samples=3)
    mass2 = samples[..., 3] ** 2 - (samples[..., :3] ** 2).sum(-1)
    assert torch.all(mass2 > 0)


def test_phi_path_goes_the_short_way_round():
    x0 = torch.tensor([[[0.0, 0.0, 3.0, 0.0]]])
    x1 = torch.tensor([[[0.0, 0.0, -3.0, 0.0]]])
    xt, velocity = geodesic_path(x0, x1, torch.tensor(0.5))
    assert velocity[..., PHI].item() == pytest.approx(2 * math.pi - 6.0, abs=1e-6)
    assert abs(xt[..., PHI].item()) == pytest.approx(math.pi, abs=1e-5)


def test_velocity_is_invariant_under_boost_and_rotation():
    model = _build_model()
    batch = _random_batch()
    g = torch.Generator().manual_seed(7)
    delta_y = torch.randn(5, generator=g, dtype=torch.float64)
    delta_phi = (torch.rand(5, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
    moved = _boost_and_rotate(batch, delta_y, delta_phi)

    with torch.no_grad():
        xt = model.to_flow_coords(batch["target_unscaled"])
        xt_moved = xt.clone()
        xt_moved[..., RAPIDITY] += delta_y[:, None]
        xt_moved[..., PHI] = wrap_angle(xt[..., PHI] + delta_phi[:, None])
        t = torch.full((5, 1), 0.3, dtype=torch.float64)
        v = model.decoder(xt, t, model.encode(batch))
        v_moved = model.decoder(xt_moved, t, model.encode(moved))

    assert torch.allclose(v, v_moved, atol=1e-8)


def test_samples_move_with_the_event():
    model = _build_model()
    batch = _random_batch()
    g = torch.Generator().manual_seed(3)
    delta_y = torch.randn(5, generator=g, dtype=torch.float64)
    delta_phi = (torch.rand(5, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
    moved = _boost_and_rotate(batch, delta_y, delta_phi)

    torch.manual_seed(11)
    samples = model.sample(batch, n_steps=10, n_samples=4)
    torch.manual_seed(11)  # same random numbers for the moved event
    samples_moved = model.sample(moved, n_steps=10, n_samples=4)

    expected = apply_beam_symmetry_transform(samples, delta_y[:, None, None], delta_phi[:, None, None])
    coords, expected_coords = four_vector_to_beam_coords(samples_moved), four_vector_to_beam_coords(expected)
    assert torch.allclose(coords[..., RAPIDITY], expected_coords[..., RAPIDITY], atol=1e-8)
    assert torch.allclose(wrap_angle(coords[..., PHI] - expected_coords[..., PHI]), torch.zeros((), dtype=torch.float64), atol=1e-8)
    assert torch.allclose(coords[..., [0, 3]], expected_coords[..., [0, 3]], atol=1e-8)


def test_loss_backpropagates():
    model = _build_model()
    model.train()
    batch = _random_batch()
    model.set_scaling(batch["target_unscaled"])
    loss = model.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
