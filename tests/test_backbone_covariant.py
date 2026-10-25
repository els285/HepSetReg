"""The property that matters for CovariantParticleTransformer: applying a
longitudinal boost + azimuthal rotation to every object in an event (the
residual symmetry of hadron-collider final states) must leave the pooled
output exactly unchanged, since it's built entirely from invariant
quantities. That's checked directly, not just inferred from the code.

Test batches use a simple raw-feature layout of (px, py, pz, E, *extra)
columns, matching the `jet_unscaled`/`lepton_unscaled` tensors
`EventDataset(..., keep_unscaled_data=True)` actually produces -- the real
config-driven column order is resolved by `four_vector_idx()`, exercised
separately below.
"""

import pytest
import torch

from hepsetreg.backbones.backbone_covariant import (
    CovariantParticleTransformer,
    apply_beam_symmetry_transform,
    four_vector_idx,
)

FOUR_VECTOR_IDX = [0, 1, 2, 3]


def _random_four_vectors(batch_size, n_obj, seed=0, min_mass=0.0):
    g = torch.Generator().manual_seed(seed)
    pt = torch.rand(batch_size, n_obj, generator=g) * 100.0 + 5.0
    # Clamped to a physically realistic detector-acceptance range (real jets
    # rarely exceed |eta| ~ 3): at float32 precision, computing mass^2 as
    # e**2 - px**2 - py**2 - pz**2 (as both `apply_beam_symmetry_transform`
    # and `_kinematics` do, matching the paper) is a catastrophic
    # cancellation of two large near-equal numbers once eta's tail reaches
    # ~5 -- an artifact of representing ultra-forward objects in float32,
    # not of the invariance this test is checking.
    eta = (torch.randn(batch_size, n_obj, generator=g) * 1.5).clamp(-3.0, 3.0)
    phi = (torch.rand(batch_size, n_obj, generator=g) * 2 - 1) * torch.pi
    mass = torch.rand(batch_size, n_obj, generator=g) * 5.0 + min_mass

    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    pz = pt * torch.sinh(eta)
    e = torch.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return torch.stack([px, py, pz, e], dim=-1)


def _random_batch(batch_size=4, n_jets=6, n_leptons=1, seed=0, n_extra=0):
    jets = _random_four_vectors(batch_size, n_jets, seed=seed)
    leptons = _random_four_vectors(batch_size, n_leptons, seed=seed + 2)
    if n_extra:
        g = torch.Generator().manual_seed(seed + 10)
        jets = torch.cat([jets, torch.randn(batch_size, n_jets, n_extra, generator=g)], dim=-1)
        leptons = torch.cat([leptons, torch.randn(batch_size, n_leptons, n_extra, generator=g)], dim=-1)

    jet_mask = torch.zeros(batch_size, n_jets, dtype=torch.bool)
    g = torch.Generator().manual_seed(seed + 1)
    n_real = torch.randint(1, n_jets + 1, (batch_size,), generator=g)
    for i, n in enumerate(n_real.tolist()):
        jet_mask[i, :n] = True
    lepton_mask = torch.ones(batch_size, n_leptons, dtype=torch.bool)

    return {
        "jet_unscaled": jets, "jet_mask": jet_mask,
        "lepton_unscaled": leptons, "lepton_mask": lepton_mask,
    }


def _build_backbone(pooling="mean", n_extra=0):
    backbone = CovariantParticleTransformer(
        jet_four_vector_idx=FOUR_VECTOR_IDX, lepton_four_vector_idx=FOUR_VECTOR_IDX,
        jet_extra_idx=list(range(4, 4 + n_extra)), lepton_extra_idx=list(range(4, 4 + n_extra)),
        d_model=16, nhead=4, num_blocks=2, pooling=pooling,
    )
    backbone.eval()
    return backbone


def _apply_transform(batch, delta_rapidity, delta_phi):
    transformed = dict(batch)
    for key in ("jet_unscaled", "lepton_unscaled"):
        fv, extra = batch[key][..., :4], batch[key][..., 4:]
        transformed[key] = torch.cat([apply_beam_symmetry_transform(fv, delta_rapidity, delta_phi), extra], dim=-1)
    return transformed


@pytest.mark.parametrize("pooling", ["mean", "attention"])
def test_boost_and_rotation_invariance(pooling):
    backbone = _build_backbone(pooling=pooling)
    batch = _random_batch(batch_size=4, n_jets=6)

    with torch.no_grad():
        pooled_a = backbone(batch)

    # One random longitudinal boost + azimuthal rotation *per event*, applied
    # identically to every object in that event -- exactly the transform two
    # different (equally valid) lab-frame views of the same collision differ by.
    g = torch.Generator().manual_seed(123)
    delta_rapidity = torch.rand(4, 1, generator=g) * 4 - 2  # per-event, broadcasts over objects
    delta_phi = (torch.rand(4, 1, generator=g) * 2 - 1) * torch.pi

    with torch.no_grad():
        pooled_b = backbone(_apply_transform(batch, delta_rapidity, delta_phi))

    # Looser than the other (purely structural) invariance checks below:
    # this one recomputes rapidity/phi from a reconstructed four-vector after
    # a real boost, which accumulates ordinary float32 rounding across two
    # attention blocks on top of the exact invariance the architecture
    # guarantees -- still three orders of magnitude tighter than the signal.
    torch.testing.assert_close(pooled_a, pooled_b, atol=2e-3, rtol=1e-2)


def test_boost_and_rotation_invariance_with_extra_features():
    backbone = _build_backbone(pooling="attention", n_extra=2)
    batch = _random_batch(batch_size=3, n_jets=5, n_extra=2)

    with torch.no_grad():
        pooled_a = backbone(batch)

    g = torch.Generator().manual_seed(7)
    delta_rapidity = torch.rand(3, 1, generator=g) * 3 - 1.5
    delta_phi = torch.rand(3, 1, generator=g) * 2 * torch.pi

    with torch.no_grad():
        pooled_b = backbone(_apply_transform(batch, delta_rapidity, delta_phi))

    torch.testing.assert_close(pooled_a, pooled_b, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("pooling", ["mean", "attention"])
def test_extra_padding_does_not_change_output(pooling):
    backbone = _build_backbone(pooling=pooling)
    batch = _random_batch(batch_size=3, n_jets=6)
    with torch.no_grad():
        pooled_a = backbone(batch)

    extra_pad = 4
    wide = dict(batch)
    wide["jet_unscaled"] = torch.cat([batch["jet_unscaled"], torch.randn(3, extra_pad, 4) * 10.0], dim=1)
    wide["jet_mask"] = torch.cat([batch["jet_mask"], torch.zeros(3, extra_pad, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        pooled_b = backbone(wide)

    torch.testing.assert_close(pooled_a, pooled_b, atol=1e-4, rtol=1e-3)


def test_permutation_invariance_within_object_group():
    backbone = _build_backbone(pooling="mean")
    n_jets = 5
    jets = _random_four_vectors(2, n_jets, seed=1)
    jet_mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
    leptons = _random_four_vectors(2, 1, seed=2)
    lepton_mask = torch.ones(2, 1, dtype=torch.bool)

    batch = {"jet_unscaled": jets, "jet_mask": jet_mask, "lepton_unscaled": leptons, "lepton_mask": lepton_mask}
    with torch.no_grad():
        out_a = backbone(batch)

    perm = torch.randperm(n_jets)
    permuted = {
        "jet_unscaled": jets[:, perm], "jet_mask": jet_mask[:, perm],
        "lepton_unscaled": leptons, "lepton_mask": lepton_mask,
    }
    with torch.no_grad():
        out_b = backbone(permuted)

    torch.testing.assert_close(out_a, out_b, atol=1e-4, rtol=1e-3)


def test_all_padding_event_raises():
    backbone = _build_backbone()
    batch = _random_batch(batch_size=1, n_jets=3, n_leptons=1)
    batch["jet_mask"] = torch.zeros_like(batch["jet_mask"])
    batch["lepton_mask"] = torch.zeros_like(batch["lepton_mask"])
    with pytest.raises(ValueError):
        backbone(batch)


def test_d_model_must_be_divisible_by_nhead():
    with pytest.raises(ValueError):
        CovariantParticleTransformer(FOUR_VECTOR_IDX, FOUR_VECTOR_IDX, d_model=17, nhead=4)


def test_cls_pooling_is_rejected():
    with pytest.raises(ValueError):
        CovariantParticleTransformer(FOUR_VECTOR_IDX, FOUR_VECTOR_IDX, d_model=16, nhead=4, pooling="cls")


def test_four_vector_idx_reports_missing_fields():
    with pytest.raises(KeyError):
        four_vector_idx(["jet_pt", "jet_eta", "jet_phi"], "jet_px", "jet_py", "jet_pz", "jet_e")


def test_four_vector_idx_matches_config_style_feature_order():
    features = ["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_m", "jet_px", "jet_py", "jet_pz", "jet_bTag"]
    assert four_vector_idx(features, "jet_px", "jet_py", "jet_pz", "jet_e") == [5, 6, 7, 3]
