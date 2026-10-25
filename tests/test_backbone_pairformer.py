"""Mirrors test_backbone.py's invariance checks for PairformerBackbone (over
the global/jet/lepton batch dict EventDatasetBase produces), plus
shape/finiteness checks for the triangle-attention path and the optional
explicit pairwise-features input."""

import pytest
import torch

from hepsetreg.backbones.backbone_pairformer import PairformerBackbone

N_GLOBAL, N_JET, N_LEPTON = 3, 4, 3


def _random_batch(batch_size=3, n_jets=6, n_leptons=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    global_feat = torch.randn(batch_size, N_GLOBAL, generator=g)
    jets = torch.randn(batch_size, n_jets, N_JET, generator=g)
    jet_mask = torch.zeros(batch_size, n_jets, dtype=torch.bool)
    n_real = torch.randint(1, n_jets + 1, (batch_size,), generator=g)
    for i, n in enumerate(n_real.tolist()):
        jet_mask[i, :n] = True
    leptons = torch.randn(batch_size, n_leptons, N_LEPTON, generator=g)
    lepton_mask = torch.ones(batch_size, n_leptons, dtype=torch.bool)
    return {
        "global": global_feat, "jet": jets, "jet_mask": jet_mask,
        "lepton": leptons, "lepton_mask": lepton_mask,
    }


def _build_backbone(pooling="mean", use_triangle_attention=False, pairwise_feature_dim=0):
    backbone = PairformerBackbone(
        n_global_features=N_GLOBAL, n_jet_features=N_JET, n_lepton_features=N_LEPTON,
        d_model=16, d_pair=8, nhead_single=4, nhead_pair=2, num_blocks=2,
        pooling=pooling, use_triangle_attention=use_triangle_attention,
        pairwise_feature_dim=pairwise_feature_dim,
    )
    backbone.eval()
    return backbone


@pytest.mark.parametrize("pooling", ["mean", "attention"])
@pytest.mark.parametrize("use_triangle_attention", [False, True])
def test_extra_padding_does_not_change_output(pooling, use_triangle_attention):
    backbone = _build_backbone(pooling=pooling, use_triangle_attention=use_triangle_attention)
    batch = _random_batch(batch_size=3, n_jets=6)
    with torch.no_grad():
        pooled_a = backbone(batch)

    extra_pad = 4
    wide = dict(batch)
    wide["jet"] = torch.cat([batch["jet"], torch.randn(3, extra_pad, N_JET)], dim=1)
    wide["jet_mask"] = torch.cat([batch["jet_mask"], torch.zeros(3, extra_pad, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        pooled_b = backbone(wide)

    torch.testing.assert_close(pooled_a, pooled_b, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("pooling", ["mean", "attention"])
def test_permutation_invariance_within_object_group(pooling):
    backbone = _build_backbone(pooling=pooling)
    n_jets = 5
    batch = _random_batch(batch_size=2, n_jets=n_jets)
    with torch.no_grad():
        out_a = backbone(batch)

    perm = torch.randperm(n_jets)
    permuted = dict(batch)
    permuted["jet"] = batch["jet"][:, perm]
    permuted["jet_mask"] = batch["jet_mask"][:, perm]
    with torch.no_grad():
        out_b = backbone(permuted)

    torch.testing.assert_close(out_a, out_b, atol=1e-4, rtol=1e-3)


def test_pairwise_features_are_used():
    backbone = _build_backbone(pairwise_feature_dim=2)
    batch = _random_batch(batch_size=2, n_jets=4)
    n_tok = 1 + 4 + 1  # global + jets + leptons

    pairwise_a = torch.zeros(2, n_tok, n_tok, 2)
    pairwise_b = torch.randn(2, n_tok, n_tok, 2)

    with torch.no_grad():
        out_a = backbone(batch, pairwise_features=pairwise_a)
        out_b = backbone(batch, pairwise_features=pairwise_b)

    assert not torch.allclose(out_a, out_b)


def test_pairwise_features_required_when_configured():
    backbone = _build_backbone(pairwise_feature_dim=3)
    batch = _random_batch(batch_size=2, n_jets=3)
    with pytest.raises(ValueError):
        backbone(batch)


def test_d_model_must_be_divisible_by_nhead_single():
    with pytest.raises(ValueError):
        PairformerBackbone(
            n_global_features=N_GLOBAL, n_jet_features=N_JET, n_lepton_features=N_LEPTON,
            d_model=17, d_pair=8, nhead_single=4,
        )


def test_cls_pooling_is_rejected():
    with pytest.raises(ValueError):
        PairformerBackbone(
            n_global_features=N_GLOBAL, n_jet_features=N_JET, n_lepton_features=N_LEPTON,
            d_model=16, d_pair=8, nhead_single=4, pooling="cls",
        )


def test_output_is_finite_with_triangle_attention():
    backbone = _build_backbone(pooling="mean", use_triangle_attention=True)
    batch = _random_batch(batch_size=4, n_jets=7)

    pooled = backbone(batch)
    assert torch.isfinite(pooled).all()
    assert pooled.shape == (4, 16)
