"""
"Beam coordinates" for an on-shell particle: (log pT, rapidity y, phi, log m)
instead of (px, py, pz, E).

Why these coordinates: at a hadron collider the symmetry left over once the
beam axis is fixed is a longitudinal boost (y -> y + beta) and a rotation
about the beam (phi -> phi + alpha). In these coordinates both act as plain
SHIFTS, and pT and m don't change at all. That makes it easy to build a
network whose output moves exactly with the event when the event is boosted
or rotated (see backbones/covariant_flow.py).

They also keep every particle on its mass shell: any (log pT, y, phi, log m)
turns back into a four-vector with E^2 - p^2 = m^2 exactly, which is not
true of an average of (px, py, pz, E) predictions.

phi is an angle, so it is kept in (-pi, pi] and differences of phi always go
"the short way round" (see `wrap_angle`).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

# small floor so log(pT) and log(m) never see exactly zero
_EPS = 1e-6


def wrap_angle(angle: Tensor) -> Tensor:
    """Maps any angle into (-pi, pi]. Used after every step that changes phi,
    and on phi differences so they take the shorter way round the circle."""
    return angle - 2 * math.pi * torch.floor((angle + math.pi) / (2 * math.pi))


def four_vector_to_beam_coords(four_vector: Tensor) -> Tensor:
    """(..., 4) in (px, py, pz, E) order -> (..., 4) in (log pT, y, phi, log m) order."""
    px, py, pz, e = four_vector.unbind(dim=-1)
    pt = torch.sqrt(px**2 + py**2).clamp(min=_EPS)
    mass = torch.sqrt((e**2 - px**2 - py**2 - pz**2).clamp(min=_EPS**2))
    # rapidity via asinh(pz / mT) rather than 0.5*log((E+pz)/(E-pz)):
    # same value, but no cancellation in (E - pz) for very forward particles
    transverse_mass = torch.sqrt(pt**2 + mass**2)
    rapidity = torch.asinh(pz / transverse_mass)
    phi = torch.atan2(py, px)
    return torch.stack([torch.log(pt), rapidity, phi, torch.log(mass)], dim=-1)


def beam_coords_to_four_vector(coords: Tensor) -> Tensor:
    """(..., 4) in (log pT, y, phi, log m) order -> (..., 4) in (px, py, pz, E) order."""
    log_pt, rapidity, phi, log_mass = coords.unbind(dim=-1)
    pt = torch.exp(log_pt)
    transverse_mass = torch.sqrt(pt**2 + torch.exp(2 * log_mass))
    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    pz = transverse_mass * torch.sinh(rapidity)
    e = transverse_mass * torch.cosh(rapidity)
    return torch.stack([px, py, pz, e], dim=-1)
