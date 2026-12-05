# Extensions to the covariant top flow

Ideas for extending `run_slot_flow_covariant.py` (see `backbones/covariant_flow.py`).
They are ordered roughly by how much they add relative to how much work they take.

| # | Extension | What it adds | Effort |
|---|---|---|---|
| 1 | Geometric MSE head | Point-estimate baseline in the same coordinates | Small |
| 2 | Start the flow from the MSE prediction | Fewer steps, better multimodal events | Small |
| 3 | Symmetry-breaking ablations | Measures what the equivariance buys | Small |
| 4 | Curved mass-shell geometry (hyperboloid) | Genuinely curved Riemannian flow; boosts as paths | Medium |
| 5 | tt̄-system coordinates (sphere) | m_tt̄ and the scattering angle as direct coordinates | Medium |
| 6 | Few-step sampling | Faster inference | Medium |
| 7 | Measurement-level evaluation | Links to paper 1 (unfolding, SMEFT fits) | Medium |
| 8 | Neutrino rings | Samples that agree exactly with the measured leptons | Large |
| 9 | Other processes | Shows the method is general | Medium per process |

---

## 1. Geometric MSE head
**What:** a point-regression head that predicts each top in the same
(log pT, y, φ, log m) coordinates. Use an angle loss (1 − cos Δφ) for φ and
MSE for the rest.
**Why:** it's the fair point-estimate baseline. Its predictions are on-shell,
and it doesn't average φ across the ±π boundary. It's covariant if it reads
the encoder's relative positions, as the decoder does.
**Test:** compare with `run_slot_model.py` (MSE on px, py, pz, E): top-mass
peak, m_tt̄ and pT resolution.

## 2. Start the flow from the MSE prediction
**What:** replace the starting noise with noise centred on the head's
prediction from (1): a narrow spread in φ and Gaussians elsewhere.
**Why:** the flow only has to learn the spread around the regression, not the
whole answer. That should mean fewer ODE steps and cleaner multimodal
events. It stays equivariant, because the prediction moves with the event.
**Test:** quality against the number of steps (5, 10, 20, 50), compared with
the current noise start.

## 3. Symmetry-breaking ablations ("virtues and vices")
**What:** switches that break the symmetry on purpose:
- feed each top's absolute y to the decoder (the detector acceptance in η is
  not boost-symmetric);
- swap in the plain `TransformerBackbone`;
- add z → −z flips as augmentation, or build them in.

**Why:** the exact symmetry is a choice, not free. This measures when it
helps (data efficiency, generalisation to other boosts) and when it hurts
(edges of the acceptance).
**Test:** performance against training-set size; train on central events and
test on forward ones.

## 4. Curved mass-shell geometry (hyperboloid)
**What:** write each top as mass × four-velocity u = p/m. The possible u form
a curved surface (u·u = 1), whose shortest paths are Lorentz boosts. The
distance along one is the rapidity of the boost, arccosh(u₁·u₂), and there is
a closed-form interpolation (like slerp, with cosh and sinh). The mass stays
an ordinary coordinate.
**Why:** this is genuinely curved Riemannian flow matching. The metric is
unchanged by *all* Lorentz transformations, so it keeps the current beam
symmetry and the paths are physically meaningful ("boost the top from here to
there").
**Test:** flat against curved geometry, everything else the same.

## 5. tt̄-system coordinates (sphere)
**What:** describe the pair by the tt̄ system's (log m_tt̄, log pT, y, φ), the
top direction in the tt̄ rest frame (a point on a sphere), and the two
masses. Flow matching on the sphere uses great-circle paths and
renormalisation after each step.
**Why:** m_tt̄ and the scattering angle become coordinates, so their
uncertainties are learned directly, and the two tops balance by
construction.
**Care:** define the rest frame so it moves correctly with beam boosts and
rotations (boost along z first, then transversely); otherwise the
equivariance is lost.
**Test:** resolution and coverage for m_tt̄, cos θ*, cos φ.

## 6. Few-step sampling
**What:** minibatch optimal-transport pairing of noise and data (with φ
distances wrapped), then distillation to 1–4 steps (consistency / MeanFlow
style).
**Why:** sampling currently costs 2 decoder passes × 50 steps × N samples per
event. The encoder runs only once per event, so the decoder steps are the
cost.
**Test:** quality against cost (events per second).

## 7. Measurement-level evaluation
**What:** calibration and coverage per event, then the paper-1 pipeline:
unfold m_tt̄ × cos φ with DOPE, check closure, and fit SMEFT (c_tG, c_tu8)
using the samples.
**Why:** better resolution only matters if it gives a better measurement.
**Test:** the same metrics as paper 1, so the numbers are directly
comparable.

## 8. Neutrino rings (dilepton)
**What:** for each leptonic top, let the flow choose a point on the ring of
neutrino momenta allowed by the b-jet, the lepton and the masses (`idea.md`
in the original notes). The ring angle is another circle, so the same
wrapped-angle code is reused.
**Why:** samples agree exactly with the measured leptons and are on-shell
for both the tops and the Ws. It's the final, most constrained row of the
comparison.
**Care:** b–lepton pairing, events with no real ring, b-jet energy
corrections.

## 9. Other processes
**What:** the same decoder for semileptonic tt̄ (one neutrino), tt̄W and tt̄H:
more slots, the same coordinates.
**Why:** shows the approach isn't specific to dilepton tt̄.

---

**Parked for later:** a discrete (tokenised / VQ-VAE) version. The short
version: tokenise only frame-independent quantities (relative to an anchor
such as the dilepton system), and keep the anchor continuous.

**Engineering note:** the encoder's pairwise tensors dominate the cost on
CPU. Profile on GPU before scaling up `d_model` or the number of blocks.
