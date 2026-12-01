"""
Exports a trained run_regression.py checkpoint (the plain TransformerBackbone
"basic" model -- global/jet/lepton self-attention, no EMtops/decoder/flow)
to ONNX, then validates the exported graph against the original PyTorch
model on the same dummy input (max abs diff between the two, must be within
tolerance) -- so a successful run is itself the test that the export is
correct, not just that it didn't crash.

Usage:
    python -m hepsetreg.runs.export_onnx \\
        --checkpoint tb_logs/event_regression/<run_name>/checkpoints/epoch=X-step=Y.ckpt \\
        --stats tb_logs/event_regression/<run_name>/stats.pt \\
        --output model.onnx

Requires the onnx/onnxruntime extras: `uv pip install -e ".[onnx]"`.
"""

from __future__ import annotations

import argparse

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from hepsetreg.runs.run_regression import build_model
from hepsetreg.training.lightning_module import EventRegressionModule


class _ONNXWrapper(nn.Module):
    """Adapts EventRegressor's dict-based forward(batch) into a plain
    positional-tensor-args signature -- torch.onnx.export traces a fixed
    argument list, not an arbitrary dict."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, global_feat, jet_feat, jet_mask, lepton_feat, lepton_mask):
        batch = {
            "global": global_feat, "jet": jet_feat, "jet_mask": jet_mask,
            "lepton": lepton_feat, "lepton_mask": lepton_mask,
        }
        return self.model(batch)


def load_model(checkpoint_path, stats_path):
    """Same loading logic as run_regression.predict(): rebuilds the exact
    architecture from the saved model_config, then loads the trained
    weights. Returns the plain (uncompiled, eval-mode) EventRegressor,
    its model_config (features/d_model/nhead/num_layers), and max_jets
    (the fixed per-event jet-padding count EventDataset trained it on --
    see make_dummy_batch for why the export needs to match this exactly)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = torch.load(stats_path, map_location="cpu")
    model_config = saved["model_config"]

    model = build_model(model_config)
    module = EventRegressionModule(model)
    # if the checkpoint was saved from a torch.compile(model)-wrapped run,
    # its keys are prefixed "_orig_mod." -- strip it so they match this
    # plain, uncompiled model's keys.
    state_dict = {k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()}
    module.load_state_dict(state_dict)
    module.eval()
    return module.model, model_config, saved["max_jets"]


def make_dummy_batch(model_config, max_jets, batch_size=2, seed=0):
    """A physically-meaningless but shape-correct batch, with a real
    (non-trivial) padding pattern -- the last jet slot of event 0 is marked
    invalid -- so the exported graph's masking logic is actually exercised,
    not just the all-valid case.

    n_jets is fixed to `max_jets` (not an arbitrary size): EventDataset
    always pads every event to that same max_jets before batching, and (see
    `export`'s docstring) the exported ONNX graph's jet/lepton sequence
    length is NOT actually dynamic despite the batch dimension being so --
    it must match the shape traced here exactly. n_leptons is always 2 --
    EventDatasetBase hard-reshapes it that way (this dataset is dileptonic
    ttbar: exactly one lepton per top/antitop decay, never padded)."""
    features = model_config["features"]
    n_global, n_jet, n_lepton = len(features["global"]), len(features["jet"]), len(features["lepton"])

    torch.manual_seed(seed)
    global_feat = torch.randn(batch_size, n_global)
    jet_feat = torch.randn(batch_size, max_jets, n_jet)
    jet_mask = torch.ones(batch_size, max_jets, dtype=torch.bool)
    jet_mask[0, -1] = False
    lepton_feat = torch.randn(batch_size, 2, n_lepton)
    lepton_mask = torch.ones(batch_size, 2, dtype=torch.bool)
    lepton_mask[0, -1] = False
    return global_feat, jet_feat, jet_mask, lepton_feat, lepton_mask


def export(model, dummy_inputs, output_path, opset=17):
    """Only the BATCH dimension is genuinely dynamic in the exported graph.
    `dynamic_axes` was also tried for the jet/lepton sequence-length
    dimensions, but torch.onnx.export's TorchScript-based tracer bakes a
    concrete total-token-count into nn.MultiheadAttention's internal
    reshape regardless (a known PyTorch/ONNX limitation, not something
    fixable from this side) -- confirmed by testing: ONNX Runtime raises a
    Reshape error ("input_shape_size == requested_shape_size was false")
    the moment n_jets or n_leptons differs from what was traced here. In
    practice this isn't a real constraint, since every inference batch is
    already padded to the same fixed max_jets/2 by EventDataset -- just
    don't trace with the wrong max_jets."""
    wrapper = _ONNXWrapper(model)
    wrapper.eval()

    dynamic_axes = {
        "global": {0: "batch"}, "jet": {0: "batch"}, "jet_mask": {0: "batch"},
        "lepton": {0: "batch"}, "lepton_mask": {0: "batch"}, "prediction": {0: "batch"},
    }
    torch.onnx.export(
        wrapper, dummy_inputs, output_path,
        input_names=["global", "jet", "jet_mask", "lepton", "lepton_mask"],
        output_names=["prediction"], dynamic_axes=dynamic_axes, opset_version=opset,
    )


def _compare(model, session, dummy_inputs):
    global_feat, jet_feat, jet_mask, lepton_feat, lepton_mask = dummy_inputs
    with torch.no_grad():
        torch_out = model({
            "global": global_feat, "jet": jet_feat, "jet_mask": jet_mask,
            "lepton": lepton_feat, "lepton_mask": lepton_mask,
        }).numpy()
    onnx_out = session.run(
        None,
        {
            "global": global_feat.numpy(), "jet": jet_feat.numpy(), "jet_mask": jet_mask.numpy(),
            "lepton": lepton_feat.numpy(), "lepton_mask": lepton_mask.numpy(),
        },
    )[0]
    return torch_out, onnx_out


def validate(model, output_path, model_config, max_jets, trace_batch_size, atol=1e-4, rtol=1e-3):
    """Runs two batches -- one matching the exact shape traced at export
    time, and a SECOND, differently-sized batch (proving the batch
    dimension is genuinely dynamic, not just "happened to work once") --
    through both the original PyTorch model and ONNX Runtime's loaded
    graph, and checks the outputs agree within tolerance. Raises on
    mismatch -- this IS the test."""
    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])

    for label, batch_size in [("traced batch size", trace_batch_size), ("different batch size", trace_batch_size + 5)]:
        dummy_inputs = make_dummy_batch(model_config, max_jets, batch_size=batch_size, seed=batch_size)
        torch_out, onnx_out = _compare(model, session, dummy_inputs)
        max_abs_diff = float(np.abs(torch_out - onnx_out).max())
        print(f"[{label}, batch={batch_size}] max abs diff: {max_abs_diff:.3e}")
        if not np.allclose(torch_out, onnx_out, atol=atol, rtol=rtol):
            raise RuntimeError(f"ONNX export validation FAILED at batch_size={batch_size} (max abs diff {max_abs_diff:.3e})")
    print("ONNX export validation PASSED (matches PyTorch at two different batch sizes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="trained run_regression.py checkpoint (.ckpt)")
    parser.add_argument("--stats", required=True, help="matching stats.pt (saved alongside the checkpoint)")
    parser.add_argument("--output", required=True, help="destination .onnx path")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model, model_config, max_jets = load_model(args.checkpoint, args.stats)
    trace_batch_size = 2
    dummy_inputs = make_dummy_batch(model_config, max_jets, batch_size=trace_batch_size)
    export(model, dummy_inputs, args.output, opset=args.opset)
    print(f"exported to {args.output} (traced with max_jets={max_jets}, 2 leptons, batch_size={trace_batch_size})")
    validate(model, args.output, model_config, max_jets, trace_batch_size)


if __name__ == "__main__":
    main()
