"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_gpt_oss_attention_sink_h64_d64_train
Pattern hash: 321048d40ab5
Shape hash: 3fb78505
"""
import sys
from pathlib import Path

import torch
import torch._inductor.inductor_prims  # noqa: F401
from math import inf, nan
from torch import device

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
# Fallback for a repro merged into a scratch root: parents[3] only resolves the
# harness when the canonical root sits INSIDE the repo (repros/canonical/<dir>/).
# Search upward from THIS file's RUNTIME location for the directory holding
# repro_harness.py, rather than baking the generator's absolute path — that path
# is the machine/checkout (often an ephemeral worktree) the repro was captured
# from and may not exist when the repro is later run. The runtime walk finds the
# harness co-located with the repro in its own tree; an in-repo install still
# wins via the parents[3] insert above.
for _harness_root in Path(__file__).resolve().parents:
    if (_harness_root / "repro_harness.py").exists():
        sys.path.append(str(_harness_root))
        break
from repro_harness import benchmark_repro, make_inputs_from_config, load_shape_configs

_repro_version = 3
# Input shapes/strides/dtypes live in the sibling shapes.json (structured,
# one entry per point); forward()'s annotations document the default shapes
# inline. Default inputs = the first shapes.json point.

class Repro(torch.nn.Module):
    def forward(self, arg0_1: "f32[64]", arg1_1: "f32[16384, 64]", arg2_1: "bf16[16384, 64, 64]"):
        # No stacktrace found for following nodes
        view: "f32[1, 64]" = torch.ops.aten.view.default(arg0_1, [1, -1]);  arg0_1 = None
        sub: "f32[16384, 64]" = torch.ops.aten.sub.Tensor(arg1_1, view);  arg1_1 = view = None
        sigmoid: "f32[16384, 64]" = torch.ops.aten.sigmoid.default(sub);  sub = None
        unsqueeze: "f32[16384, 64, 1]" = torch.ops.aten.unsqueeze.default(sigmoid, -1);  sigmoid = None
        convert_element_type: "bf16[16384, 64, 1]" = torch.ops.prims.convert_element_type.default(unsqueeze, torch.bfloat16);  unsqueeze = None
        mul: "bf16[16384, 64, 64]" = torch.ops.aten.mul.Tensor(arg2_1, convert_element_type);  arg2_1 = convert_element_type = None
        return mul



def _default_make_inputs():
    configs = load_shape_configs(__file__)
    if not configs:
        raise RuntimeError(
            "no shapes.json next to this repro — pass an explicit config "
            "via make_inputs(shape_config=...)")
    return make_inputs_from_config(next(iter(configs.values())))


def make_inputs(shape_config=None):
    """Generate inputs for a specific shape config, or default."""
    if shape_config is not None:
        return make_inputs_from_config(shape_config)
    return _default_make_inputs()


if __name__ == "__main__":
    benchmark_repro(__file__, Repro, make_inputs)
