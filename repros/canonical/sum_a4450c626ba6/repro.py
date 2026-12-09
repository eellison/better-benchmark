"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_dist_muon_newton_schulz_b128_m512_n2048_infer
Pattern hash: a4450c626ba6
Shape hash: 1a01516a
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
    def forward(self, arg0_1: "f32[128, 512, 2048]", _shape_param_0, _shape_param_1):
        # No stacktrace found for following nodes
        convert_element_type: "bf16[128, 512, 2048]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.bfloat16);  arg0_1 = None
        convert_element_type_1: "f32[128, 512, 2048]" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.float32)
        pow_1: "f32[128, 512, 2048]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_1, 2);  convert_element_type_1 = None
        sum_1: "f32[128, 1, 1]" = torch.ops.aten.sum.dim_IntList(pow_1, [1, 2], True);  pow_1 = None
        pow_2: "f32[128, 1, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_1, 0.5);  sum_1 = None
        convert_element_type_2: "bf16[128, 1, 1]" = torch.ops.prims.convert_element_type.default(pow_2, torch.bfloat16);  pow_2 = None
        clamp_min: "bf16[128, 1, 1]" = torch.ops.aten.clamp_min.default(convert_element_type_2, 1e-07);  convert_element_type_2 = None
        div: "bf16[128, 512, 2048]" = torch.ops.aten.div.Tensor(convert_element_type, clamp_min);  convert_element_type = clamp_min = None
        expand: "bf16[128, 512, 2048]" = torch.ops.aten.expand.default(div, _shape_param_0);  _shape_param_0 = None
        permute: "bf16[128, 2048, 512]" = torch.ops.aten.permute.default(div, [0, 2, 1])
        expand_1: "bf16[128, 2048, 512]" = torch.ops.aten.expand.default(permute, _shape_param_1);  permute = _shape_param_1 = None
        return (div, expand, expand_1)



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
