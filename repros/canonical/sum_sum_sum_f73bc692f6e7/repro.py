"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_deepseek_v4_hc_post_m4_d4096_train
Pattern hash: f73bc692f6e7
Shape hash: 1f8c45d2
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
    def forward(self, arg0_1: "bf16[16384, 4, 4096]", arg1_1: "f32[16384, 4, 4]", arg2_1: "bf16[16384, 4, 4096]", arg3_1: "f32[16384, 4]", arg4_1: "bf16[16384, 4096]", _shape_param_0):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 4, 4096]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        unsqueeze: "f32[16384, 1, 4, 4096]" = torch.ops.aten.unsqueeze.default(convert_element_type, 1)
        expand: "f32[16384, 4, 4, 4096]" = torch.ops.aten.expand.default(unsqueeze, _shape_param_0);  unsqueeze = _shape_param_0 = None
        unsqueeze_1: "f32[16384, 4, 4, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, -1);  arg1_1 = None
        mul: "f32[16384, 4, 4, 4096]" = torch.ops.aten.mul.Tensor(expand, unsqueeze_1);  unsqueeze_1 = None
        unsqueeze_2: "bf16[16384, 4, 1, 4096]" = torch.ops.aten.unsqueeze.default(arg2_1, -2);  arg2_1 = None
        mul_1: "f32[16384, 4, 4, 4096]" = torch.ops.aten.mul.Tensor(expand, unsqueeze_2);  expand = unsqueeze_2 = None
        sum_1: "f32[16384, 4, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_1, [3], True);  mul_1 = None
        sum_2: "f32[16384, 4, 1, 4096]" = torch.ops.aten.sum.dim_IntList(mul, [2], True);  mul = None
        convert_element_type_1: "bf16[16384, 4, 1, 4096]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        squeeze: "bf16[16384, 4, 4096]" = torch.ops.aten.squeeze.dim(convert_element_type_1, -2);  convert_element_type_1 = None
        squeeze_1: "f32[16384, 4, 4]" = torch.ops.aten.squeeze.dim(sum_1, -1);  sum_1 = None
        unsqueeze_3: "f32[16384, 4, 1]" = torch.ops.aten.unsqueeze.default(arg3_1, -1);  arg3_1 = None
        mul_2: "f32[16384, 4, 4096]" = torch.ops.aten.mul.Tensor(convert_element_type, unsqueeze_3);  unsqueeze_3 = None
        unsqueeze_4: "bf16[16384, 1, 4096]" = torch.ops.aten.unsqueeze.default(arg4_1, -2);  arg4_1 = None
        mul_3: "f32[16384, 4, 4096]" = torch.ops.aten.mul.Tensor(convert_element_type, unsqueeze_4);  convert_element_type = unsqueeze_4 = None
        sum_3: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True);  mul_3 = None
        sum_4: "f32[16384, 1, 4096]" = torch.ops.aten.sum.dim_IntList(mul_2, [1], True);  mul_2 = None
        convert_element_type_2: "bf16[16384, 1, 4096]" = torch.ops.prims.convert_element_type.default(sum_4, torch.bfloat16);  sum_4 = None
        squeeze_2: "bf16[16384, 4096]" = torch.ops.aten.squeeze.dim(convert_element_type_2, -2);  convert_element_type_2 = None
        squeeze_3: "f32[16384, 4]" = torch.ops.aten.squeeze.dim(sum_3, -1);  sum_3 = None
        return (squeeze, squeeze_1, squeeze_2, squeeze_3)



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
