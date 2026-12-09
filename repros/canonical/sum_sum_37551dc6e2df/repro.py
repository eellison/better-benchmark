"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_muse_glimmer_gain_center_rms_norm_d6656_train
Pattern hash: 37551dc6e2df
Shape hash: d1db8433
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
    def forward(self, arg0_1: "bf16[16384, 6656]", arg1_1: "bf16[6656]", arg2_1: "bf16[16384, 6656]", arg3_1: "f32[16384, 1]"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 6656]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        add: "bf16[6656]" = torch.ops.aten.add.Tensor(arg1_1, 1.0);  arg1_1 = None
        convert_element_type_1: "f32[6656]" = torch.ops.prims.convert_element_type.default(add, torch.float32);  add = None
        mul: "f32[16384, 6656]" = torch.ops.aten.mul.Tensor(convert_element_type, convert_element_type_1);  convert_element_type_1 = None
        convert_element_type_2: "f32[16384, 6656]" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        mul_1: "f32[16384, 6656]" = torch.ops.aten.mul.Tensor(convert_element_type_2, arg3_1);  convert_element_type_2 = None
        mul_2: "f32[16384, 6656]" = torch.ops.aten.mul.Tensor(mul_1, mul)
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(mul_2, [1], True);  mul_2 = None
        div: "f32[16384, 6656]" = torch.ops.aten.div.Tensor(mul_1, 6656)
        mul_3: "f32[16384, 6656]" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub: "f32[16384, 6656]" = torch.ops.aten.sub.Tensor(mul, mul_3);  mul = mul_3 = None
        mul_4: "f32[16384, 6656]" = torch.ops.aten.mul.Tensor(sub, arg3_1);  sub = arg3_1 = None
        mul_5: "f32[16384, 6656]" = torch.ops.aten.mul.Tensor(convert_element_type, mul_1);  convert_element_type = mul_1 = None
        sum_2: "f32[6656]" = torch.ops.aten.sum.dim_IntList(mul_5, [0]);  mul_5 = None
        convert_element_type_3: "bf16[16384, 6656]" = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        convert_element_type_4: "bf16[6656]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        return (convert_element_type_3, convert_element_type_4)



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
