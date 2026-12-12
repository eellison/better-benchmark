"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_flux_strided_qk_rms_norm_h24_d128_train
Pattern hash: 32b8b108794e
Shape hash: d9e9525c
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
    def forward(self, arg0_1: "bf16[2, 1536, 24, 128]", arg1_1: "bf16[128]", arg2_1: "bf16[2, 1536, 24, 128]", arg3_1: "f32[2, 1536, 24, 1]", arg4_1: "bf16[2, 1536, 24, 128]", arg5_1: "bf16[128]", arg6_1: "bf16[2, 1536, 24, 128]", arg7_1: "f32[2, 1536, 24, 1]", arg8_1: "bf16[2, 1536, 24, 128]", _shape_param_0, _shape_param_1):
        # No stacktrace found for following nodes
        convert_element_type: "f32[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        convert_element_type_1: "f32[128]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32);  arg1_1 = None
        mul: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, convert_element_type_1);  convert_element_type_1 = None
        convert_element_type_2: "f32[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        mul_1: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_2, arg3_1);  convert_element_type_2 = None
        mul_2: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(mul_1, mul)
        sum_1: "f32[2, 1536, 24, 1]" = torch.ops.aten.sum.dim_IntList(mul_2, [3], True);  mul_2 = None
        div: "f32[2, 1536, 24, 128]" = torch.ops.aten.div.Tensor(mul_1, 128)
        mul_3: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub: "f32[2, 1536, 24, 128]" = torch.ops.aten.sub.Tensor(mul, mul_3);  mul = mul_3 = None
        mul_4: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(sub, arg3_1);  sub = arg3_1 = None
        mul_5: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, mul_1);  convert_element_type = mul_1 = None
        sum_2: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_5, [0, 1, 2]);  mul_5 = None
        convert_element_type_3: "bf16[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        convert_element_type_4: "bf16[128]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        convert_element_type_5: "f32[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(arg4_1, torch.float32);  arg4_1 = None
        convert_element_type_6: "f32[128]" = torch.ops.prims.convert_element_type.default(arg5_1, torch.float32);  arg5_1 = None
        mul_6: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_5, convert_element_type_6);  convert_element_type_6 = None
        convert_element_type_7: "f32[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(arg6_1, torch.float32);  arg6_1 = None
        mul_7: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_7, arg7_1);  convert_element_type_7 = None
        mul_8: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(mul_7, mul_6)
        sum_3: "f32[2, 1536, 24, 1]" = torch.ops.aten.sum.dim_IntList(mul_8, [3], True);  mul_8 = None
        div_1: "f32[2, 1536, 24, 128]" = torch.ops.aten.div.Tensor(mul_7, 128)
        mul_9: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(div_1, sum_3);  div_1 = sum_3 = None
        sub_1: "f32[2, 1536, 24, 128]" = torch.ops.aten.sub.Tensor(mul_6, mul_9);  mul_6 = mul_9 = None
        mul_10: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(sub_1, arg7_1);  sub_1 = arg7_1 = None
        mul_11: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_5, mul_7);  convert_element_type_5 = mul_7 = None
        sum_4: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_11, [0, 1, 2]);  mul_11 = None
        convert_element_type_8: "bf16[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(mul_10, torch.bfloat16);  mul_10 = None
        convert_element_type_9: "bf16[128]" = torch.ops.prims.convert_element_type.default(sum_4, torch.bfloat16);  sum_4 = None
        cat: "bf16[2, 1536, 72, 128]" = torch.ops.aten.cat.default([convert_element_type_8, convert_element_type_3, arg8_1], 2);  convert_element_type_8 = convert_element_type_3 = arg8_1 = None
        view: "bf16[2, 1536, 3, 24, 128]" = torch.ops.aten.view.default(cat, _shape_param_0);  cat = _shape_param_0 = None
        view_1: "bf16[2, 1536, 9216]" = torch.ops.aten.view.default(view, _shape_param_1);  view = _shape_param_1 = None
        return (convert_element_type_4, convert_element_type_9, view_1)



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
