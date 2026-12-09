"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_flash_next_ple_gate_s4_d2560_infer
Pattern hash: ed35241ca87c
Shape hash: fb4d2689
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
    def forward(self, arg0_1: "bf16[16384, 10240]", arg1_1: "bf16[10240]", arg2_1: "bf16[16384, 10240]", arg3_1: "bf16[10240]", arg4_1: "bf16[16384, 2560]", arg5_1: "bf16[10240]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5, _shape_param_6, _shape_param_7, _shape_param_8):
        # No stacktrace found for following nodes
        view: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(arg0_1, _shape_param_0);  arg0_1 = _shape_param_0 = None
        convert_element_type: "f32[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        pow_1: "f32[16384, 4, 2560]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 4, 1]" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[16384, 4, 1]" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[16384, 4, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = rsqrt = None
        view_1: "f32[16384, 10240]" = torch.ops.aten.view.default(mul, _shape_param_1);  mul = _shape_param_1 = None
        convert_element_type_1: "f32[10240]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32);  arg1_1 = None
        add_1: "f32[10240]" = torch.ops.aten.add.Tensor(convert_element_type_1, 1);  convert_element_type_1 = None
        mul_1: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(view_1, add_1);  view_1 = add_1 = None
        convert_element_type_2: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        view_2: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(convert_element_type_2, _shape_param_2);  convert_element_type_2 = _shape_param_2 = None
        view_3: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(arg2_1, _shape_param_3);  arg2_1 = _shape_param_3 = None
        convert_element_type_3: "f32[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(view_3, torch.float32);  view_3 = None
        pow_2: "f32[16384, 4, 2560]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_3, 2)
        mean_1: "f32[16384, 4, 1]" = torch.ops.aten.mean.dim(pow_2, [2], True);  pow_2 = None
        add_2: "f32[16384, 4, 1]" = torch.ops.aten.add.Scalar(mean_1, 1e-06);  mean_1 = None
        rsqrt_1: "f32[16384, 4, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul_2: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(convert_element_type_3, rsqrt_1);  convert_element_type_3 = rsqrt_1 = None
        view_4: "f32[16384, 10240]" = torch.ops.aten.view.default(mul_2, _shape_param_4);  mul_2 = _shape_param_4 = None
        convert_element_type_4: "f32[10240]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        add_3: "f32[10240]" = torch.ops.aten.add.Tensor(convert_element_type_4, 1);  convert_element_type_4 = None
        mul_3: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(view_4, add_3);  view_4 = add_3 = None
        convert_element_type_5: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        view_5: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(convert_element_type_5, _shape_param_5);  convert_element_type_5 = _shape_param_5 = None
        mul_4: "bf16[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(view_2, view_5);  view_2 = view_5 = None
        sum_1: "bf16[16384, 4]" = torch.ops.aten.sum.dim_IntList(mul_4, [-1]);  mul_4 = None
        mul_5: "bf16[16384, 4]" = torch.ops.aten.mul.Tensor(sum_1, 0.01976423537605237);  sum_1 = None
        abs_1: "bf16[16384, 4]" = torch.ops.aten.abs.default(mul_5)
        clamp_min: "bf16[16384, 4]" = torch.ops.aten.clamp_min.default(abs_1, 1e-06);  abs_1 = None
        sqrt: "bf16[16384, 4]" = torch.ops.aten.sqrt.default(clamp_min);  clamp_min = None
        sign: "bf16[16384, 4]" = torch.ops.aten.sign.default(mul_5);  mul_5 = None
        mul_6: "bf16[16384, 4]" = torch.ops.aten.mul.Tensor(sqrt, sign);  sqrt = sign = None
        sigmoid: "bf16[16384, 4]" = torch.ops.aten.sigmoid.default(mul_6);  mul_6 = None
        unsqueeze: "bf16[16384, 4, 1]" = torch.ops.aten.unsqueeze.default(sigmoid, -1);  sigmoid = None
        unsqueeze_1: "bf16[16384, 1, 2560]" = torch.ops.aten.unsqueeze.default(arg4_1, -2);  arg4_1 = None
        mul_7: "bf16[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        view_6: "bf16[16384, 10240]" = torch.ops.aten.view.default(mul_7, _shape_param_6);  mul_7 = _shape_param_6 = None
        view_7: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(view_6, _shape_param_7);  _shape_param_7 = None
        convert_element_type_6: "f32[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(view_7, torch.float32);  view_7 = None
        pow_3: "f32[16384, 4, 2560]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_6, 2)
        mean_2: "f32[16384, 4, 1]" = torch.ops.aten.mean.dim(pow_3, [2], True);  pow_3 = None
        add_4: "f32[16384, 4, 1]" = torch.ops.aten.add.Scalar(mean_2, 1e-06);  mean_2 = None
        rsqrt_2: "f32[16384, 4, 1]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        mul_8: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(convert_element_type_6, rsqrt_2);  convert_element_type_6 = rsqrt_2 = None
        view_8: "f32[16384, 10240]" = torch.ops.aten.view.default(mul_8, _shape_param_8);  mul_8 = _shape_param_8 = None
        convert_element_type_7: "f32[10240]" = torch.ops.prims.convert_element_type.default(arg5_1, torch.float32);  arg5_1 = None
        add_5: "f32[10240]" = torch.ops.aten.add.Tensor(convert_element_type_7, 1);  convert_element_type_7 = None
        mul_9: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(view_8, add_5);  view_8 = add_5 = None
        convert_element_type_8: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_9, torch.bfloat16);  mul_9 = None
        return (view_6, convert_element_type_8)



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
