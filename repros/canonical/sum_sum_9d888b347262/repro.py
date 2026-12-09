"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_higher_precision_fp64_rms_norm_d7168_train
Pattern hash: 9d888b347262
Shape hash: 420fae26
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
    def forward(self, arg0_1: "bf16[16384, 7168]", arg1_1: "bf16[16384, 7168]", arg2_1: "f64[16384, 1]", arg3_1: "bf16[7168]", _shape_param_0, _shape_param_1):
        # No stacktrace found for following nodes
        convert_element_type: "f64[16384, 7168]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float64);  arg0_1 = None
        convert_element_type_1: "f64[16384, 7168]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float64);  arg1_1 = None
        mul: "f64[16384, 7168]" = torch.ops.aten.mul.Tensor(convert_element_type_1, arg2_1)
        mul_1: "f64[16384, 7168]" = torch.ops.aten.mul.Tensor(convert_element_type, mul);  mul = None
        convert_element_type_2: "f64[7168]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float64);  arg3_1 = None
        mul_2: "f64[16384, 7168]" = torch.ops.aten.mul.Tensor(convert_element_type, convert_element_type_2);  convert_element_type = convert_element_type_2 = None
        sum_1: "f64[1, 7168]" = torch.ops.aten.sum.dim_IntList(mul_1, [0], True);  mul_1 = None
        view: "f64[7168]" = torch.ops.aten.view.default(sum_1, _shape_param_0);  sum_1 = _shape_param_0 = None
        convert_element_type_3: "bf16[7168]" = torch.ops.prims.convert_element_type.default(view, torch.bfloat16);  view = None
        mul_3: "f64[16384, 7168]" = torch.ops.aten.mul.Tensor(mul_2, convert_element_type_1)
        mul_4: "f64[16384, 7168]" = torch.ops.aten.mul.Tensor(mul_2, arg2_1);  mul_2 = None
        sum_2: "f64[16384, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [1], True);  mul_3 = None
        mul_5: "f64[16384, 1]" = torch.ops.aten.mul.Scalar(sum_2, -0.5);  sum_2 = None
        pow_1: "f64[16384, 1]" = torch.ops.aten.pow.Tensor_Scalar(arg2_1, 3);  arg2_1 = None
        mul_6: "f64[16384, 1]" = torch.ops.aten.mul.Tensor(mul_5, pow_1);  mul_5 = pow_1 = None
        div: "f64[16384, 1]" = torch.ops.aten.div.Scalar(mul_6, 7168);  mul_6 = None
        expand: "f64[16384, 7168]" = torch.ops.aten.expand.default(div, _shape_param_1);  div = _shape_param_1 = None
        pow_2: "f64[16384, 7168]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_1, 1.0);  convert_element_type_1 = None
        mul_7: "f64[16384, 7168]" = torch.ops.aten.mul.Scalar(pow_2, 2.0);  pow_2 = None
        mul_8: "f64[16384, 7168]" = torch.ops.aten.mul.Tensor(expand, mul_7);  expand = mul_7 = None
        add: "f64[16384, 7168]" = torch.ops.aten.add.Tensor(mul_4, mul_8);  mul_4 = mul_8 = None
        convert_element_type_4: "bf16[16384, 7168]" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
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
