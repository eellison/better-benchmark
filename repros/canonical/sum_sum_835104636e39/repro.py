"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_qwen3_5_gated_rms_norm_h16_d128_train
Pattern hash: 835104636e39
Shape hash: 53734d1c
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
    def forward(self, arg0_1: "bf16[16384, 16, 128]", arg1_1: "bf16[16384, 16, 128]", arg2_1: "f32[16384, 16, 1]", arg3_1: "f32[128]", arg4_1: "bf16[16384, 16, 128]"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        convert_element_type_1: "f32[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32);  arg1_1 = None
        mul: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_1, arg2_1);  convert_element_type_1 = None
        mul_1: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul, arg3_1)
        mul_2: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, mul_1);  mul_1 = None
        convert_element_type_2: "f32[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(arg4_1, torch.float32);  arg4_1 = None
        neg: "f32[16384, 16, 128]" = torch.ops.aten.neg.default(convert_element_type_2)
        exp: "f32[16384, 16, 128]" = torch.ops.aten.exp.default(neg);  neg = None
        add: "f32[16384, 16, 128]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 16, 128]" = torch.ops.aten.div.Tensor(convert_element_type_2, add);  add = None
        mul_3: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, div);  convert_element_type = div = None
        sigmoid: "f32[16384, 16, 128]" = torch.ops.aten.sigmoid.default(convert_element_type_2)
        mul_4: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul_2, sigmoid);  mul_2 = None
        sub: "f32[16384, 16, 128]" = torch.ops.aten.sub.Tensor(1, sigmoid);  sigmoid = None
        mul_5: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_2, sub);  convert_element_type_2 = sub = None
        add_1: "f32[16384, 16, 128]" = torch.ops.aten.add.Tensor(mul_5, 1);  mul_5 = None
        mul_6: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul_4, add_1);  mul_4 = add_1 = None
        convert_element_type_3: "bf16[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(mul_6, torch.bfloat16);  mul_6 = None
        mul_7: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul_3, arg3_1);  arg3_1 = None
        mul_8: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul, mul_7)
        sum_1: "f32[16384, 16, 1]" = torch.ops.aten.sum.dim_IntList(mul_8, [2], True);  mul_8 = None
        div_1: "f32[16384, 16, 128]" = torch.ops.aten.div.Tensor(mul, 128)
        mul_9: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(div_1, sum_1);  div_1 = sum_1 = None
        sub_1: "f32[16384, 16, 128]" = torch.ops.aten.sub.Tensor(mul_7, mul_9);  mul_7 = mul_9 = None
        mul_10: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(sub_1, arg2_1);  sub_1 = arg2_1 = None
        mul_11: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul_3, mul);  mul_3 = mul = None
        sum_2: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_11, [0, 1]);  mul_11 = None
        convert_element_type_4: "bf16[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(mul_10, torch.bfloat16);  mul_10 = None
        return (convert_element_type_3, sum_2, convert_element_type_4)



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
