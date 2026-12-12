"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_flash_next_ple_conv_s4_d2560_k4_train
Pattern hash: 6bb7fae9589d
Shape hash: 7a57dcff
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
    def forward(self, arg0_1: "bf16[16384, 10240]", arg1_1: "bf16[16384, 10240]", arg2_1: "i64[16384]", arg3_1: "b8[16384, 1]", arg4_1: "bf16[10240, 1, 4]", arg5_1: "i64[16384]", arg6_1: "b8[16384, 1]", arg7_1: "i64[16384]", arg8_1: "b8[16384, 1]", arg9_1: "i64[16384]", arg10_1: "b8[16384, 1]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5, _shape_param_6):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        index: "bf16[16384, 10240]" = torch.ops.aten.index.Tensor(arg1_1, [arg2_1])
        convert_element_type_1: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(index, torch.float32);  index = None
        mul: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_1, arg3_1);  convert_element_type_1 = None
        select: "bf16[10240, 4]" = torch.ops.aten.select.int(arg4_1, 1, 0);  arg4_1 = None
        select_1: "bf16[10240]" = torch.ops.aten.select.int(select, 1, 0)
        convert_element_type_2: "f32[10240]" = torch.ops.prims.convert_element_type.default(select_1, torch.float32);  select_1 = None
        mul_1: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul, convert_element_type_2)
        index_1: "bf16[16384, 10240]" = torch.ops.aten.index.Tensor(arg1_1, [arg5_1])
        convert_element_type_3: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(index_1, torch.float32);  index_1 = None
        mul_2: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_3, arg6_1);  convert_element_type_3 = None
        select_2: "bf16[10240]" = torch.ops.aten.select.int(select, 1, 1)
        convert_element_type_4: "f32[10240]" = torch.ops.prims.convert_element_type.default(select_2, torch.float32);  select_2 = None
        mul_3: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_2, convert_element_type_4)
        add: "f32[16384, 10240]" = torch.ops.aten.add.Tensor(mul_1, mul_3);  mul_1 = mul_3 = None
        index_2: "bf16[16384, 10240]" = torch.ops.aten.index.Tensor(arg1_1, [arg7_1])
        convert_element_type_5: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(index_2, torch.float32);  index_2 = None
        mul_4: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_5, arg8_1);  convert_element_type_5 = None
        select_3: "bf16[10240]" = torch.ops.aten.select.int(select, 1, 2)
        convert_element_type_6: "f32[10240]" = torch.ops.prims.convert_element_type.default(select_3, torch.float32);  select_3 = None
        mul_5: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_4, convert_element_type_6)
        add_1: "f32[16384, 10240]" = torch.ops.aten.add.Tensor(add, mul_5);  add = mul_5 = None
        index_3: "bf16[16384, 10240]" = torch.ops.aten.index.Tensor(arg1_1, [arg9_1]);  arg1_1 = None
        convert_element_type_7: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(index_3, torch.float32);  index_3 = None
        mul_6: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_7, arg10_1);  convert_element_type_7 = None
        select_4: "bf16[10240]" = torch.ops.aten.select.int(select, 1, 3);  select = None
        convert_element_type_8: "f32[10240]" = torch.ops.prims.convert_element_type.default(select_4, torch.float32);  select_4 = None
        mul_7: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_6, convert_element_type_8)
        add_2: "f32[16384, 10240]" = torch.ops.aten.add.Tensor(add_1, mul_7);  add_1 = mul_7 = None
        convert_element_type_9: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        convert_element_type_10: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(convert_element_type_9, torch.float32);  convert_element_type_9 = None
        sigmoid: "f32[16384, 10240]" = torch.ops.aten.sigmoid.default(convert_element_type_10)
        mul_8: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type, sigmoid);  convert_element_type = None
        sub: "f32[16384, 10240]" = torch.ops.aten.sub.Tensor(1, sigmoid);  sigmoid = None
        mul_9: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_10, sub);  convert_element_type_10 = sub = None
        add_3: "f32[16384, 10240]" = torch.ops.aten.add.Tensor(mul_9, 1);  mul_9 = None
        mul_10: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_8, add_3);  mul_8 = add_3 = None
        convert_element_type_11: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_10, torch.bfloat16);  mul_10 = None
        convert_element_type_12: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(convert_element_type_11, torch.float32);  convert_element_type_11 = None
        mul_11: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, mul_6);  mul_6 = None
        mul_12: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, convert_element_type_8);  convert_element_type_8 = None
        sum_1: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_11, [0], True);  mul_11 = None
        view: "f32[10240]" = torch.ops.aten.view.default(sum_1, _shape_param_0);  sum_1 = _shape_param_0 = None
        convert_element_type_13: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view, torch.bfloat16);  view = None
        full: "bf16[10240, 4]" = torch.ops.aten.full.default(_shape_param_1, 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_1 = None
        select_scatter: "bf16[10240, 4]" = torch.ops.aten.select_scatter.default(full, convert_element_type_13, 1, 3);  convert_element_type_13 = None
        full_1: "bf16[10240, 1, 4]" = torch.ops.aten.full.default(_shape_param_2, 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_2 = None
        select_scatter_1: "bf16[10240, 1, 4]" = torch.ops.aten.select_scatter.default(full_1, select_scatter, 1, 0);  select_scatter = None
        mul_13: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_12, arg10_1);  mul_12 = arg10_1 = None
        convert_element_type_14: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_13, torch.bfloat16);  mul_13 = None
        full_2: "bf16[16384, 10240]" = torch.ops.aten.full.default(_shape_param_3, 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_3 = None
        index_put: "bf16[16384, 10240]" = torch.ops.aten.index_put.default(full_2, [arg9_1], convert_element_type_14, True);  arg9_1 = convert_element_type_14 = None
        mul_14: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, mul_4);  mul_4 = None
        mul_15: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, convert_element_type_6);  convert_element_type_6 = None
        sum_2: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_14, [0], True);  mul_14 = None
        view_1: "f32[10240]" = torch.ops.aten.view.default(sum_2, _shape_param_4);  sum_2 = _shape_param_4 = None
        convert_element_type_15: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view_1, torch.bfloat16);  view_1 = None
        select_scatter_2: "bf16[10240, 4]" = torch.ops.aten.select_scatter.default(full, convert_element_type_15, 1, 2);  convert_element_type_15 = None
        select_scatter_3: "bf16[10240, 1, 4]" = torch.ops.aten.select_scatter.default(full_1, select_scatter_2, 1, 0);  select_scatter_2 = None
        add_4: "bf16[10240, 1, 4]" = torch.ops.aten.add.Tensor(select_scatter_1, select_scatter_3);  select_scatter_1 = select_scatter_3 = None
        mul_16: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_15, arg8_1);  mul_15 = arg8_1 = None
        convert_element_type_16: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_16, torch.bfloat16);  mul_16 = None
        index_put_1: "bf16[16384, 10240]" = torch.ops.aten.index_put.default(full_2, [arg7_1], convert_element_type_16, True);  arg7_1 = convert_element_type_16 = None
        add_5: "bf16[16384, 10240]" = torch.ops.aten.add.Tensor(index_put, index_put_1);  index_put = index_put_1 = None
        mul_17: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, mul_2);  mul_2 = None
        mul_18: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, convert_element_type_4);  convert_element_type_4 = None
        sum_3: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_17, [0], True);  mul_17 = None
        view_2: "f32[10240]" = torch.ops.aten.view.default(sum_3, _shape_param_5);  sum_3 = _shape_param_5 = None
        convert_element_type_17: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view_2, torch.bfloat16);  view_2 = None
        select_scatter_4: "bf16[10240, 4]" = torch.ops.aten.select_scatter.default(full, convert_element_type_17, 1, 1);  convert_element_type_17 = None
        select_scatter_5: "bf16[10240, 1, 4]" = torch.ops.aten.select_scatter.default(full_1, select_scatter_4, 1, 0);  select_scatter_4 = None
        add_6: "bf16[10240, 1, 4]" = torch.ops.aten.add.Tensor(add_4, select_scatter_5);  add_4 = select_scatter_5 = None
        mul_19: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_18, arg6_1);  mul_18 = arg6_1 = None
        convert_element_type_18: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_19, torch.bfloat16);  mul_19 = None
        index_put_2: "bf16[16384, 10240]" = torch.ops.aten.index_put.default(full_2, [arg5_1], convert_element_type_18, True);  arg5_1 = convert_element_type_18 = None
        add_7: "bf16[16384, 10240]" = torch.ops.aten.add.Tensor(add_5, index_put_2);  add_5 = index_put_2 = None
        mul_20: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, mul);  mul = None
        mul_21: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_12, convert_element_type_2);  convert_element_type_12 = convert_element_type_2 = None
        sum_4: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_20, [0], True);  mul_20 = None
        view_3: "f32[10240]" = torch.ops.aten.view.default(sum_4, _shape_param_6);  sum_4 = _shape_param_6 = None
        convert_element_type_19: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view_3, torch.bfloat16);  view_3 = None
        select_scatter_6: "bf16[10240, 4]" = torch.ops.aten.select_scatter.default(full, convert_element_type_19, 1, 0);  full = convert_element_type_19 = None
        select_scatter_7: "bf16[10240, 1, 4]" = torch.ops.aten.select_scatter.default(full_1, select_scatter_6, 1, 0);  full_1 = select_scatter_6 = None
        add_8: "bf16[10240, 1, 4]" = torch.ops.aten.add.Tensor(add_6, select_scatter_7);  add_6 = select_scatter_7 = None
        mul_22: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(mul_21, arg3_1);  mul_21 = arg3_1 = None
        convert_element_type_20: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_22, torch.bfloat16);  mul_22 = None
        index_put_3: "bf16[16384, 10240]" = torch.ops.aten.index_put.default(full_2, [arg2_1], convert_element_type_20, True);  full_2 = arg2_1 = convert_element_type_20 = None
        add_9: "bf16[16384, 10240]" = torch.ops.aten.add.Tensor(add_7, index_put_3);  add_7 = index_put_3 = None
        return (add_8, add_9)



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
