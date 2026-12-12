"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_kimi_k3_softmax_weighted_sum_n7_d7168_infer
Pattern hash: 4a88d611b6af
Shape hash: bd233637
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
    def forward(self, arg3_1: "f32[16384, 7]", sub_1: "Sym(8 - 7)", arg1_1: "bf16[16384, 7, 7168]", sym_min: "Sym(Min(1, 7 - 1))", sym_min_1: "Sym(Min(2, 7 - 1))", sym_min_2: "Sym(Min(3, 7 - 1))", sym_min_3: "Sym(Min(4, 7 - 1))", sym_min_4: "Sym(Min(5, 7 - 1))", sym_min_5: "Sym(Min(6, 7 - 1))", sym_min_6: "Sym(Min(7, 7 - 1))"):
        # No stacktrace found for following nodes
        amax_default: "f32[16384, 1]" = torch.ops.aten.amax.default(arg3_1, [-1], True)
        sub_tensor: "f32[16384, 7]" = torch.ops.aten.sub.Tensor(arg3_1, amax_default);  arg3_1 = amax_default = None
        exp_default: "f32[16384, 7]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        sum_dim_int_list: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(exp_default, [-1], True)
        div_tensor: "f32[16384, 7]" = torch.ops.aten.div.Tensor(exp_default, sum_dim_int_list);  exp_default = sum_dim_int_list = None
        constant_pad_nd_default: "f32[16384, -7 + 7 + 8]" = torch.ops.aten.constant_pad_nd.default(div_tensor, [0, sub_1], 0.0);  div_tensor = sub_1 = None
        slice_tensor: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 0, 1)
        select_int: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, 0)
        convert_element_type_default: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int, torch.float32);  select_int = None
        mul_tensor: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor, convert_element_type_default);  slice_tensor = convert_element_type_default = None
        slice_tensor_1: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 1, 2)
        select_int_1: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, sym_min);  sym_min = None
        convert_element_type_default_1: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int_1, torch.float32);  select_int_1 = None
        mul_tensor_1: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor_1, convert_element_type_default_1);  slice_tensor_1 = convert_element_type_default_1 = None
        add_tensor: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(mul_tensor, mul_tensor_1);  mul_tensor = mul_tensor_1 = None
        slice_tensor_2: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 2, 3)
        select_int_2: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, sym_min_1);  sym_min_1 = None
        convert_element_type_default_2: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int_2, torch.float32);  select_int_2 = None
        mul_tensor_2: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor_2, convert_element_type_default_2);  slice_tensor_2 = convert_element_type_default_2 = None
        add_tensor_1: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(add_tensor, mul_tensor_2);  add_tensor = mul_tensor_2 = None
        slice_tensor_3: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 3, 4)
        select_int_3: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, sym_min_2);  sym_min_2 = None
        convert_element_type_default_3: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int_3, torch.float32);  select_int_3 = None
        mul_tensor_3: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor_3, convert_element_type_default_3);  slice_tensor_3 = convert_element_type_default_3 = None
        add_tensor_2: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(add_tensor_1, mul_tensor_3);  add_tensor_1 = mul_tensor_3 = None
        slice_tensor_4: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 4, 5)
        select_int_4: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, sym_min_3);  sym_min_3 = None
        convert_element_type_default_4: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int_4, torch.float32);  select_int_4 = None
        mul_tensor_4: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor_4, convert_element_type_default_4);  slice_tensor_4 = convert_element_type_default_4 = None
        add_tensor_3: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(add_tensor_2, mul_tensor_4);  add_tensor_2 = mul_tensor_4 = None
        slice_tensor_5: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 5, 6)
        select_int_5: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, sym_min_4);  sym_min_4 = None
        convert_element_type_default_5: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int_5, torch.float32);  select_int_5 = None
        mul_tensor_5: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor_5, convert_element_type_default_5);  slice_tensor_5 = convert_element_type_default_5 = None
        add_tensor_4: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(add_tensor_3, mul_tensor_5);  add_tensor_3 = mul_tensor_5 = None
        slice_tensor_6: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 6, 7)
        select_int_6: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, sym_min_5);  sym_min_5 = None
        convert_element_type_default_6: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int_6, torch.float32);  select_int_6 = None
        mul_tensor_6: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor_6, convert_element_type_default_6);  slice_tensor_6 = convert_element_type_default_6 = None
        add_tensor_5: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(add_tensor_4, mul_tensor_6);  add_tensor_4 = mul_tensor_6 = None
        slice_tensor_7: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(constant_pad_nd_default, 1, 7, 8);  constant_pad_nd_default = None
        select_int_7: "bf16[16384, 7168]" = torch.ops.aten.select.int(arg1_1, 1, sym_min_6);  arg1_1 = sym_min_6 = None
        convert_element_type_default_7: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(select_int_7, torch.float32);  select_int_7 = None
        mul_tensor_7: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_tensor_7, convert_element_type_default_7);  slice_tensor_7 = convert_element_type_default_7 = None
        add_tensor_6: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(add_tensor_5, mul_tensor_7);  add_tensor_5 = mul_tensor_7 = None
        convert_element_type_default_8: "bf16[16384, 7168]" = torch.ops.prims.convert_element_type.default(add_tensor_6, torch.bfloat16);  add_tensor_6 = None
        return convert_element_type_default_8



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
