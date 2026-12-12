"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_qwen3_5_moe_combine_dynamic_t_k8_d2048_infer
Pattern hash: 4ac22fa0b57c
Shape hash: 32b012c6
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
    def forward(self, arg0_1: "bf16[524288, 2048]", arg1_1: "i64[65536, 8]", arg2_1: "f32[65536, 8]"):
        # No stacktrace found for following nodes
        index: "bf16[65536, 8, 2048]" = torch.ops.aten.index.Tensor(arg0_1, [arg1_1]);  arg0_1 = arg1_1 = None
        select: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 0)
        convert_element_type: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select, torch.float32);  select = None
        slice_1: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 0, 1)
        mul: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type, slice_1);  convert_element_type = slice_1 = None
        select_1: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 1)
        convert_element_type_1: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select_1, torch.float32);  select_1 = None
        slice_2: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 1, 2)
        mul_1: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type_1, slice_2);  convert_element_type_1 = slice_2 = None
        add: "f32[65536, 2048]" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        select_2: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 2)
        convert_element_type_2: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select_2, torch.float32);  select_2 = None
        slice_3: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 2, 3)
        mul_2: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type_2, slice_3);  convert_element_type_2 = slice_3 = None
        add_1: "f32[65536, 2048]" = torch.ops.aten.add.Tensor(add, mul_2);  add = mul_2 = None
        select_3: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 3)
        convert_element_type_3: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select_3, torch.float32);  select_3 = None
        slice_4: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 3, 4)
        mul_3: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type_3, slice_4);  convert_element_type_3 = slice_4 = None
        add_2: "f32[65536, 2048]" = torch.ops.aten.add.Tensor(add_1, mul_3);  add_1 = mul_3 = None
        select_4: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 4)
        convert_element_type_4: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select_4, torch.float32);  select_4 = None
        slice_5: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 4, 5)
        mul_4: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type_4, slice_5);  convert_element_type_4 = slice_5 = None
        add_3: "f32[65536, 2048]" = torch.ops.aten.add.Tensor(add_2, mul_4);  add_2 = mul_4 = None
        select_5: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 5)
        convert_element_type_5: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select_5, torch.float32);  select_5 = None
        slice_6: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 5, 6)
        mul_5: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type_5, slice_6);  convert_element_type_5 = slice_6 = None
        add_4: "f32[65536, 2048]" = torch.ops.aten.add.Tensor(add_3, mul_5);  add_3 = mul_5 = None
        select_6: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 6)
        convert_element_type_6: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select_6, torch.float32);  select_6 = None
        slice_7: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 6, 7)
        mul_6: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type_6, slice_7);  convert_element_type_6 = slice_7 = None
        add_5: "f32[65536, 2048]" = torch.ops.aten.add.Tensor(add_4, mul_6);  add_4 = mul_6 = None
        select_7: "bf16[65536, 2048]" = torch.ops.aten.select.int(index, 1, 7);  index = None
        convert_element_type_7: "f32[65536, 2048]" = torch.ops.prims.convert_element_type.default(select_7, torch.float32);  select_7 = None
        slice_8: "f32[65536, 1]" = torch.ops.aten.slice.Tensor(arg2_1, 1, 7, 8);  arg2_1 = None
        mul_7: "f32[65536, 2048]" = torch.ops.aten.mul.Tensor(convert_element_type_7, slice_8);  convert_element_type_7 = slice_8 = None
        add_6: "f32[65536, 2048]" = torch.ops.aten.add.Tensor(add_5, mul_7);  add_5 = mul_7 = None
        convert_element_type_8: "bf16[65536, 2048]" = torch.ops.prims.convert_element_type.default(add_6, torch.bfloat16);  add_6 = None
        return convert_element_type_8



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
