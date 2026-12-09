"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_llama3_8b_gathered_cache_rope_h32_kv8_d128_train
Pattern hash: 903c6e4c4579
Shape hash: d478ffa1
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
    def forward(self, arg0_1: "bf16[16384, 8, 128]", arg1_1: "f32[8192, 128]", arg2_1: "i64[16384]", arg3_1: "bf16[16384, 32, 128]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 8, 128]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        view: "f32[16384, 8, 64, 2]" = torch.ops.aten.view.default(convert_element_type, _shape_param_0);  convert_element_type = _shape_param_0 = None
        select: "f32[16384, 8, 64]" = torch.ops.aten.select.int(view, -1, 0)
        select_1: "f32[16384, 8, 64]" = torch.ops.aten.select.int(view, -1, 1);  view = None
        index: "f32[16384, 128]" = torch.ops.aten.index.Tensor(arg1_1, [arg2_1]);  arg1_1 = arg2_1 = None
        view_1: "f32[16384, 1, 128]" = torch.ops.aten.view.default(index, _shape_param_1);  index = _shape_param_1 = None
        view_2: "f32[16384, 1, 64, 2]" = torch.ops.aten.view.default(view_1, _shape_param_2);  view_1 = _shape_param_2 = None
        select_2: "f32[16384, 1, 64]" = torch.ops.aten.select.int(view_2, 3, 0)
        mul: "f32[16384, 8, 64]" = torch.ops.aten.mul.Tensor(select_1, select_2)
        select_3: "f32[16384, 1, 64]" = torch.ops.aten.select.int(view_2, 3, 1);  view_2 = None
        mul_1: "f32[16384, 8, 64]" = torch.ops.aten.mul.Tensor(select_1, select_3);  select_1 = None
        neg: "f32[16384, 8, 64]" = torch.ops.aten.neg.default(select)
        mul_2: "f32[16384, 8, 64]" = torch.ops.aten.mul.Tensor(neg, select_3);  neg = None
        add: "f32[16384, 8, 64]" = torch.ops.aten.add.Tensor(mul, mul_2);  mul = mul_2 = None
        mul_3: "f32[16384, 8, 64]" = torch.ops.aten.mul.Tensor(select, select_2);  select = None
        add_1: "f32[16384, 8, 64]" = torch.ops.aten.add.Tensor(mul_1, mul_3);  mul_1 = mul_3 = None
        unsqueeze: "f32[16384, 8, 64, 1]" = torch.ops.aten.unsqueeze.default(add_1, 3);  add_1 = None
        unsqueeze_1: "f32[16384, 8, 64, 1]" = torch.ops.aten.unsqueeze.default(add, 3);  add = None
        cat: "f32[16384, 8, 64, 2]" = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None
        view_3: "f32[16384, 8, 128]" = torch.ops.aten.view.default(cat, _shape_param_3);  cat = _shape_param_3 = None
        convert_element_type_1: "bf16[16384, 8, 128]" = torch.ops.prims.convert_element_type.default(view_3, torch.bfloat16);  view_3 = None
        convert_element_type_2: "f32[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        view_4: "f32[16384, 32, 64, 2]" = torch.ops.aten.view.default(convert_element_type_2, _shape_param_4);  convert_element_type_2 = _shape_param_4 = None
        select_4: "f32[16384, 32, 64]" = torch.ops.aten.select.int(view_4, -1, 0)
        select_5: "f32[16384, 32, 64]" = torch.ops.aten.select.int(view_4, -1, 1);  view_4 = None
        mul_4: "f32[16384, 32, 64]" = torch.ops.aten.mul.Tensor(select_5, select_2)
        mul_5: "f32[16384, 32, 64]" = torch.ops.aten.mul.Tensor(select_5, select_3);  select_5 = None
        neg_1: "f32[16384, 32, 64]" = torch.ops.aten.neg.default(select_4)
        mul_6: "f32[16384, 32, 64]" = torch.ops.aten.mul.Tensor(neg_1, select_3);  neg_1 = select_3 = None
        add_2: "f32[16384, 32, 64]" = torch.ops.aten.add.Tensor(mul_4, mul_6);  mul_4 = mul_6 = None
        mul_7: "f32[16384, 32, 64]" = torch.ops.aten.mul.Tensor(select_4, select_2);  select_4 = select_2 = None
        add_3: "f32[16384, 32, 64]" = torch.ops.aten.add.Tensor(mul_5, mul_7);  mul_5 = mul_7 = None
        unsqueeze_2: "f32[16384, 32, 64, 1]" = torch.ops.aten.unsqueeze.default(add_3, 3);  add_3 = None
        unsqueeze_3: "f32[16384, 32, 64, 1]" = torch.ops.aten.unsqueeze.default(add_2, 3);  add_2 = None
        cat_1: "f32[16384, 32, 64, 2]" = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], -1);  unsqueeze_2 = unsqueeze_3 = None
        view_5: "f32[16384, 32, 128]" = torch.ops.aten.view.default(cat_1, _shape_param_5);  cat_1 = _shape_param_5 = None
        convert_element_type_3: "bf16[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(view_5, torch.bfloat16);  view_5 = None
        return (convert_element_type_1, convert_element_type_3)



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
