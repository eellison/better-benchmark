"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_qwen3_cos_sin_rope_h32_kv4_d128_infer
Pattern hash: 1356a00670e8
Shape hash: ba636e09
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
    def forward(self, arg0_1: "f32[65536, 1, 256]", arg1_1: "bf16[65536, 32, 128]", arg2_1: "bf16[65536, 4, 128]"):
        # No stacktrace found for following nodes
        split = torch.ops.aten.split.Tensor(arg0_1, 128, -1);  arg0_1 = None
        getitem: "f32[65536, 1, 128]" = split[0]
        getitem_1: "f32[65536, 1, 128]" = split[1];  split = None
        convert_element_type: "f32[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32)
        split_1 = torch.ops.aten.split.Tensor(convert_element_type, 64, -1);  convert_element_type = None
        getitem_2: "f32[65536, 32, 64]" = split_1[0]
        getitem_3: "f32[65536, 32, 64]" = split_1[1];  split_1 = None
        convert_element_type_1: "f32[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32)
        split_2 = torch.ops.aten.split.Tensor(convert_element_type_1, 64, -1);  convert_element_type_1 = None
        getitem_4: "f32[65536, 4, 64]" = split_2[0]
        getitem_5: "f32[65536, 4, 64]" = split_2[1];  split_2 = None
        convert_element_type_2: "f32[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32);  arg1_1 = None
        mul: "f32[65536, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_2, getitem);  convert_element_type_2 = None
        neg: "f32[65536, 32, 64]" = torch.ops.aten.neg.default(getitem_3);  getitem_3 = None
        cat: "f32[65536, 32, 128]" = torch.ops.aten.cat.default([neg, getitem_2], -1);  neg = getitem_2 = None
        mul_1: "f32[65536, 32, 128]" = torch.ops.aten.mul.Tensor(cat, getitem_1);  cat = None
        add: "f32[65536, 32, 128]" = torch.ops.aten.add.Tensor(mul, mul_1);  mul = mul_1 = None
        convert_element_type_3: "bf16[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        convert_element_type_4: "f32[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        mul_2: "f32[65536, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_4, getitem);  convert_element_type_4 = getitem = None
        neg_1: "f32[65536, 4, 64]" = torch.ops.aten.neg.default(getitem_5);  getitem_5 = None
        cat_1: "f32[65536, 4, 128]" = torch.ops.aten.cat.default([neg_1, getitem_4], -1);  neg_1 = getitem_4 = None
        mul_3: "f32[65536, 4, 128]" = torch.ops.aten.mul.Tensor(cat_1, getitem_1);  cat_1 = getitem_1 = None
        add_1: "f32[65536, 4, 128]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        convert_element_type_5: "bf16[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        return (convert_element_type_3, convert_element_type_5)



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
