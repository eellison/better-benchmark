"""
Standalone repro captured via capture_hook.
Label: deepseek-ai/DeepSeek-V4-Flash-Base-layers0-4-41-42-bf16-eager-grouped-mm-b1-s2176
Pattern hash: 52a99e199d32
Shape hash: 268ea573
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
    def forward(self, arg0_1: "bf16[64, 2176, 2176]", arg1_1: "i64[1, 2176]", arg2_1: "i64[1, 2176]", arg3_1: "f32[64]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4):
        # No stacktrace found for following nodes
        view: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.view.default(arg0_1, _shape_param_0);  arg0_1 = _shape_param_0 = None
        mul: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.mul.Tensor(view, 0.04419417382415922);  view = None
        full: "b8[]" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_1: "b8[]" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        expand: "i64[1, 2176]" = torch.ops.aten.expand.default(arg1_1, [1, -1]);  arg1_1 = None
        iota: "i64[1]" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze: "i64[1, 1]" = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1: "i64[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2: "i64[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        iota_1: "i64[2176]" = torch.ops.prims.iota.default(2176, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_3: "i64[1, 2176]" = torch.ops.aten.unsqueeze.default(iota_1, 0);  iota_1 = None
        unsqueeze_4: "i64[1, 1, 2176]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5: "i64[1, 1, 1, 2176]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None
        index: "i64[1, 1, 1, 2176]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_2, unsqueeze_5])
        iota_2: "i64[2176]" = torch.ops.prims.iota.default(2176, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_6: "i64[1, 2176]" = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_7: "i64[1, 1, 2176]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, 1);  unsqueeze_6 = None
        unsqueeze_8: "i64[1, 1, 2176, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_7, 3);  unsqueeze_7 = None
        index_1: "i64[1, 1, 2176, 1]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_2, unsqueeze_8]);  expand = None
        sub: "i64[1, 1, 2176, 1]" = torch.ops.aten.sub.Tensor(index_1, 128)
        gt: "b8[1, 1, 2176, 2176]" = torch.ops.aten.gt.Tensor(index, sub);  sub = None
        bitwise_and: "b8[1, 1, 2176, 2176]" = torch.ops.aten.bitwise_and.Tensor(full_1, gt);  full_1 = gt = None
        le: "b8[1, 1, 2176, 2176]" = torch.ops.aten.le.Tensor(index, index_1);  index = index_1 = None
        bitwise_and_1: "b8[1, 1, 2176, 2176]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and, le);  bitwise_and = le = None
        bitwise_and_2: "b8[1, 1, 2176, 2176]" = torch.ops.aten.bitwise_and.Tensor(full, bitwise_and_1);  full = bitwise_and_1 = None
        index_2: "i64[1, 1, 2176, 1]" = torch.ops.aten.index.Tensor(arg2_1, [unsqueeze_2, unsqueeze_8]);  unsqueeze_8 = None
        index_3: "i64[1, 1, 1, 2176]" = torch.ops.aten.index.Tensor(arg2_1, [unsqueeze_2, unsqueeze_5]);  arg2_1 = unsqueeze_2 = unsqueeze_5 = None
        eq: "b8[1, 1, 2176, 2176]" = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None
        bitwise_and_3: "b8[1, 1, 2176, 2176]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and_2, eq);  bitwise_and_2 = eq = None
        expand_1: "b8[1, 1, 2176, 2176]" = torch.ops.aten.expand.default(bitwise_and_3, _shape_param_1);  bitwise_and_3 = _shape_param_1 = None
        full_2: "bf16[]" = torch.ops.aten.full.default([], 0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_3: "bf16[]" = torch.ops.aten.full.default([], -3.3895313892515355e+38, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "bf16[1, 1, 2176, 2176]" = torch.ops.aten.where.self(expand_1, full_2, full_3);  expand_1 = full_2 = full_3 = None
        add: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.add.Tensor(mul, where);  mul = None
        view_1: "f32[1, 64, 1, 1]" = torch.ops.aten.view.default(arg3_1, [1, -1, 1, 1]);  arg3_1 = None
        expand_2: "f32[1, 64, 2176, 1]" = torch.ops.aten.expand.default(view_1, _shape_param_2);  view_1 = _shape_param_2 = None
        cat: "f32[1, 64, 2176, 2177]" = torch.ops.aten.cat.default([add, expand_2], -1);  add = expand_2 = None
        max_1 = torch.ops.aten.max.dim(cat, -1, True)
        getitem: "f32[1, 64, 2176, 1]" = max_1[0]
        getitem_1: "i64[1, 64, 2176, 1]" = max_1[1];  max_1 = getitem_1 = None
        sub_1: "f32[1, 64, 2176, 2177]" = torch.ops.aten.sub.Tensor(cat, getitem);  cat = getitem = None
        amax: "f32[1, 64, 2176, 1]" = torch.ops.aten.amax.default(sub_1, [-1], True)
        sub_2: "f32[1, 64, 2176, 2177]" = torch.ops.aten.sub.Tensor(sub_1, amax);  sub_1 = amax = None
        exp: "f32[1, 64, 2176, 2177]" = torch.ops.aten.exp.default(sub_2);  sub_2 = None
        sum_1: "f32[1, 64, 2176, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[1, 64, 2176, 2177]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        slice_1: "f32[1, 64, 2176, 2176]" = torch.ops.aten.slice.Tensor(div, 3, 0, -1);  div = None
        convert_element_type: "bf16[1, 64, 2176, 2176]" = torch.ops.prims.convert_element_type.default(slice_1, torch.bfloat16);  slice_1 = None
        expand_3: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.expand.default(convert_element_type, _shape_param_3);  convert_element_type = _shape_param_3 = None
        view_2: "bf16[64, 2176, 2176]" = torch.ops.aten.view.default(expand_3, _shape_param_4);  expand_3 = _shape_param_4 = None
        return (where, view_2)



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
