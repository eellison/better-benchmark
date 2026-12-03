"""
Standalone repro captured via capture_hook.
Label: deepseek-ai/DeepSeek-V4-Flash-Base-layers0-4-41-42-bf16-eager-grouped-mm-b1-s2176
Pattern hash: d1ae3410c60d
Shape hash: 08c38e91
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
    def forward(self, arg0_1: "bf16[2176, 256]", arg1_1: "f32[256]", arg2_1: "bf16[1, 2176, 4096]", _shape_param_0):
        # No stacktrace found for following nodes
        iota: "i64[256]" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type: "f32[2176, 256]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        gt: "b8[2176, 256]" = torch.ops.aten.gt.Scalar(convert_element_type, 20)
        exp: "f32[2176, 256]" = torch.ops.aten.exp.default(convert_element_type)
        log1p: "f32[2176, 256]" = torch.ops.aten.log1p.default(exp);  exp = None
        where: "f32[2176, 256]" = torch.ops.aten.where.self(gt, convert_element_type, log1p);  gt = convert_element_type = log1p = None
        convert_element_type_1: "bf16[2176, 256]" = torch.ops.prims.convert_element_type.default(where, torch.bfloat16);  where = None
        sqrt: "bf16[2176, 256]" = torch.ops.aten.sqrt.default(convert_element_type_1);  convert_element_type_1 = None
        add: "f32[2176, 256]" = torch.ops.aten.add.Tensor(sqrt, arg1_1);  arg1_1 = None
        isnan: "b8[2176, 256]" = torch.ops.aten.isnan.default(add)
        full: "f32[]" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "f32[2176, 256]" = torch.ops.aten.where.self(isnan, full, add);  isnan = full = add = None
        view: "i32[2176, 256]" = torch.ops.aten.view.dtype(where_1, torch.int32);  where_1 = None
        alias: "i32[2176, 256]" = torch.ops.aten.alias.default(view);  view = None
        lt: "b8[2176, 256]" = torch.ops.aten.lt.Scalar(alias, 0)
        bitwise_xor: "i32[2176, 256]" = torch.ops.aten.bitwise_xor.Scalar(alias, 2147483647)
        where_2: "i32[2176, 256]" = torch.ops.aten.where.self(lt, bitwise_xor, alias);  lt = bitwise_xor = alias = None
        argmax: "i64[2176, 1]" = torch.ops.aten.argmax.default(where_2, 1, True)
        eq: "b8[2176, 256]" = torch.ops.aten.eq.Tensor(iota, argmax)
        full_1: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3: "i32[2176, 256]" = torch.ops.aten.where.self(eq, full_1, where_2);  eq = full_1 = where_2 = None
        argmax_1: "i64[2176, 1]" = torch.ops.aten.argmax.default(where_3, 1, True)
        eq_1: "b8[2176, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_1)
        full_2: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_4: "i32[2176, 256]" = torch.ops.aten.where.self(eq_1, full_2, where_3);  eq_1 = full_2 = where_3 = None
        argmax_2: "i64[2176, 1]" = torch.ops.aten.argmax.default(where_4, 1, True)
        eq_2: "b8[2176, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_2)
        full_3: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_5: "i32[2176, 256]" = torch.ops.aten.where.self(eq_2, full_3, where_4);  eq_2 = full_3 = where_4 = None
        argmax_3: "i64[2176, 1]" = torch.ops.aten.argmax.default(where_5, 1, True)
        eq_3: "b8[2176, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_3)
        full_4: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_6: "i32[2176, 256]" = torch.ops.aten.where.self(eq_3, full_4, where_5);  eq_3 = full_4 = where_5 = None
        argmax_4: "i64[2176, 1]" = torch.ops.aten.argmax.default(where_6, 1, True)
        eq_4: "b8[2176, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_4);  iota = None
        full_5: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_7: "i32[2176, 256]" = torch.ops.aten.where.self(eq_4, full_5, where_6);  eq_4 = full_5 = where_6 = None
        argmax_5: "i64[2176, 1]" = torch.ops.aten.argmax.default(where_7, 1, True);  where_7 = None
        cat: "i64[2176, 6]" = torch.ops.aten.cat.default([argmax, argmax_1, argmax_2, argmax_3, argmax_4, argmax_5], 1);  argmax = argmax_1 = argmax_2 = argmax_3 = argmax_4 = argmax_5 = None
        view_1: "i64[13056]" = torch.ops.aten.view.default(cat, [-1])
        sort = torch.ops.aten.sort.default(view_1);  view_1 = None
        getitem: "i64[13056]" = sort[0]
        getitem_1: "i64[13056]" = sort[1];  sort = None
        view_2: "bf16[2176, 4096]" = torch.ops.aten.view.default(arg2_1, _shape_param_0);  arg2_1 = _shape_param_0 = None
        div: "i64[13056]" = torch.ops.aten.div.Tensor_mode(getitem_1, 6, rounding_mode = 'floor')
        index: "bf16[13056, 4096]" = torch.ops.aten.index.Tensor(view_2, [div]);  view_2 = div = None
        convert_element_type_2: "i32[13056]" = torch.ops.prims.convert_element_type.default(getitem, torch.int32);  getitem = None
        return (sqrt, cat, getitem_1, index, convert_element_type_2)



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
