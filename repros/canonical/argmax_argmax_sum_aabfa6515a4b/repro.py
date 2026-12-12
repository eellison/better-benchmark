"""
Standalone repro captured via capture_hook.
Label: zai-org/GLM-5.3-prefix8-bf16-sdpa-grouped-mm-b1-s4096
Pattern hash: aabfa6515a4b
Shape hash: d611c439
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
    def forward(self, arg0_1: "f32[4096, 256]", arg1_1: "f32[256]", arg2_1: "bf16[1, 4096, 6144]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4):
        # No stacktrace found for following nodes
        iota: "i64[256]" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        sigmoid: "f32[4096, 256]" = torch.ops.aten.sigmoid.default(arg0_1);  arg0_1 = None
        add: "f32[4096, 256]" = torch.ops.aten.add.Tensor(sigmoid, arg1_1);  arg1_1 = None
        view: "f32[4096, 1, 256]" = torch.ops.aten.view.default(add, _shape_param_0);  _shape_param_0 = None
        isnan: "b8[4096, 1, 256]" = torch.ops.aten.isnan.default(view)
        full: "f32[]" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[4096, 1, 256]" = torch.ops.aten.where.self(isnan, full, view);  isnan = full = None
        view_1: "i32[4096, 1, 256]" = torch.ops.aten.view.dtype(where, torch.int32);  where = None
        alias: "i32[4096, 1, 256]" = torch.ops.aten.alias.default(view_1);  view_1 = None
        lt: "b8[4096, 1, 256]" = torch.ops.aten.lt.Scalar(alias, 0)
        bitwise_xor: "i32[4096, 1, 256]" = torch.ops.aten.bitwise_xor.Scalar(alias, 2147483647)
        where_1: "i32[4096, 1, 256]" = torch.ops.aten.where.self(lt, bitwise_xor, alias);  lt = bitwise_xor = alias = None
        argmax: "i64[4096, 1, 1]" = torch.ops.aten.argmax.default(where_1, 2, True)
        gather: "f32[4096, 1, 1]" = torch.ops.aten.gather.default(view, 2, argmax)
        iota_1: "i64[256]" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        eq: "b8[4096, 1, 256]" = torch.ops.aten.eq.Tensor(iota_1, argmax);  iota_1 = argmax = None
        full_1: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "i32[4096, 1, 256]" = torch.ops.aten.where.self(eq, full_1, where_1);  eq = full_1 = where_1 = None
        argmax_1: "i64[4096, 1, 1]" = torch.ops.aten.argmax.default(where_2, 2, True);  where_2 = None
        gather_1: "f32[4096, 1, 1]" = torch.ops.aten.gather.default(view, 2, argmax_1);  view = argmax_1 = None
        cat: "f32[4096, 1, 2]" = torch.ops.aten.cat.default([gather, gather_1], 2);  gather = gather_1 = None
        sum_1: "f32[4096, 1]" = torch.ops.aten.sum.dim_IntList(cat, [-1]);  cat = None
        isnan_1: "b8[4096, 1]" = torch.ops.aten.isnan.default(sum_1)
        full_2: "f32[]" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3: "f32[4096, 1]" = torch.ops.aten.where.self(isnan_1, full_2, sum_1);  isnan_1 = full_2 = sum_1 = None
        view_2: "i32[4096, 1]" = torch.ops.aten.view.dtype(where_3, torch.int32);  where_3 = None
        alias_1: "i32[4096, 1]" = torch.ops.aten.alias.default(view_2);  view_2 = None
        lt_1: "b8[4096, 1]" = torch.ops.aten.lt.Scalar(alias_1, 0)
        bitwise_xor_1: "i32[4096, 1]" = torch.ops.aten.bitwise_xor.Scalar(alias_1, 2147483647)
        where_4: "i32[4096, 1]" = torch.ops.aten.where.self(lt_1, bitwise_xor_1, alias_1);  lt_1 = bitwise_xor_1 = alias_1 = None
        argmax_2: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_4, 1, True);  where_4 = None
        expand: "i64[4096, 1]" = torch.ops.aten.expand.default(argmax_2, _shape_param_1);  argmax_2 = _shape_param_1 = None
        iota_2: "i64[1]" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view_3: "i64[1, 1]" = torch.ops.aten.view.default(iota_2, [1, 1]);  iota_2 = None
        eq_1: "b8[4096, 1]" = torch.ops.aten.eq.Tensor(expand, view_3);  expand = view_3 = None
        scalar_tensor: "i64[]" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_1: "i64[]" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        where_5: "i64[4096, 1]" = torch.ops.aten.where.self(eq_1, scalar_tensor, scalar_tensor_1);  eq_1 = scalar_tensor = scalar_tensor_1 = None
        convert_element_type: "f32[4096, 1]" = torch.ops.prims.convert_element_type.default(where_5, torch.float32);  where_5 = None
        unsqueeze: "f32[4096, 1, 1]" = torch.ops.aten.unsqueeze.default(convert_element_type, -1);  convert_element_type = None
        expand_1: "f32[4096, 1, 256]" = torch.ops.aten.expand.default(unsqueeze, _shape_param_2);  unsqueeze = _shape_param_2 = None
        view_4: "f32[4096, 256]" = torch.ops.aten.view.default(expand_1, _shape_param_3);  expand_1 = _shape_param_3 = None
        convert_element_type_1: "b8[4096, 256]" = torch.ops.prims.convert_element_type.default(view_4, torch.bool);  view_4 = None
        bitwise_not: "b8[4096, 256]" = torch.ops.aten.bitwise_not.default(convert_element_type_1);  convert_element_type_1 = None
        full_3: "f32[]" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_6: "f32[4096, 256]" = torch.ops.aten.where.self(bitwise_not, full_3, add);  bitwise_not = full_3 = add = None
        isnan_2: "b8[4096, 256]" = torch.ops.aten.isnan.default(where_6)
        full_4: "f32[]" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_7: "f32[4096, 256]" = torch.ops.aten.where.self(isnan_2, full_4, where_6);  isnan_2 = full_4 = where_6 = None
        view_5: "i32[4096, 256]" = torch.ops.aten.view.dtype(where_7, torch.int32);  where_7 = None
        alias_2: "i32[4096, 256]" = torch.ops.aten.alias.default(view_5);  view_5 = None
        lt_2: "b8[4096, 256]" = torch.ops.aten.lt.Scalar(alias_2, 0)
        bitwise_xor_2: "i32[4096, 256]" = torch.ops.aten.bitwise_xor.Scalar(alias_2, 2147483647)
        where_8: "i32[4096, 256]" = torch.ops.aten.where.self(lt_2, bitwise_xor_2, alias_2);  lt_2 = bitwise_xor_2 = alias_2 = None
        argmax_3: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_8, 1, True)
        eq_2: "b8[4096, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_3)
        full_5: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_9: "i32[4096, 256]" = torch.ops.aten.where.self(eq_2, full_5, where_8);  eq_2 = full_5 = where_8 = None
        argmax_4: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_9, 1, True)
        eq_3: "b8[4096, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_4)
        full_6: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_10: "i32[4096, 256]" = torch.ops.aten.where.self(eq_3, full_6, where_9);  eq_3 = full_6 = where_9 = None
        argmax_5: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_10, 1, True)
        eq_4: "b8[4096, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_5)
        full_7: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_11: "i32[4096, 256]" = torch.ops.aten.where.self(eq_4, full_7, where_10);  eq_4 = full_7 = where_10 = None
        argmax_6: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_11, 1, True)
        eq_5: "b8[4096, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_6)
        full_8: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_12: "i32[4096, 256]" = torch.ops.aten.where.self(eq_5, full_8, where_11);  eq_5 = full_8 = where_11 = None
        argmax_7: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_12, 1, True)
        eq_6: "b8[4096, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_7)
        full_9: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_13: "i32[4096, 256]" = torch.ops.aten.where.self(eq_6, full_9, where_12);  eq_6 = full_9 = where_12 = None
        argmax_8: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_13, 1, True)
        eq_7: "b8[4096, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_8)
        full_10: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_14: "i32[4096, 256]" = torch.ops.aten.where.self(eq_7, full_10, where_13);  eq_7 = full_10 = where_13 = None
        argmax_9: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_14, 1, True)
        eq_8: "b8[4096, 256]" = torch.ops.aten.eq.Tensor(iota, argmax_9);  iota = None
        full_11: "i32[]" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_15: "i32[4096, 256]" = torch.ops.aten.where.self(eq_8, full_11, where_14);  eq_8 = full_11 = where_14 = None
        argmax_10: "i64[4096, 1]" = torch.ops.aten.argmax.default(where_15, 1, True);  where_15 = None
        cat_1: "i64[4096, 8]" = torch.ops.aten.cat.default([argmax_3, argmax_4, argmax_5, argmax_6, argmax_7, argmax_8, argmax_9, argmax_10], 1);  argmax_3 = argmax_4 = argmax_5 = argmax_6 = argmax_7 = argmax_8 = argmax_9 = argmax_10 = None
        view_6: "i64[32768]" = torch.ops.aten.view.default(cat_1, [-1])
        sort = torch.ops.aten.sort.default(view_6);  view_6 = None
        getitem: "i64[32768]" = sort[0]
        getitem_1: "i64[32768]" = sort[1];  sort = None
        view_7: "bf16[4096, 6144]" = torch.ops.aten.view.default(arg2_1, _shape_param_4);  arg2_1 = _shape_param_4 = None
        div: "i64[32768]" = torch.ops.aten.div.Tensor_mode(getitem_1, 8, rounding_mode = 'floor')
        index: "bf16[32768, 6144]" = torch.ops.aten.index.Tensor(view_7, [div]);  view_7 = div = None
        convert_element_type_2: "i32[32768]" = torch.ops.prims.convert_element_type.default(getitem, torch.int32);  getitem = None
        return (sigmoid, cat_1, getitem_1, index, convert_element_type_2)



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
