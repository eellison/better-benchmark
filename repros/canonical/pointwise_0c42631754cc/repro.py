"""
Standalone repro captured via capture_hook.
Label: zai-org/GLM-5.3-prefix8-bf16-sdpa-grouped-mm-b1-s4096
Pattern hash: 0c42631754cc
Shape hash: a12b9c26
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
    def forward(self, arg0_1: "b8[1, 1, 4096, 4096]", arg1_1: "f32[4096, 1, 4096]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5, _shape_param_6, _shape_param_7, _shape_param_8):
        # No stacktrace found for following nodes
        select: "b8[1, 4096, 4096]" = torch.ops.aten.select.int(arg0_1, 1, 0)
        bitwise_not: "b8[1, 4096, 4096]" = torch.ops.aten.bitwise_not.default(select);  select = None
        full: "f32[]" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        view: "f32[1, 4096, 1, 4096]" = torch.ops.aten.view.default(arg1_1, _shape_param_0);  arg1_1 = _shape_param_0 = None
        squeeze: "f32[1, 4096, 4096]" = torch.ops.aten.squeeze.dim(view, -2);  view = None
        where: "f32[1, 4096, 4096]" = torch.ops.aten.where.self(bitwise_not, full, squeeze);  bitwise_not = full = squeeze = None
        topk = torch.ops.aten.topk.default(where, 2048);  where = None
        getitem: "f32[1, 4096, 2048]" = topk[0];  getitem = None
        getitem_1: "i64[1, 4096, 2048]" = topk[1];  topk = None
        full_1: "b8[1, 4096, 4096]" = torch.ops.aten.full.default(_shape_param_1, True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_1 = None
        convert_element_type: "i32[1, 4096, 2048]" = torch.ops.prims.convert_element_type.default(getitem_1, torch.int32);  getitem_1 = None
        convert_element_type_1: "i64[1, 4096, 2048]" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.int64)
        scatter: "b8[1, 4096, 4096]" = torch.ops.aten.scatter.value(full_1, -1, convert_element_type_1, False);  full_1 = convert_element_type_1 = None
        unsqueeze: "b8[1, 1, 4096, 4096]" = torch.ops.aten.unsqueeze.default(scatter, 1);  scatter = None
        bitwise_not_1: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_not.default(unsqueeze);  unsqueeze = None
        bitwise_and: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_and.Tensor(arg0_1, bitwise_not_1);  bitwise_not_1 = None
        full_2: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_3: "bf16[]" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "bf16[1, 1, 4096, 4096]" = torch.ops.aten.where.self(bitwise_and, full_2, full_3);  bitwise_and = full_2 = full_3 = None
        expand: "bf16[1, 64, 4096, 4096]" = torch.ops.aten.expand.default(where_1, _shape_param_2);  where_1 = _shape_param_2 = None
        full_4: "b8[1, 4096, 4096]" = torch.ops.aten.full.default(_shape_param_3, True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_3 = None
        convert_element_type_2: "i64[1, 4096, 2048]" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.int64)
        scatter_1: "b8[1, 4096, 4096]" = torch.ops.aten.scatter.value(full_4, -1, convert_element_type_2, False);  full_4 = convert_element_type_2 = None
        unsqueeze_1: "b8[1, 1, 4096, 4096]" = torch.ops.aten.unsqueeze.default(scatter_1, 1);  scatter_1 = None
        bitwise_not_2: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_not.default(unsqueeze_1);  unsqueeze_1 = None
        bitwise_and_1: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_and.Tensor(arg0_1, bitwise_not_2);  bitwise_not_2 = None
        full_5: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_6: "bf16[]" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "bf16[1, 1, 4096, 4096]" = torch.ops.aten.where.self(bitwise_and_1, full_5, full_6);  bitwise_and_1 = full_5 = full_6 = None
        expand_1: "bf16[1, 64, 4096, 4096]" = torch.ops.aten.expand.default(where_2, _shape_param_4);  where_2 = _shape_param_4 = None
        full_7: "b8[1, 4096, 4096]" = torch.ops.aten.full.default(_shape_param_5, True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_5 = None
        convert_element_type_3: "i64[1, 4096, 2048]" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.int64)
        scatter_2: "b8[1, 4096, 4096]" = torch.ops.aten.scatter.value(full_7, -1, convert_element_type_3, False);  full_7 = convert_element_type_3 = None
        unsqueeze_2: "b8[1, 1, 4096, 4096]" = torch.ops.aten.unsqueeze.default(scatter_2, 1);  scatter_2 = None
        bitwise_not_3: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_not.default(unsqueeze_2);  unsqueeze_2 = None
        bitwise_and_2: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_and.Tensor(arg0_1, bitwise_not_3);  bitwise_not_3 = None
        full_8: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_9: "bf16[]" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3: "bf16[1, 1, 4096, 4096]" = torch.ops.aten.where.self(bitwise_and_2, full_8, full_9);  bitwise_and_2 = full_8 = full_9 = None
        expand_2: "bf16[1, 64, 4096, 4096]" = torch.ops.aten.expand.default(where_3, _shape_param_6);  where_3 = _shape_param_6 = None
        full_10: "b8[1, 4096, 4096]" = torch.ops.aten.full.default(_shape_param_7, True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_7 = None
        convert_element_type_4: "i64[1, 4096, 2048]" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.int64);  convert_element_type = None
        scatter_3: "b8[1, 4096, 4096]" = torch.ops.aten.scatter.value(full_10, -1, convert_element_type_4, False);  full_10 = convert_element_type_4 = None
        unsqueeze_3: "b8[1, 1, 4096, 4096]" = torch.ops.aten.unsqueeze.default(scatter_3, 1);  scatter_3 = None
        bitwise_not_4: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_not.default(unsqueeze_3);  unsqueeze_3 = None
        bitwise_and_3: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_and.Tensor(arg0_1, bitwise_not_4);  arg0_1 = bitwise_not_4 = None
        full_11: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_12: "bf16[]" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_4: "bf16[1, 1, 4096, 4096]" = torch.ops.aten.where.self(bitwise_and_3, full_11, full_12);  bitwise_and_3 = full_11 = full_12 = None
        expand_3: "bf16[1, 64, 4096, 4096]" = torch.ops.aten.expand.default(where_4, _shape_param_8);  where_4 = _shape_param_8 = None
        return (expand, expand_1, expand_2, expand_3)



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
