"""
Standalone repro captured via capture_hook.
Label: zai-org/GLM-5.3-prefix8-bf16-sdpa-grouped-mm-b1-s4096
Pattern hash: 8279cdb858e9
Shape hash: e8d982c0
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
    def forward(self, arg0_1: "i64[1, 4096]", arg1_1: "i64[1, 4096]", arg2_1: "f32[4096, 1, 4096]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3):
        # No stacktrace found for following nodes
        full: "b8[]" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        expand: "i64[1, 4096]" = torch.ops.aten.expand.default(arg0_1, [1, -1]);  arg0_1 = None
        iota: "i64[1]" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze: "i64[1, 1]" = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1: "i64[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2: "i64[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        iota_1: "i64[4096]" = torch.ops.prims.iota.default(4096, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_3: "i64[1, 4096]" = torch.ops.aten.unsqueeze.default(iota_1, 0);  iota_1 = None
        unsqueeze_4: "i64[1, 1, 4096]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5: "i64[1, 1, 1, 4096]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None
        index: "i64[1, 1, 1, 4096]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_2, unsqueeze_5])
        iota_2: "i64[4096]" = torch.ops.prims.iota.default(4096, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze_6: "i64[1, 4096]" = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_7: "i64[1, 1, 4096]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, 1);  unsqueeze_6 = None
        unsqueeze_8: "i64[1, 1, 4096, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_7, 3);  unsqueeze_7 = None
        index_1: "i64[1, 1, 4096, 1]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_2, unsqueeze_8]);  expand = None
        le: "b8[1, 1, 4096, 4096]" = torch.ops.aten.le.Tensor(index, index_1);  index = index_1 = None
        bitwise_and: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_and.Tensor(full, le);  full = le = None
        index_2: "i64[1, 1, 4096, 1]" = torch.ops.aten.index.Tensor(arg1_1, [unsqueeze_2, unsqueeze_8]);  unsqueeze_8 = None
        index_3: "i64[1, 1, 1, 4096]" = torch.ops.aten.index.Tensor(arg1_1, [unsqueeze_2, unsqueeze_5]);  arg1_1 = unsqueeze_2 = unsqueeze_5 = None
        eq: "b8[1, 1, 4096, 4096]" = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None
        bitwise_and_1: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and, eq);  bitwise_and = eq = None
        expand_1: "b8[1, 1, 4096, 4096]" = torch.ops.aten.expand.default(bitwise_and_1, _shape_param_0);  bitwise_and_1 = _shape_param_0 = None
        select: "b8[1, 4096, 4096]" = torch.ops.aten.select.int(expand_1, 1, 0)
        bitwise_not: "b8[1, 4096, 4096]" = torch.ops.aten.bitwise_not.default(select);  select = None
        full_1: "f32[]" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        view: "f32[1, 4096, 1, 4096]" = torch.ops.aten.view.default(arg2_1, _shape_param_1);  arg2_1 = _shape_param_1 = None
        squeeze: "f32[1, 4096, 4096]" = torch.ops.aten.squeeze.dim(view, -2);  view = None
        where: "f32[1, 4096, 4096]" = torch.ops.aten.where.self(bitwise_not, full_1, squeeze);  bitwise_not = full_1 = squeeze = None
        topk = torch.ops.aten.topk.default(where, 2048);  where = None
        getitem: "f32[1, 4096, 2048]" = topk[0];  getitem = None
        getitem_1: "i64[1, 4096, 2048]" = topk[1];  topk = None
        full_2: "b8[1, 4096, 4096]" = torch.ops.aten.full.default(_shape_param_2, True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_2 = None
        convert_element_type: "i32[1, 4096, 2048]" = torch.ops.prims.convert_element_type.default(getitem_1, torch.int32);  getitem_1 = None
        convert_element_type_1: "i64[1, 4096, 2048]" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.int64);  convert_element_type = None
        scatter: "b8[1, 4096, 4096]" = torch.ops.aten.scatter.value(full_2, -1, convert_element_type_1, False);  full_2 = convert_element_type_1 = None
        unsqueeze_9: "b8[1, 1, 4096, 4096]" = torch.ops.aten.unsqueeze.default(scatter, 1);  scatter = None
        bitwise_not_1: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_not.default(unsqueeze_9);  unsqueeze_9 = None
        bitwise_and_2: "b8[1, 1, 4096, 4096]" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_1);  bitwise_not_1 = None
        full_3: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_4: "bf16[]" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "bf16[1, 1, 4096, 4096]" = torch.ops.aten.where.self(bitwise_and_2, full_3, full_4);  bitwise_and_2 = full_3 = full_4 = None
        expand_2: "bf16[1, 64, 4096, 4096]" = torch.ops.aten.expand.default(where_1, _shape_param_3);  where_1 = _shape_param_3 = None
        return (expand_1, expand_2)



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
