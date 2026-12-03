"""
Standalone repro captured via capture_hook.
Label: zai-org/GLM-5.3-prefix8-bf16-sdpa-grouped-mm-b1-s4096
Pattern hash: fb2e12160d9f
Shape hash: 9b43d121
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
    def forward(self, arg0_1: "f32[4096, 256]", arg1_1: "i64[4096, 8]", arg2_1: "i64[32768]", arg3_1: "bf16[32768, 6144]", arg4_1: "bf16[4096, 6144]", arg5_1: "bf16[1, 4096, 6144]", arg6_1: "bf16[6144]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5):
        # No stacktrace found for following nodes
        gather: "f32[4096, 8]" = torch.ops.aten.gather.default(arg0_1, 1, arg1_1);  arg0_1 = arg1_1 = None
        sum_1: "f32[4096, 1]" = torch.ops.aten.sum.dim_IntList(gather, [-1], True)
        add: "f32[4096, 1]" = torch.ops.aten.add.Tensor(sum_1, 1e-20);  sum_1 = None
        div: "f32[4096, 8]" = torch.ops.aten.div.Tensor(gather, add);  gather = add = None
        mul: "f32[4096, 8]" = torch.ops.aten.mul.Tensor(div, 2.5);  div = None
        view: "f32[32768]" = torch.ops.aten.view.default(mul, [-1]);  mul = None
        index: "f32[32768]" = torch.ops.aten.index.Tensor(view, [arg2_1]);  view = None
        unsqueeze: "f32[32768, 1]" = torch.ops.aten.unsqueeze.default(index, -1);  index = None
        mul_1: "f32[32768, 6144]" = torch.ops.aten.mul.Tensor(arg3_1, unsqueeze);  arg3_1 = unsqueeze = None
        empty: "i64[32768]" = torch.ops.aten.empty.memory_format(_shape_param_0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_0 = None
        iota: "i64[32768]" = torch.ops.prims.iota.default(32768, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        index_put: "i64[32768]" = torch.ops.aten.index_put.default(empty, [arg2_1], iota);  empty = arg2_1 = iota = None
        index_1: "f32[32768, 6144]" = torch.ops.aten.index.Tensor(mul_1, [index_put]);  mul_1 = index_put = None
        view_1: "f32[4096, 8, 6144]" = torch.ops.aten.view.default(index_1, _shape_param_1);  index_1 = _shape_param_1 = None
        sum_2: "f32[4096, 6144]" = torch.ops.aten.sum.dim_IntList(view_1, [1]);  view_1 = None
        convert_element_type: "bf16[4096, 6144]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        view_2: "bf16[1, 4096, 6144]" = torch.ops.aten.view.default(convert_element_type, _shape_param_2);  convert_element_type = _shape_param_2 = None
        view_3: "bf16[1, 4096, 6144]" = torch.ops.aten.view.default(arg4_1, _shape_param_3);  arg4_1 = _shape_param_3 = None
        add_1: "bf16[1, 4096, 6144]" = torch.ops.aten.add.Tensor(view_2, view_3);  view_2 = view_3 = None
        add_2: "bf16[1, 4096, 6144]" = torch.ops.aten.add.Tensor(arg5_1, add_1);  arg5_1 = add_1 = None
        convert_element_type_1: "f32[1, 4096, 6144]" = torch.ops.prims.convert_element_type.default(add_2, torch.float32)
        pow_1: "f32[1, 4096, 6144]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_1, 2)
        mean: "f32[1, 4096, 1]" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add_3: "f32[1, 4096, 1]" = torch.ops.aten.add.Tensor(mean, 1e-05);  mean = None
        rsqrt: "f32[1, 4096, 1]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        mul_2: "f32[1, 4096, 6144]" = torch.ops.aten.mul.Tensor(convert_element_type_1, rsqrt);  convert_element_type_1 = rsqrt = None
        convert_element_type_2: "bf16[1, 4096, 6144]" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        mul_3: "bf16[1, 4096, 6144]" = torch.ops.aten.mul.Tensor(arg6_1, convert_element_type_2);  arg6_1 = convert_element_type_2 = None
        view_4: "bf16[4096, 6144]" = torch.ops.aten.view.default(mul_3, _shape_param_4);  _shape_param_4 = None
        view_5: "bf16[4096, 6144]" = torch.ops.aten.view.default(mul_3, _shape_param_5);  mul_3 = _shape_param_5 = None
        return (add_2, view_4, view_5)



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
