"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_kimi_k3_residual_sum_bounded_n7_d7168_train
Pattern hash: 12c71a7fd5fa
Shape hash: 4d3930c0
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
    def forward(self, tangents_1: "bf16[16384, 7168]", primals_3: "f32[16384, 8]", amax: "f32[16384, 1]", sum_1: "f32[16384, 1]", primals_4: "bf16[16384, 7168]", primals_1: "Sym(7)", primals_2: "bf16[16384, 7, 7168]"):
        # No stacktrace found for following nodes
        convert_element_type_default: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        sub_tensor: "f32[16384, 8]" = torch.ops.aten.sub.Tensor(primals_3, amax);  amax = None
        exp_default: "f32[16384, 8]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        div_tensor: "f32[16384, 8]" = torch.ops.aten.div.Tensor(exp_default, sum_1);  exp_default = sum_1 = None
        slice_tensor: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(div_tensor, 1, -1, 9223372036854775807)
        mul_tensor: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(convert_element_type_default, slice_tensor);  slice_tensor = None
        convert_element_type_default_1: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(primals_4, torch.float32);  primals_4 = None
        mul_tensor_1: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(convert_element_type_default, convert_element_type_default_1);  convert_element_type_default_1 = None
        sum_dim_int_list: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(mul_tensor_1, [1], True);  mul_tensor_1 = None
        convert_element_type_default_2: "bf16[16384, 7168]" = torch.ops.prims.convert_element_type.default(mul_tensor, torch.bfloat16);  mul_tensor = None
        sym_size_int: "Sym(8)" = torch.ops.aten.sym_size.int(primals_3, 1);  primals_3 = None
        full_default: "f32[16384, 8]" = torch.ops.aten.full.default([16384, sym_size_int], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  sym_size_int = None
        slice_scatter_default: "f32[16384, 8]" = torch.ops.aten.slice_scatter.default(full_default, sum_dim_int_list, 1, -1, 9223372036854775807);  sum_dim_int_list = None
        unsqueeze_default: "f32[16384, 1, 7168]" = torch.ops.aten.unsqueeze.default(convert_element_type_default, 1);  convert_element_type_default = None
        expand_default: "f32[16384, 7, 7168]" = torch.ops.aten.expand.default(unsqueeze_default, [16384, primals_1, 7168]);  unsqueeze_default = primals_1 = None
        slice_tensor_1: "f32[16384, 7]" = torch.ops.aten.slice.Tensor(div_tensor, 1, 0, -1)
        unsqueeze_default_1: "f32[16384, 7, 1]" = torch.ops.aten.unsqueeze.default(slice_tensor_1, 2);  slice_tensor_1 = None
        mul_tensor_2: "f32[16384, 7, 7168]" = torch.ops.aten.mul.Tensor(expand_default, unsqueeze_default_1);  unsqueeze_default_1 = None
        convert_element_type_default_3: "f32[16384, 7, 7168]" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32);  primals_2 = None
        mul_tensor_3: "f32[16384, 7, 7168]" = torch.ops.aten.mul.Tensor(expand_default, convert_element_type_default_3);  expand_default = convert_element_type_default_3 = None
        sum_dim_int_list_1: "f32[16384, 7, 1]" = torch.ops.aten.sum.dim_IntList(mul_tensor_3, [2], True);  mul_tensor_3 = None
        convert_element_type_default_4: "bf16[16384, 7, 7168]" = torch.ops.prims.convert_element_type.default(mul_tensor_2, torch.bfloat16);  mul_tensor_2 = None
        squeeze_dim: "f32[16384, 7]" = torch.ops.aten.squeeze.dim(sum_dim_int_list_1, 2);  sum_dim_int_list_1 = None
        slice_scatter_default_1: "f32[16384, 8]" = torch.ops.aten.slice_scatter.default(full_default, squeeze_dim, 1, 0, -1);  full_default = squeeze_dim = None
        add_tensor: "f32[16384, 8]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None
        mul_tensor_4: "f32[16384, 8]" = torch.ops.aten.mul.Tensor(add_tensor, div_tensor);  add_tensor = None
        sum_dim_int_list_2: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(mul_tensor_4, [-1], True)
        neg_default: "f32[16384, 8]" = torch.ops.aten.neg.default(div_tensor);  div_tensor = None
        fma_default: "f32[16384, 8]" = torch.ops.prims.fma.default(neg_default, sum_dim_int_list_2, mul_tensor_4);  neg_default = sum_dim_int_list_2 = mul_tensor_4 = None
        return (convert_element_type_default_2, convert_element_type_default_4, fma_default)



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
