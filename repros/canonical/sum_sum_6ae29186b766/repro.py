"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_flash_next_grouped_offset_rms_norm_s4_d2560_train
Pattern hash: 6ae29186b766
Shape hash: 1b6bafed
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
    def forward(self, arg0_1: "bf16[16384, 10240]", arg1_1: "bf16[16384, 10240]", arg2_1: "f32[16384, 4, 1]", arg3_1: "bf16[10240]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        view: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(arg1_1, _shape_param_0);  arg1_1 = _shape_param_0 = None
        convert_element_type_1: "f32[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        mul: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(convert_element_type_1, arg2_1);  convert_element_type_1 = None
        view_1: "f32[16384, 10240]" = torch.ops.aten.view.default(mul, _shape_param_1);  _shape_param_1 = None
        mul_1: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type, view_1);  view_1 = None
        convert_element_type_2: "f32[10240]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        add: "f32[10240]" = torch.ops.aten.add.Tensor(convert_element_type_2, 1);  convert_element_type_2 = None
        mul_2: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type, add);  convert_element_type = add = None
        sum_1: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_1, [0], True);  mul_1 = None
        view_2: "f32[10240]" = torch.ops.aten.view.default(sum_1, _shape_param_2);  sum_1 = _shape_param_2 = None
        convert_element_type_3: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view_2, torch.bfloat16);  view_2 = None
        view_3: "f32[16384, 4, 2560]" = torch.ops.aten.view.default(mul_2, _shape_param_3);  mul_2 = _shape_param_3 = None
        mul_3: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(mul, view_3)
        sum_2: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True);  mul_3 = None
        div: "f32[16384, 4, 2560]" = torch.ops.aten.div.Tensor(mul, 2560);  mul = None
        mul_4: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(div, sum_2);  div = sum_2 = None
        sub: "f32[16384, 4, 2560]" = torch.ops.aten.sub.Tensor(view_3, mul_4);  view_3 = mul_4 = None
        mul_5: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(sub, arg2_1);  sub = arg2_1 = None
        convert_element_type_4: "bf16[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(mul_5, torch.bfloat16);  mul_5 = None
        view_4: "bf16[16384, 10240]" = torch.ops.aten.view.default(convert_element_type_4, _shape_param_4);  convert_element_type_4 = _shape_param_4 = None
        return (convert_element_type_3, view_4)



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
