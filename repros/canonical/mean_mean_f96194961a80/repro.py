"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_flux_strided_qk_rms_norm_h24_d128_train
Pattern hash: f96194961a80
Shape hash: 04aebdfe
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
    def forward(self, arg0_1: "bf16[2, 1536, 9216]", arg1_1: "bf16[128]", arg2_1: "bf16[128]", _shape_param_0):
        # No stacktrace found for following nodes
        view: "bf16[2, 1536, 3, 24, 128]" = torch.ops.aten.view.default(arg0_1, _shape_param_0);  arg0_1 = _shape_param_0 = None
        unbind = torch.ops.aten.unbind.int(view, 2);  view = None
        getitem: "bf16[2, 1536, 24, 128]" = unbind[0]
        getitem_1: "bf16[2, 1536, 24, 128]" = unbind[1]
        getitem_2: "bf16[2, 1536, 24, 128]" = unbind[2];  unbind = None
        convert_element_type: "f32[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(getitem, torch.float32)
        pow_1: "f32[2, 1536, 24, 128]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[2, 1536, 24, 1]" = torch.ops.aten.mean.dim(pow_1, [3], True);  pow_1 = None
        add: "f32[2, 1536, 24, 1]" = torch.ops.aten.add.Scalar(mean, 1e-05);  mean = None
        rsqrt: "f32[2, 1536, 24, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_1: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None
        convert_element_type_1: "bf16[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        convert_element_type_2: "f32[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(getitem_1, torch.float32)
        pow_2: "f32[2, 1536, 24, 128]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_2, 2)
        mean_1: "f32[2, 1536, 24, 1]" = torch.ops.aten.mean.dim(pow_2, [3], True);  pow_2 = None
        add_1: "f32[2, 1536, 24, 1]" = torch.ops.aten.add.Scalar(mean_1, 1e-05);  mean_1 = None
        rsqrt_1: "f32[2, 1536, 24, 1]" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        mul_2: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_2, rsqrt_1);  convert_element_type_2 = None
        mul_3: "f32[2, 1536, 24, 128]" = torch.ops.aten.mul.Tensor(mul_2, arg2_1);  mul_2 = arg2_1 = None
        convert_element_type_3: "bf16[2, 1536, 24, 128]" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        return (getitem, getitem_1, getitem_2, rsqrt, convert_element_type_1, rsqrt_1, convert_element_type_3)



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
