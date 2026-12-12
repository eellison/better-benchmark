"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_deepseek_v4_mhc_sinkhorn_m4_train
Pattern hash: 5089f6099e1d
Shape hash: 13b09e85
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
    def forward(self, arg0_1: "f32[16384, 4, 4]", arg1_1: "f32[3]", arg2_1: "f32[16384, 4, 4]", arg3_1: "f32[24]", arg4_1: "f32[16384, 1, 4]", arg5_1: "f32[16384, 4]", arg6_1: "f32[16384, 4]", arg7_1: "f32[16384, 4]", arg8_1: "f32[16384, 4]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5, _shape_param_6, _shape_param_7, _shape_param_8, _shape_param_9, _shape_param_10, _shape_param_11, _shape_param_12, _shape_param_13, _shape_param_14, _shape_param_15, _shape_param_16, _shape_param_17, _shape_param_18, _shape_param_19, _shape_param_20, _shape_param_21, _shape_param_22, _shape_param_23, _shape_param_24, _shape_param_25, _shape_param_26, _shape_param_27, _shape_param_28, _shape_param_29, _shape_param_30, _shape_param_31, _shape_param_32, _shape_param_33, _shape_param_34, _shape_param_35, _shape_param_36, _shape_param_37, _shape_param_38, _shape_param_39, _shape_param_40, _shape_param_41, _shape_param_42, _shape_param_43, _shape_param_44, _shape_param_45, _shape_param_46):
        # No stacktrace found for following nodes
        neg: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(arg0_1)
        select: "f32[]" = torch.ops.aten.select.int(arg1_1, 0, 2)
        mul: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(arg2_1, select)
        slice_1: "f32[16]" = torch.ops.aten.slice.Tensor(arg3_1, 0, 8, 9223372036854775807)
        view: "f32[4, 4]" = torch.ops.aten.view.default(slice_1, _shape_param_0);  slice_1 = _shape_param_0 = None
        add: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(mul, view);  mul = view = None
        amax: "f32[16384, 4, 1]" = torch.ops.aten.amax.default(add, [-1], True)
        sub: "f32[16384, 4, 4]" = torch.ops.aten.sub.Tensor(add, amax);  add = amax = None
        exp: "f32[16384, 4, 4]" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        add_1: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div, 1e-06)
        sum_2: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(add_1, [-2], True)
        add_2: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_2, 1e-06);  sum_2 = None
        div_1: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_1, add_2);  add_1 = None
        sum_3: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_1, [-1], True)
        add_3: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_3, 1e-06);  sum_3 = None
        div_2: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_1, add_3)
        sum_4: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_2, [-2], True)
        add_4: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_4, 1e-06);  sum_4 = None
        div_3: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_2, add_4)
        sum_5: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_3, [-1], True)
        add_5: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_5, 1e-06);  sum_5 = None
        div_4: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_3, add_5)
        sum_6: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_4, [-2], True)
        add_6: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_6, 1e-06);  sum_6 = None
        div_5: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_4, add_6)
        sum_7: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_5, [-1], True)
        add_7: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_7, 1e-06);  sum_7 = None
        div_6: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_5, add_7)
        sum_8: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_6, [-2], True)
        add_8: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_8, 1e-06);  sum_8 = None
        div_7: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_6, add_8)
        sum_9: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_7, [-1], True)
        add_9: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_9, 1e-06);  sum_9 = None
        div_8: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_7, add_9)
        sum_10: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_8, [-2], True)
        add_10: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_10, 1e-06);  sum_10 = None
        div_9: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_8, add_10)
        sum_11: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_9, [-1], True)
        add_11: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_11, 1e-06);  sum_11 = None
        div_10: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_9, add_11)
        sum_12: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_10, [-2], True)
        add_12: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_12, 1e-06);  sum_12 = None
        div_11: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_10, add_12)
        sum_13: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_11, [-1], True)
        add_13: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_13, 1e-06);  sum_13 = None
        div_12: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_11, add_13)
        sum_14: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_12, [-2], True)
        add_14: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_14, 1e-06);  sum_14 = None
        div_13: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_12, add_14)
        sum_15: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_13, [-1], True)
        add_15: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_15, 1e-06);  sum_15 = None
        div_14: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_13, add_15)
        sum_16: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_14, [-2], True)
        add_16: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_16, 1e-06);  sum_16 = None
        div_15: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_14, add_16)
        sum_17: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_15, [-1], True)
        add_17: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_17, 1e-06);  sum_17 = None
        div_16: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_15, add_17)
        sum_18: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_16, [-2], True)
        add_18: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_18, 1e-06);  sum_18 = None
        div_17: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_16, add_18)
        sum_19: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_17, [-1], True)
        add_19: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_19, 1e-06);  sum_19 = None
        div_18: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_17, add_19)
        sum_20: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_18, [-2], True)
        add_20: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_20, 1e-06);  sum_20 = None
        div_19: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_18, add_20)
        sum_21: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_19, [-1], True)
        add_21: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_21, 1e-06);  sum_21 = None
        div_20: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_19, add_21)
        sum_22: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_20, [-2], True)
        add_22: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_22, 1e-06);  sum_22 = None
        div_21: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_20, add_22)
        sum_23: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_21, [-1], True)
        add_23: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_23, 1e-06);  sum_23 = None
        div_22: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_21, add_23)
        sum_24: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_22, [-2], True)
        add_24: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_24, 1e-06);  sum_24 = None
        div_23: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_22, add_24)
        sum_25: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_23, [-1], True)
        add_25: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_25, 1e-06);  sum_25 = None
        div_24: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_23, add_25)
        sum_26: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_24, [-2], True)
        add_26: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_26, 1e-06);  sum_26 = None
        div_25: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_24, add_26)
        sum_27: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_25, [-1], True)
        add_27: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_27, 1e-06);  sum_27 = None
        div_26: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_25, add_27)
        sum_28: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_26, [-2], True)
        add_28: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_28, 1e-06);  sum_28 = None
        div_27: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_26, add_28)
        sum_29: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_27, [-1], True)
        add_29: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_29, 1e-06);  sum_29 = None
        div_28: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_27, add_29)
        sum_30: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_28, [-2], True)
        add_30: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_30, 1e-06);  sum_30 = None
        div_29: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_28, add_30)
        sum_31: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_29, [-1], True)
        add_31: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_31, 1e-06);  sum_31 = None
        div_30: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_29, add_31)
        sum_32: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_30, [-2], True)
        add_32: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_32, 1e-06);  sum_32 = None
        div_31: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_30, add_32)
        sum_33: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_31, [-1], True)
        add_33: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_33, 1e-06);  sum_33 = None
        div_32: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_31, add_33)
        sum_34: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_32, [-2], True)
        add_34: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_34, 1e-06);  sum_34 = None
        div_33: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_32, add_34)
        sum_35: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_33, [-1], True)
        add_35: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_35, 1e-06);  sum_35 = None
        div_34: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_33, add_35)
        sum_36: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_34, [-2], True)
        add_36: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_36, 1e-06);  sum_36 = None
        div_35: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_34, add_36)
        sum_37: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_35, [-1], True)
        add_37: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_37, 1e-06);  sum_37 = None
        div_36: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_35, add_37)
        sum_38: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(div_36, [-2], True)
        add_38: "f32[16384, 1, 4]" = torch.ops.aten.add.Tensor(sum_38, 1e-06);  sum_38 = None
        div_37: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_36, add_38)
        sum_39: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(div_37, [-1], True)
        add_39: "f32[16384, 4, 1]" = torch.ops.aten.add.Tensor(sum_39, 1e-06);  sum_39 = None
        div_38: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_37, add_39)
        div_39: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_38, arg4_1)
        div_40: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_39, arg4_1);  div_39 = None
        mul_1: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg, div_40);  neg = div_40 = None
        div_41: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(arg0_1, arg4_1);  arg0_1 = arg4_1 = None
        sum_40: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_1, [1], True);  mul_1 = None
        expand: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_40, _shape_param_1);  sum_40 = _shape_param_1 = None
        add_40: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_41, expand);  div_41 = expand = None
        neg_1: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_40)
        div_42: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_38, add_39);  div_38 = None
        mul_2: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_1, div_42);  neg_1 = div_42 = None
        div_43: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_40, add_39);  add_40 = add_39 = None
        sum_41: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_2, [2], True);  mul_2 = None
        expand_1: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_41, _shape_param_2);  sum_41 = _shape_param_2 = None
        add_41: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_43, expand_1);  div_43 = expand_1 = None
        neg_2: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_41)
        div_44: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_37, add_38);  div_37 = None
        mul_3: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_2, div_44);  neg_2 = div_44 = None
        div_45: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_41, add_38);  add_41 = add_38 = None
        sum_42: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_3, [1], True);  mul_3 = None
        expand_2: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_42, _shape_param_3);  sum_42 = _shape_param_3 = None
        add_42: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_45, expand_2);  div_45 = expand_2 = None
        neg_3: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_42)
        div_46: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_36, add_37);  div_36 = None
        mul_4: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_3, div_46);  neg_3 = div_46 = None
        div_47: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_42, add_37);  add_42 = add_37 = None
        sum_43: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_4, [2], True);  mul_4 = None
        expand_3: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_43, _shape_param_4);  sum_43 = _shape_param_4 = None
        add_43: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_47, expand_3);  div_47 = expand_3 = None
        neg_4: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_43)
        div_48: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_35, add_36);  div_35 = None
        mul_5: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_4, div_48);  neg_4 = div_48 = None
        div_49: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_43, add_36);  add_43 = add_36 = None
        sum_44: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_5, [1], True);  mul_5 = None
        expand_4: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_44, _shape_param_5);  sum_44 = _shape_param_5 = None
        add_44: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_49, expand_4);  div_49 = expand_4 = None
        neg_5: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_44)
        div_50: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_34, add_35);  div_34 = None
        mul_6: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_5, div_50);  neg_5 = div_50 = None
        div_51: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_44, add_35);  add_44 = add_35 = None
        sum_45: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_6, [2], True);  mul_6 = None
        expand_5: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_45, _shape_param_6);  sum_45 = _shape_param_6 = None
        add_45: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_51, expand_5);  div_51 = expand_5 = None
        neg_6: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_45)
        div_52: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_33, add_34);  div_33 = None
        mul_7: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_6, div_52);  neg_6 = div_52 = None
        div_53: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_45, add_34);  add_45 = add_34 = None
        sum_46: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_7, [1], True);  mul_7 = None
        expand_6: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_46, _shape_param_7);  sum_46 = _shape_param_7 = None
        add_46: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_53, expand_6);  div_53 = expand_6 = None
        neg_7: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_46)
        div_54: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_32, add_33);  div_32 = None
        mul_8: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_7, div_54);  neg_7 = div_54 = None
        div_55: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_46, add_33);  add_46 = add_33 = None
        sum_47: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_8, [2], True);  mul_8 = None
        expand_7: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_47, _shape_param_8);  sum_47 = _shape_param_8 = None
        add_47: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_55, expand_7);  div_55 = expand_7 = None
        neg_8: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_47)
        div_56: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_31, add_32);  div_31 = None
        mul_9: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_8, div_56);  neg_8 = div_56 = None
        div_57: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_47, add_32);  add_47 = add_32 = None
        sum_48: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_9, [1], True);  mul_9 = None
        expand_8: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_48, _shape_param_9);  sum_48 = _shape_param_9 = None
        add_48: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_57, expand_8);  div_57 = expand_8 = None
        neg_9: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_48)
        div_58: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_30, add_31);  div_30 = None
        mul_10: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_9, div_58);  neg_9 = div_58 = None
        div_59: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_48, add_31);  add_48 = add_31 = None
        sum_49: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_10, [2], True);  mul_10 = None
        expand_9: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_49, _shape_param_10);  sum_49 = _shape_param_10 = None
        add_49: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_59, expand_9);  div_59 = expand_9 = None
        neg_10: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_49)
        div_60: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_29, add_30);  div_29 = None
        mul_11: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_10, div_60);  neg_10 = div_60 = None
        div_61: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_49, add_30);  add_49 = add_30 = None
        sum_50: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_11, [1], True);  mul_11 = None
        expand_10: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_50, _shape_param_11);  sum_50 = _shape_param_11 = None
        add_50: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_61, expand_10);  div_61 = expand_10 = None
        neg_11: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_50)
        div_62: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_28, add_29);  div_28 = None
        mul_12: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_11, div_62);  neg_11 = div_62 = None
        div_63: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_50, add_29);  add_50 = add_29 = None
        sum_51: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_12, [2], True);  mul_12 = None
        expand_11: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_51, _shape_param_12);  sum_51 = _shape_param_12 = None
        add_51: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_63, expand_11);  div_63 = expand_11 = None
        neg_12: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_51)
        div_64: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_27, add_28);  div_27 = None
        mul_13: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_12, div_64);  neg_12 = div_64 = None
        div_65: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_51, add_28);  add_51 = add_28 = None
        sum_52: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_13, [1], True);  mul_13 = None
        expand_12: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_52, _shape_param_13);  sum_52 = _shape_param_13 = None
        add_52: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_65, expand_12);  div_65 = expand_12 = None
        neg_13: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_52)
        div_66: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_26, add_27);  div_26 = None
        mul_14: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_13, div_66);  neg_13 = div_66 = None
        div_67: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_52, add_27);  add_52 = add_27 = None
        sum_53: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_14, [2], True);  mul_14 = None
        expand_13: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_53, _shape_param_14);  sum_53 = _shape_param_14 = None
        add_53: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_67, expand_13);  div_67 = expand_13 = None
        neg_14: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_53)
        div_68: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_25, add_26);  div_25 = None
        mul_15: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_14, div_68);  neg_14 = div_68 = None
        div_69: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_53, add_26);  add_53 = add_26 = None
        sum_54: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_15, [1], True);  mul_15 = None
        expand_14: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_54, _shape_param_15);  sum_54 = _shape_param_15 = None
        add_54: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_69, expand_14);  div_69 = expand_14 = None
        neg_15: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_54)
        div_70: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_24, add_25);  div_24 = None
        mul_16: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_15, div_70);  neg_15 = div_70 = None
        div_71: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_54, add_25);  add_54 = add_25 = None
        sum_55: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_16, [2], True);  mul_16 = None
        expand_15: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_55, _shape_param_16);  sum_55 = _shape_param_16 = None
        add_55: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_71, expand_15);  div_71 = expand_15 = None
        neg_16: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_55)
        div_72: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_23, add_24);  div_23 = None
        mul_17: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_16, div_72);  neg_16 = div_72 = None
        div_73: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_55, add_24);  add_55 = add_24 = None
        sum_56: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_17, [1], True);  mul_17 = None
        expand_16: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_56, _shape_param_17);  sum_56 = _shape_param_17 = None
        add_56: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_73, expand_16);  div_73 = expand_16 = None
        neg_17: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_56)
        div_74: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_22, add_23);  div_22 = None
        mul_18: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_17, div_74);  neg_17 = div_74 = None
        div_75: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_56, add_23);  add_56 = add_23 = None
        sum_57: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_18, [2], True);  mul_18 = None
        expand_17: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_57, _shape_param_18);  sum_57 = _shape_param_18 = None
        add_57: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_75, expand_17);  div_75 = expand_17 = None
        neg_18: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_57)
        div_76: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_21, add_22);  div_21 = None
        mul_19: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_18, div_76);  neg_18 = div_76 = None
        div_77: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_57, add_22);  add_57 = add_22 = None
        sum_58: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_19, [1], True);  mul_19 = None
        expand_18: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_58, _shape_param_19);  sum_58 = _shape_param_19 = None
        add_58: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_77, expand_18);  div_77 = expand_18 = None
        neg_19: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_58)
        div_78: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_20, add_21);  div_20 = None
        mul_20: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_19, div_78);  neg_19 = div_78 = None
        div_79: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_58, add_21);  add_58 = add_21 = None
        sum_59: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_20, [2], True);  mul_20 = None
        expand_19: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_59, _shape_param_20);  sum_59 = _shape_param_20 = None
        add_59: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_79, expand_19);  div_79 = expand_19 = None
        neg_20: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_59)
        div_80: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_19, add_20);  div_19 = None
        mul_21: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_20, div_80);  neg_20 = div_80 = None
        div_81: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_59, add_20);  add_59 = add_20 = None
        sum_60: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_21, [1], True);  mul_21 = None
        expand_20: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_60, _shape_param_21);  sum_60 = _shape_param_21 = None
        add_60: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_81, expand_20);  div_81 = expand_20 = None
        neg_21: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_60)
        div_82: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_18, add_19);  div_18 = None
        mul_22: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_21, div_82);  neg_21 = div_82 = None
        div_83: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_60, add_19);  add_60 = add_19 = None
        sum_61: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_22, [2], True);  mul_22 = None
        expand_21: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_61, _shape_param_22);  sum_61 = _shape_param_22 = None
        add_61: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_83, expand_21);  div_83 = expand_21 = None
        neg_22: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_61)
        div_84: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_17, add_18);  div_17 = None
        mul_23: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_22, div_84);  neg_22 = div_84 = None
        div_85: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_61, add_18);  add_61 = add_18 = None
        sum_62: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_23, [1], True);  mul_23 = None
        expand_22: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_62, _shape_param_23);  sum_62 = _shape_param_23 = None
        add_62: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_85, expand_22);  div_85 = expand_22 = None
        neg_23: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_62)
        div_86: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_16, add_17);  div_16 = None
        mul_24: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_23, div_86);  neg_23 = div_86 = None
        div_87: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_62, add_17);  add_62 = add_17 = None
        sum_63: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_24, [2], True);  mul_24 = None
        expand_23: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_63, _shape_param_24);  sum_63 = _shape_param_24 = None
        add_63: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_87, expand_23);  div_87 = expand_23 = None
        neg_24: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_63)
        div_88: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_15, add_16);  div_15 = None
        mul_25: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_24, div_88);  neg_24 = div_88 = None
        div_89: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_63, add_16);  add_63 = add_16 = None
        sum_64: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_25, [1], True);  mul_25 = None
        expand_24: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_64, _shape_param_25);  sum_64 = _shape_param_25 = None
        add_64: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_89, expand_24);  div_89 = expand_24 = None
        neg_25: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_64)
        div_90: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_14, add_15);  div_14 = None
        mul_26: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_25, div_90);  neg_25 = div_90 = None
        div_91: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_64, add_15);  add_64 = add_15 = None
        sum_65: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_26, [2], True);  mul_26 = None
        expand_25: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_65, _shape_param_26);  sum_65 = _shape_param_26 = None
        add_65: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_91, expand_25);  div_91 = expand_25 = None
        neg_26: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_65)
        div_92: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_13, add_14);  div_13 = None
        mul_27: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_26, div_92);  neg_26 = div_92 = None
        div_93: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_65, add_14);  add_65 = add_14 = None
        sum_66: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_27, [1], True);  mul_27 = None
        expand_26: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_66, _shape_param_27);  sum_66 = _shape_param_27 = None
        add_66: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_93, expand_26);  div_93 = expand_26 = None
        neg_27: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_66)
        div_94: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_12, add_13);  div_12 = None
        mul_28: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_27, div_94);  neg_27 = div_94 = None
        div_95: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_66, add_13);  add_66 = add_13 = None
        sum_67: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_28, [2], True);  mul_28 = None
        expand_27: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_67, _shape_param_28);  sum_67 = _shape_param_28 = None
        add_67: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_95, expand_27);  div_95 = expand_27 = None
        neg_28: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_67)
        div_96: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_11, add_12);  div_11 = None
        mul_29: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_28, div_96);  neg_28 = div_96 = None
        div_97: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_67, add_12);  add_67 = add_12 = None
        sum_68: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_29, [1], True);  mul_29 = None
        expand_28: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_68, _shape_param_29);  sum_68 = _shape_param_29 = None
        add_68: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_97, expand_28);  div_97 = expand_28 = None
        neg_29: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_68)
        div_98: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_10, add_11);  div_10 = None
        mul_30: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_29, div_98);  neg_29 = div_98 = None
        div_99: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_68, add_11);  add_68 = add_11 = None
        sum_69: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_30, [2], True);  mul_30 = None
        expand_29: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_69, _shape_param_30);  sum_69 = _shape_param_30 = None
        add_69: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_99, expand_29);  div_99 = expand_29 = None
        neg_30: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_69)
        div_100: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_9, add_10);  div_9 = None
        mul_31: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_30, div_100);  neg_30 = div_100 = None
        div_101: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_69, add_10);  add_69 = add_10 = None
        sum_70: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_31, [1], True);  mul_31 = None
        expand_30: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_70, _shape_param_31);  sum_70 = _shape_param_31 = None
        add_70: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_101, expand_30);  div_101 = expand_30 = None
        neg_31: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_70)
        div_102: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_8, add_9);  div_8 = None
        mul_32: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_31, div_102);  neg_31 = div_102 = None
        div_103: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_70, add_9);  add_70 = add_9 = None
        sum_71: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_32, [2], True);  mul_32 = None
        expand_31: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_71, _shape_param_32);  sum_71 = _shape_param_32 = None
        add_71: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_103, expand_31);  div_103 = expand_31 = None
        neg_32: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_71)
        div_104: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_7, add_8);  div_7 = None
        mul_33: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_32, div_104);  neg_32 = div_104 = None
        div_105: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_71, add_8);  add_71 = add_8 = None
        sum_72: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_33, [1], True);  mul_33 = None
        expand_32: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_72, _shape_param_33);  sum_72 = _shape_param_33 = None
        add_72: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_105, expand_32);  div_105 = expand_32 = None
        neg_33: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_72)
        div_106: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_6, add_7);  div_6 = None
        mul_34: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_33, div_106);  neg_33 = div_106 = None
        div_107: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_72, add_7);  add_72 = add_7 = None
        sum_73: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_34, [2], True);  mul_34 = None
        expand_33: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_73, _shape_param_34);  sum_73 = _shape_param_34 = None
        add_73: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_107, expand_33);  div_107 = expand_33 = None
        neg_34: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_73)
        div_108: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_5, add_6);  div_5 = None
        mul_35: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_34, div_108);  neg_34 = div_108 = None
        div_109: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_73, add_6);  add_73 = add_6 = None
        sum_74: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_35, [1], True);  mul_35 = None
        expand_34: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_74, _shape_param_35);  sum_74 = _shape_param_35 = None
        add_74: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_109, expand_34);  div_109 = expand_34 = None
        neg_35: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_74)
        div_110: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_4, add_5);  div_4 = None
        mul_36: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_35, div_110);  neg_35 = div_110 = None
        div_111: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_74, add_5);  add_74 = add_5 = None
        sum_75: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_36, [2], True);  mul_36 = None
        expand_35: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_75, _shape_param_36);  sum_75 = _shape_param_36 = None
        add_75: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_111, expand_35);  div_111 = expand_35 = None
        neg_36: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_75)
        div_112: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_3, add_4);  div_3 = None
        mul_37: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_36, div_112);  neg_36 = div_112 = None
        div_113: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_75, add_4);  add_75 = add_4 = None
        sum_76: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_37, [1], True);  mul_37 = None
        expand_36: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_76, _shape_param_37);  sum_76 = _shape_param_37 = None
        add_76: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_113, expand_36);  div_113 = expand_36 = None
        neg_37: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_76)
        div_114: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_2, add_3);  div_2 = None
        mul_38: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_37, div_114);  neg_37 = div_114 = None
        div_115: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_76, add_3);  add_76 = add_3 = None
        sum_77: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_38, [2], True);  mul_38 = None
        expand_37: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_77, _shape_param_38);  sum_77 = _shape_param_38 = None
        add_77: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_115, expand_37);  div_115 = expand_37 = None
        neg_38: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(add_77)
        div_116: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(div_1, add_2);  div_1 = None
        mul_39: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(neg_38, div_116);  neg_38 = div_116 = None
        div_117: "f32[16384, 4, 4]" = torch.ops.aten.div.Tensor(add_77, add_2);  add_77 = add_2 = None
        sum_78: "f32[16384, 1, 4]" = torch.ops.aten.sum.dim_IntList(mul_39, [1], True);  mul_39 = None
        expand_38: "f32[16384, 4, 4]" = torch.ops.aten.expand.default(sum_78, _shape_param_39);  sum_78 = _shape_param_39 = None
        add_78: "f32[16384, 4, 4]" = torch.ops.aten.add.Tensor(div_117, expand_38);  div_117 = expand_38 = None
        mul_40: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(add_78, div);  add_78 = None
        sum_79: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_40, [-1], True)
        neg_39: "f32[16384, 4, 4]" = torch.ops.aten.neg.default(div);  div = None
        fma: "f32[16384, 4, 4]" = torch.ops.prims.fma.default(neg_39, sum_79, mul_40);  neg_39 = sum_79 = mul_40 = None
        sum_80: "f32[1, 4, 4]" = torch.ops.aten.sum.dim_IntList(fma, [0], True)
        view_1: "f32[4, 4]" = torch.ops.aten.view.default(sum_80, _shape_param_40);  sum_80 = _shape_param_40 = None
        view_2: "f32[16]" = torch.ops.aten.view.default(view_1, _shape_param_41);  view_1 = _shape_param_41 = None
        full: "f32[24]" = torch.ops.aten.full.default(_shape_param_42, 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_42 = None
        slice_scatter: "f32[24]" = torch.ops.aten.slice_scatter.default(full, view_2, 0, 8, 9223372036854775807);  view_2 = None
        mul_41: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(fma, arg2_1);  arg2_1 = None
        mul_42: "f32[16384, 4, 4]" = torch.ops.aten.mul.Tensor(fma, select);  fma = select = None
        sum_81: "f32[]" = torch.ops.aten.sum.default(mul_41);  mul_41 = None
        full_1: "f32[3]" = torch.ops.aten.full.default(_shape_param_43, 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_43 = None
        select_scatter: "f32[3]" = torch.ops.aten.select_scatter.default(full_1, sum_81, 0, 2);  sum_81 = None
        mul_43: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(arg5_1, 2);  arg5_1 = None
        select_1: "f32[]" = torch.ops.aten.select.int(arg1_1, 0, 1)
        mul_44: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(arg6_1, select_1)
        slice_2: "f32[4]" = torch.ops.aten.slice.Tensor(arg3_1, 0, 4, 8)
        add_79: "f32[16384, 4]" = torch.ops.aten.add.Tensor(mul_44, slice_2);  mul_44 = slice_2 = None
        sigmoid: "f32[16384, 4]" = torch.ops.aten.sigmoid.default(add_79);  add_79 = None
        sub_1: "f32[16384, 4]" = torch.ops.aten.sub.Tensor(1, sigmoid)
        mul_45: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(sigmoid, sub_1);  sigmoid = sub_1 = None
        mul_46: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(mul_43, mul_45);  mul_43 = mul_45 = None
        sum_82: "f32[1, 4]" = torch.ops.aten.sum.dim_IntList(mul_46, [0], True)
        view_3: "f32[4]" = torch.ops.aten.view.default(sum_82, _shape_param_44);  sum_82 = _shape_param_44 = None
        slice_scatter_1: "f32[24]" = torch.ops.aten.slice_scatter.default(full, view_3, 0, 4, 8);  view_3 = None
        add_80: "f32[24]" = torch.ops.aten.add.Tensor(slice_scatter, slice_scatter_1);  slice_scatter = slice_scatter_1 = None
        mul_47: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(mul_46, arg6_1);  arg6_1 = None
        mul_48: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(mul_46, select_1);  mul_46 = select_1 = None
        sum_83: "f32[]" = torch.ops.aten.sum.default(mul_47);  mul_47 = None
        select_scatter_1: "f32[3]" = torch.ops.aten.select_scatter.default(full_1, sum_83, 0, 1);  sum_83 = None
        add_81: "f32[3]" = torch.ops.aten.add.Tensor(select_scatter, select_scatter_1);  select_scatter = select_scatter_1 = None
        select_2: "f32[]" = torch.ops.aten.select.int(arg1_1, 0, 0);  arg1_1 = None
        mul_49: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(arg7_1, select_2)
        slice_3: "f32[4]" = torch.ops.aten.slice.Tensor(arg3_1, 0, 0, 4);  arg3_1 = None
        add_82: "f32[16384, 4]" = torch.ops.aten.add.Tensor(mul_49, slice_3);  mul_49 = slice_3 = None
        sigmoid_1: "f32[16384, 4]" = torch.ops.aten.sigmoid.default(add_82);  add_82 = None
        sub_2: "f32[16384, 4]" = torch.ops.aten.sub.Tensor(1, sigmoid_1)
        mul_50: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(sigmoid_1, sub_2);  sigmoid_1 = sub_2 = None
        mul_51: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(arg8_1, mul_50);  arg8_1 = mul_50 = None
        sum_84: "f32[1, 4]" = torch.ops.aten.sum.dim_IntList(mul_51, [0], True)
        view_4: "f32[4]" = torch.ops.aten.view.default(sum_84, _shape_param_45);  sum_84 = _shape_param_45 = None
        slice_scatter_2: "f32[24]" = torch.ops.aten.slice_scatter.default(full, view_4, 0, 0, 4);  full = view_4 = None
        add_83: "f32[24]" = torch.ops.aten.add.Tensor(add_80, slice_scatter_2);  add_80 = slice_scatter_2 = None
        mul_52: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(mul_51, arg7_1);  arg7_1 = None
        mul_53: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(mul_51, select_2);  mul_51 = select_2 = None
        sum_85: "f32[]" = torch.ops.aten.sum.default(mul_52);  mul_52 = None
        select_scatter_2: "f32[3]" = torch.ops.aten.select_scatter.default(full_1, sum_85, 0, 0);  full_1 = sum_85 = None
        add_84: "f32[3]" = torch.ops.aten.add.Tensor(add_81, select_scatter_2);  add_81 = select_scatter_2 = None
        view_5: "f32[16384, 16]" = torch.ops.aten.view.default(mul_42, _shape_param_46);  mul_42 = _shape_param_46 = None
        cat: "f32[16384, 24]" = torch.ops.aten.cat.default([mul_53, mul_48, view_5], 1);  mul_53 = mul_48 = view_5 = None
        return (add_83, add_84, cat)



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
