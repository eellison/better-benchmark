"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_adamw_foreach_llama3_8b_layer_bf16_fp32_infer
Pattern hash: f0525b9c7155
Shape hash: 7b16f671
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
    def forward(self, arg0_1: "f32[]", arg1_1: "f32[]", arg2_1: "f32[]", arg3_1: "f32[]", arg4_1: "f32[]", arg5_1: "f32[]", arg6_1: "f32[]", arg7_1: "f32[]", arg8_1: "f32[]", arg9_1: "bf16[4096, 4096]", arg10_1: "bf16[1024, 4096]", arg11_1: "bf16[1024, 4096]", arg12_1: "bf16[4096, 4096]", arg13_1: "bf16[14336, 4096]", arg14_1: "bf16[4096, 14336]", arg15_1: "bf16[14336, 4096]", arg16_1: "f32[4096]", arg17_1: "f32[4096]", arg18_1: "bf16[4096, 4096]", arg19_1: "bf16[1024, 4096]", arg20_1: "bf16[1024, 4096]", arg21_1: "bf16[4096, 4096]", arg22_1: "bf16[14336, 4096]", arg23_1: "bf16[4096, 14336]", arg24_1: "bf16[14336, 4096]", arg25_1: "f32[4096]", arg26_1: "f32[4096]", arg27_1: "bf16[4096, 4096]", arg28_1: "bf16[1024, 4096]", arg29_1: "bf16[1024, 4096]", arg30_1: "bf16[4096, 4096]", arg31_1: "bf16[14336, 4096]", arg32_1: "bf16[4096, 14336]", arg33_1: "bf16[14336, 4096]", arg34_1: "f32[4096]", arg35_1: "f32[4096]", arg36_1: "bf16[4096, 4096]", arg37_1: "bf16[1024, 4096]", arg38_1: "bf16[1024, 4096]", arg39_1: "bf16[4096, 4096]", arg40_1: "bf16[14336, 4096]", arg41_1: "bf16[4096, 14336]", arg42_1: "bf16[14336, 4096]", arg43_1: "f32[4096]", arg44_1: "f32[4096]"):
        # No stacktrace found for following nodes
        _foreach_add = torch.ops.aten._foreach_add.Scalar([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1], 1)
        getitem: "f32[]" = _foreach_add[0]
        getitem_1: "f32[]" = _foreach_add[1]
        getitem_2: "f32[]" = _foreach_add[2]
        getitem_3: "f32[]" = _foreach_add[3]
        getitem_4: "f32[]" = _foreach_add[4]
        getitem_5: "f32[]" = _foreach_add[5]
        getitem_6: "f32[]" = _foreach_add[6]
        getitem_7: "f32[]" = _foreach_add[7]
        getitem_8: "f32[]" = _foreach_add[8];  _foreach_add = None
        _foreach_mul = torch.ops.aten._foreach_mul.Scalar([arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1], 0.99992)
        getitem_9: "bf16[4096, 4096]" = _foreach_mul[0]
        getitem_10: "bf16[1024, 4096]" = _foreach_mul[1]
        getitem_11: "bf16[1024, 4096]" = _foreach_mul[2]
        getitem_12: "bf16[4096, 4096]" = _foreach_mul[3]
        getitem_13: "bf16[14336, 4096]" = _foreach_mul[4]
        getitem_14: "bf16[4096, 14336]" = _foreach_mul[5]
        getitem_15: "bf16[14336, 4096]" = _foreach_mul[6]
        getitem_16: "f32[4096]" = _foreach_mul[7]
        getitem_17: "f32[4096]" = _foreach_mul[8];  _foreach_mul = None
        _foreach_mul_1 = torch.ops.aten._foreach_mul.Scalar([arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1], 0.95)
        getitem_18: "bf16[4096, 4096]" = _foreach_mul_1[0]
        getitem_19: "bf16[1024, 4096]" = _foreach_mul_1[1]
        getitem_20: "bf16[1024, 4096]" = _foreach_mul_1[2]
        getitem_21: "bf16[4096, 4096]" = _foreach_mul_1[3]
        getitem_22: "bf16[14336, 4096]" = _foreach_mul_1[4]
        getitem_23: "bf16[4096, 14336]" = _foreach_mul_1[5]
        getitem_24: "bf16[14336, 4096]" = _foreach_mul_1[6]
        getitem_25: "f32[4096]" = _foreach_mul_1[7]
        getitem_26: "f32[4096]" = _foreach_mul_1[8];  _foreach_mul_1 = None
        _foreach_addcmul = torch.ops.aten._foreach_addcmul.Scalar([getitem_18, getitem_19, getitem_20, getitem_21, getitem_22, getitem_23, getitem_24, getitem_25, getitem_26], [arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1], [arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1], 0.050000000000000044);  getitem_18 = getitem_19 = getitem_20 = getitem_21 = getitem_22 = getitem_23 = getitem_24 = getitem_25 = getitem_26 = None
        getitem_27: "bf16[4096, 4096]" = _foreach_addcmul[0]
        getitem_28: "bf16[1024, 4096]" = _foreach_addcmul[1]
        getitem_29: "bf16[1024, 4096]" = _foreach_addcmul[2]
        getitem_30: "bf16[4096, 4096]" = _foreach_addcmul[3]
        getitem_31: "bf16[14336, 4096]" = _foreach_addcmul[4]
        getitem_32: "bf16[4096, 14336]" = _foreach_addcmul[5]
        getitem_33: "bf16[14336, 4096]" = _foreach_addcmul[6]
        getitem_34: "f32[4096]" = _foreach_addcmul[7]
        getitem_35: "f32[4096]" = _foreach_addcmul[8];  _foreach_addcmul = None
        _foreach_pow = torch.ops.aten._foreach_pow.ScalarAndTensor(0.9, [getitem, getitem_1, getitem_2, getitem_3, getitem_4, getitem_5, getitem_6, getitem_7, getitem_8])
        getitem_36: "f32[]" = _foreach_pow[0]
        getitem_37: "f32[]" = _foreach_pow[1]
        getitem_38: "f32[]" = _foreach_pow[2]
        getitem_39: "f32[]" = _foreach_pow[3]
        getitem_40: "f32[]" = _foreach_pow[4]
        getitem_41: "f32[]" = _foreach_pow[5]
        getitem_42: "f32[]" = _foreach_pow[6]
        getitem_43: "f32[]" = _foreach_pow[7]
        getitem_44: "f32[]" = _foreach_pow[8];  _foreach_pow = None
        _foreach_pow_1 = torch.ops.aten._foreach_pow.ScalarAndTensor(0.95, [getitem, getitem_1, getitem_2, getitem_3, getitem_4, getitem_5, getitem_6, getitem_7, getitem_8])
        getitem_45: "f32[]" = _foreach_pow_1[0]
        getitem_46: "f32[]" = _foreach_pow_1[1]
        getitem_47: "f32[]" = _foreach_pow_1[2]
        getitem_48: "f32[]" = _foreach_pow_1[3]
        getitem_49: "f32[]" = _foreach_pow_1[4]
        getitem_50: "f32[]" = _foreach_pow_1[5]
        getitem_51: "f32[]" = _foreach_pow_1[6]
        getitem_52: "f32[]" = _foreach_pow_1[7]
        getitem_53: "f32[]" = _foreach_pow_1[8];  _foreach_pow_1 = None
        _foreach_sub = torch.ops.aten._foreach_sub.Scalar([getitem_36, getitem_37, getitem_38, getitem_39, getitem_40, getitem_41, getitem_42, getitem_43, getitem_44], 1);  getitem_36 = getitem_37 = getitem_38 = getitem_39 = getitem_40 = getitem_41 = getitem_42 = getitem_43 = getitem_44 = None
        getitem_54: "f32[]" = _foreach_sub[0]
        getitem_55: "f32[]" = _foreach_sub[1]
        getitem_56: "f32[]" = _foreach_sub[2]
        getitem_57: "f32[]" = _foreach_sub[3]
        getitem_58: "f32[]" = _foreach_sub[4]
        getitem_59: "f32[]" = _foreach_sub[5]
        getitem_60: "f32[]" = _foreach_sub[6]
        getitem_61: "f32[]" = _foreach_sub[7]
        getitem_62: "f32[]" = _foreach_sub[8];  _foreach_sub = None
        _foreach_sub_1 = torch.ops.aten._foreach_sub.Scalar([getitem_45, getitem_46, getitem_47, getitem_48, getitem_49, getitem_50, getitem_51, getitem_52, getitem_53], 1);  getitem_45 = getitem_46 = getitem_47 = getitem_48 = getitem_49 = getitem_50 = getitem_51 = getitem_52 = getitem_53 = None
        getitem_63: "f32[]" = _foreach_sub_1[0]
        getitem_64: "f32[]" = _foreach_sub_1[1]
        getitem_65: "f32[]" = _foreach_sub_1[2]
        getitem_66: "f32[]" = _foreach_sub_1[3]
        getitem_67: "f32[]" = _foreach_sub_1[4]
        getitem_68: "f32[]" = _foreach_sub_1[5]
        getitem_69: "f32[]" = _foreach_sub_1[6]
        getitem_70: "f32[]" = _foreach_sub_1[7]
        getitem_71: "f32[]" = _foreach_sub_1[8];  _foreach_sub_1 = None
        _foreach_neg = torch.ops.aten._foreach_neg.default([getitem_63, getitem_64, getitem_65, getitem_66, getitem_67, getitem_68, getitem_69, getitem_70, getitem_71]);  getitem_63 = getitem_64 = getitem_65 = getitem_66 = getitem_67 = getitem_68 = getitem_69 = getitem_70 = getitem_71 = None
        getitem_72: "f32[]" = _foreach_neg[0]
        getitem_73: "f32[]" = _foreach_neg[1]
        getitem_74: "f32[]" = _foreach_neg[2]
        getitem_75: "f32[]" = _foreach_neg[3]
        getitem_76: "f32[]" = _foreach_neg[4]
        getitem_77: "f32[]" = _foreach_neg[5]
        getitem_78: "f32[]" = _foreach_neg[6]
        getitem_79: "f32[]" = _foreach_neg[7]
        getitem_80: "f32[]" = _foreach_neg[8];  _foreach_neg = None
        _foreach_div = torch.ops.aten._foreach_div.Scalar([getitem_54, getitem_55, getitem_56, getitem_57, getitem_58, getitem_59, getitem_60, getitem_61, getitem_62], 0.0008);  getitem_54 = getitem_55 = getitem_56 = getitem_57 = getitem_58 = getitem_59 = getitem_60 = getitem_61 = getitem_62 = None
        getitem_81: "f32[]" = _foreach_div[0]
        getitem_82: "f32[]" = _foreach_div[1]
        getitem_83: "f32[]" = _foreach_div[2]
        getitem_84: "f32[]" = _foreach_div[3]
        getitem_85: "f32[]" = _foreach_div[4]
        getitem_86: "f32[]" = _foreach_div[5]
        getitem_87: "f32[]" = _foreach_div[6]
        getitem_88: "f32[]" = _foreach_div[7]
        getitem_89: "f32[]" = _foreach_div[8];  _foreach_div = None
        _foreach_reciprocal = torch.ops.aten._foreach_reciprocal.default([getitem_81, getitem_82, getitem_83, getitem_84, getitem_85, getitem_86, getitem_87, getitem_88, getitem_89]);  getitem_81 = getitem_82 = getitem_83 = getitem_84 = getitem_85 = getitem_86 = getitem_87 = getitem_88 = getitem_89 = None
        getitem_90: "f32[]" = _foreach_reciprocal[0]
        getitem_91: "f32[]" = _foreach_reciprocal[1]
        getitem_92: "f32[]" = _foreach_reciprocal[2]
        getitem_93: "f32[]" = _foreach_reciprocal[3]
        getitem_94: "f32[]" = _foreach_reciprocal[4]
        getitem_95: "f32[]" = _foreach_reciprocal[5]
        getitem_96: "f32[]" = _foreach_reciprocal[6]
        getitem_97: "f32[]" = _foreach_reciprocal[7]
        getitem_98: "f32[]" = _foreach_reciprocal[8];  _foreach_reciprocal = None
        _foreach_sqrt = torch.ops.aten._foreach_sqrt.default([getitem_72, getitem_73, getitem_74, getitem_75, getitem_76, getitem_77, getitem_78, getitem_79, getitem_80]);  getitem_72 = getitem_73 = getitem_74 = getitem_75 = getitem_76 = getitem_77 = getitem_78 = getitem_79 = getitem_80 = None
        getitem_99: "f32[]" = _foreach_sqrt[0]
        getitem_100: "f32[]" = _foreach_sqrt[1]
        getitem_101: "f32[]" = _foreach_sqrt[2]
        getitem_102: "f32[]" = _foreach_sqrt[3]
        getitem_103: "f32[]" = _foreach_sqrt[4]
        getitem_104: "f32[]" = _foreach_sqrt[5]
        getitem_105: "f32[]" = _foreach_sqrt[6]
        getitem_106: "f32[]" = _foreach_sqrt[7]
        getitem_107: "f32[]" = _foreach_sqrt[8];  _foreach_sqrt = None
        _foreach_sqrt_1 = torch.ops.aten._foreach_sqrt.default([getitem_27, getitem_28, getitem_29, getitem_30, getitem_31, getitem_32, getitem_33, getitem_34, getitem_35])
        getitem_108: "bf16[4096, 4096]" = _foreach_sqrt_1[0]
        getitem_109: "bf16[1024, 4096]" = _foreach_sqrt_1[1]
        getitem_110: "bf16[1024, 4096]" = _foreach_sqrt_1[2]
        getitem_111: "bf16[4096, 4096]" = _foreach_sqrt_1[3]
        getitem_112: "bf16[14336, 4096]" = _foreach_sqrt_1[4]
        getitem_113: "bf16[4096, 14336]" = _foreach_sqrt_1[5]
        getitem_114: "bf16[14336, 4096]" = _foreach_sqrt_1[6]
        getitem_115: "f32[4096]" = _foreach_sqrt_1[7]
        getitem_116: "f32[4096]" = _foreach_sqrt_1[8];  _foreach_sqrt_1 = None
        _foreach_div_1 = torch.ops.aten._foreach_div.List([getitem_108, getitem_109, getitem_110, getitem_111, getitem_112, getitem_113, getitem_114, getitem_115, getitem_116], [getitem_99, getitem_100, getitem_101, getitem_102, getitem_103, getitem_104, getitem_105, getitem_106, getitem_107]);  getitem_108 = getitem_109 = getitem_110 = getitem_111 = getitem_112 = getitem_113 = getitem_114 = getitem_115 = getitem_116 = getitem_99 = getitem_100 = getitem_101 = getitem_102 = getitem_103 = getitem_104 = getitem_105 = getitem_106 = getitem_107 = None
        getitem_117: "bf16[4096, 4096]" = _foreach_div_1[0]
        getitem_118: "bf16[1024, 4096]" = _foreach_div_1[1]
        getitem_119: "bf16[1024, 4096]" = _foreach_div_1[2]
        getitem_120: "bf16[4096, 4096]" = _foreach_div_1[3]
        getitem_121: "bf16[14336, 4096]" = _foreach_div_1[4]
        getitem_122: "bf16[4096, 14336]" = _foreach_div_1[5]
        getitem_123: "bf16[14336, 4096]" = _foreach_div_1[6]
        getitem_124: "f32[4096]" = _foreach_div_1[7]
        getitem_125: "f32[4096]" = _foreach_div_1[8];  _foreach_div_1 = None
        _foreach_add_1 = torch.ops.aten._foreach_add.Scalar([getitem_117, getitem_118, getitem_119, getitem_120, getitem_121, getitem_122, getitem_123, getitem_124, getitem_125], 1e-08);  getitem_117 = getitem_118 = getitem_119 = getitem_120 = getitem_121 = getitem_122 = getitem_123 = getitem_124 = getitem_125 = None
        getitem_126: "bf16[4096, 4096]" = _foreach_add_1[0]
        getitem_127: "bf16[1024, 4096]" = _foreach_add_1[1]
        getitem_128: "bf16[1024, 4096]" = _foreach_add_1[2]
        getitem_129: "bf16[4096, 4096]" = _foreach_add_1[3]
        getitem_130: "bf16[14336, 4096]" = _foreach_add_1[4]
        getitem_131: "bf16[4096, 14336]" = _foreach_add_1[5]
        getitem_132: "bf16[14336, 4096]" = _foreach_add_1[6]
        getitem_133: "f32[4096]" = _foreach_add_1[7]
        getitem_134: "f32[4096]" = _foreach_add_1[8];  _foreach_add_1 = None
        _foreach_div_2 = torch.ops.aten._foreach_div.List([getitem_126, getitem_127, getitem_128, getitem_129, getitem_130, getitem_131, getitem_132, getitem_133, getitem_134], [getitem_90, getitem_91, getitem_92, getitem_93, getitem_94, getitem_95, getitem_96, getitem_97, getitem_98]);  getitem_126 = getitem_127 = getitem_128 = getitem_129 = getitem_130 = getitem_131 = getitem_132 = getitem_133 = getitem_134 = getitem_90 = getitem_91 = getitem_92 = getitem_93 = getitem_94 = getitem_95 = getitem_96 = getitem_97 = getitem_98 = None
        getitem_135: "bf16[4096, 4096]" = _foreach_div_2[0]
        getitem_136: "bf16[1024, 4096]" = _foreach_div_2[1]
        getitem_137: "bf16[1024, 4096]" = _foreach_div_2[2]
        getitem_138: "bf16[4096, 4096]" = _foreach_div_2[3]
        getitem_139: "bf16[14336, 4096]" = _foreach_div_2[4]
        getitem_140: "bf16[4096, 14336]" = _foreach_div_2[5]
        getitem_141: "bf16[14336, 4096]" = _foreach_div_2[6]
        getitem_142: "f32[4096]" = _foreach_div_2[7]
        getitem_143: "f32[4096]" = _foreach_div_2[8];  _foreach_div_2 = None
        convert_element_type: "f32[4096, 4096]" = torch.ops.prims.convert_element_type.default(arg36_1, torch.float32)
        full: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_1: "f32[4096, 4096]" = torch.ops.prims.convert_element_type.default(arg27_1, torch.float32);  arg27_1 = None
        convert_element_type_2: "f32[4096, 4096]" = torch.ops.prims.convert_element_type.default(arg36_1, torch.float32)
        sub: "f32[4096, 4096]" = torch.ops.aten.sub.Tensor(convert_element_type_1, convert_element_type_2);  convert_element_type_1 = convert_element_type_2 = None
        addcmul: "f32[4096, 4096]" = torch.ops.aten.addcmul.default(convert_element_type, full, sub);  convert_element_type = full = sub = None
        convert_element_type_3: "bf16[4096, 4096]" = torch.ops.prims.convert_element_type.default(addcmul, torch.bfloat16);  addcmul = None
        convert_element_type_4: "f32[1024, 4096]" = torch.ops.prims.convert_element_type.default(arg37_1, torch.float32)
        full_1: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_5: "f32[1024, 4096]" = torch.ops.prims.convert_element_type.default(arg28_1, torch.float32);  arg28_1 = None
        convert_element_type_6: "f32[1024, 4096]" = torch.ops.prims.convert_element_type.default(arg37_1, torch.float32)
        sub_1: "f32[1024, 4096]" = torch.ops.aten.sub.Tensor(convert_element_type_5, convert_element_type_6);  convert_element_type_5 = convert_element_type_6 = None
        addcmul_1: "f32[1024, 4096]" = torch.ops.aten.addcmul.default(convert_element_type_4, full_1, sub_1);  convert_element_type_4 = full_1 = sub_1 = None
        convert_element_type_7: "bf16[1024, 4096]" = torch.ops.prims.convert_element_type.default(addcmul_1, torch.bfloat16);  addcmul_1 = None
        convert_element_type_8: "f32[1024, 4096]" = torch.ops.prims.convert_element_type.default(arg38_1, torch.float32)
        full_2: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_9: "f32[1024, 4096]" = torch.ops.prims.convert_element_type.default(arg29_1, torch.float32);  arg29_1 = None
        convert_element_type_10: "f32[1024, 4096]" = torch.ops.prims.convert_element_type.default(arg38_1, torch.float32)
        sub_2: "f32[1024, 4096]" = torch.ops.aten.sub.Tensor(convert_element_type_9, convert_element_type_10);  convert_element_type_9 = convert_element_type_10 = None
        addcmul_2: "f32[1024, 4096]" = torch.ops.aten.addcmul.default(convert_element_type_8, full_2, sub_2);  convert_element_type_8 = full_2 = sub_2 = None
        convert_element_type_11: "bf16[1024, 4096]" = torch.ops.prims.convert_element_type.default(addcmul_2, torch.bfloat16);  addcmul_2 = None
        convert_element_type_12: "f32[4096, 4096]" = torch.ops.prims.convert_element_type.default(arg39_1, torch.float32)
        full_3: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_13: "f32[4096, 4096]" = torch.ops.prims.convert_element_type.default(arg30_1, torch.float32);  arg30_1 = None
        convert_element_type_14: "f32[4096, 4096]" = torch.ops.prims.convert_element_type.default(arg39_1, torch.float32)
        sub_3: "f32[4096, 4096]" = torch.ops.aten.sub.Tensor(convert_element_type_13, convert_element_type_14);  convert_element_type_13 = convert_element_type_14 = None
        addcmul_3: "f32[4096, 4096]" = torch.ops.aten.addcmul.default(convert_element_type_12, full_3, sub_3);  convert_element_type_12 = full_3 = sub_3 = None
        convert_element_type_15: "bf16[4096, 4096]" = torch.ops.prims.convert_element_type.default(addcmul_3, torch.bfloat16);  addcmul_3 = None
        convert_element_type_16: "f32[14336, 4096]" = torch.ops.prims.convert_element_type.default(arg40_1, torch.float32)
        full_4: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_17: "f32[14336, 4096]" = torch.ops.prims.convert_element_type.default(arg31_1, torch.float32);  arg31_1 = None
        convert_element_type_18: "f32[14336, 4096]" = torch.ops.prims.convert_element_type.default(arg40_1, torch.float32)
        sub_4: "f32[14336, 4096]" = torch.ops.aten.sub.Tensor(convert_element_type_17, convert_element_type_18);  convert_element_type_17 = convert_element_type_18 = None
        addcmul_4: "f32[14336, 4096]" = torch.ops.aten.addcmul.default(convert_element_type_16, full_4, sub_4);  convert_element_type_16 = full_4 = sub_4 = None
        convert_element_type_19: "bf16[14336, 4096]" = torch.ops.prims.convert_element_type.default(addcmul_4, torch.bfloat16);  addcmul_4 = None
        convert_element_type_20: "f32[4096, 14336]" = torch.ops.prims.convert_element_type.default(arg41_1, torch.float32)
        full_5: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_21: "f32[4096, 14336]" = torch.ops.prims.convert_element_type.default(arg32_1, torch.float32);  arg32_1 = None
        convert_element_type_22: "f32[4096, 14336]" = torch.ops.prims.convert_element_type.default(arg41_1, torch.float32)
        sub_5: "f32[4096, 14336]" = torch.ops.aten.sub.Tensor(convert_element_type_21, convert_element_type_22);  convert_element_type_21 = convert_element_type_22 = None
        addcmul_5: "f32[4096, 14336]" = torch.ops.aten.addcmul.default(convert_element_type_20, full_5, sub_5);  convert_element_type_20 = full_5 = sub_5 = None
        convert_element_type_23: "bf16[4096, 14336]" = torch.ops.prims.convert_element_type.default(addcmul_5, torch.bfloat16);  addcmul_5 = None
        convert_element_type_24: "f32[14336, 4096]" = torch.ops.prims.convert_element_type.default(arg42_1, torch.float32)
        full_6: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_25: "f32[14336, 4096]" = torch.ops.prims.convert_element_type.default(arg33_1, torch.float32);  arg33_1 = None
        convert_element_type_26: "f32[14336, 4096]" = torch.ops.prims.convert_element_type.default(arg42_1, torch.float32)
        sub_6: "f32[14336, 4096]" = torch.ops.aten.sub.Tensor(convert_element_type_25, convert_element_type_26);  convert_element_type_25 = convert_element_type_26 = None
        addcmul_6: "f32[14336, 4096]" = torch.ops.aten.addcmul.default(convert_element_type_24, full_6, sub_6);  convert_element_type_24 = full_6 = sub_6 = None
        convert_element_type_27: "bf16[14336, 4096]" = torch.ops.prims.convert_element_type.default(addcmul_6, torch.bfloat16);  addcmul_6 = None
        full_7: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        sub_7: "f32[4096]" = torch.ops.aten.sub.Tensor(arg34_1, arg43_1);  arg34_1 = None
        addcmul_7: "f32[4096]" = torch.ops.aten.addcmul.default(arg43_1, full_7, sub_7);  full_7 = sub_7 = None
        full_8: "f32[]" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        sub_8: "f32[4096]" = torch.ops.aten.sub.Tensor(arg35_1, arg44_1);  arg35_1 = None
        addcmul_8: "f32[4096]" = torch.ops.aten.addcmul.default(arg44_1, full_8, sub_8);  full_8 = sub_8 = None
        _foreach_addcdiv = torch.ops.aten._foreach_addcdiv.Scalar([getitem_9, getitem_10, getitem_11, getitem_12, getitem_13, getitem_14, getitem_15, getitem_16, getitem_17], [convert_element_type_3, convert_element_type_7, convert_element_type_11, convert_element_type_15, convert_element_type_19, convert_element_type_23, convert_element_type_27, addcmul_7, addcmul_8], [getitem_135, getitem_136, getitem_137, getitem_138, getitem_139, getitem_140, getitem_141, getitem_142, getitem_143]);  getitem_9 = getitem_10 = getitem_11 = getitem_12 = getitem_13 = getitem_14 = getitem_15 = getitem_16 = getitem_17 = getitem_135 = getitem_136 = getitem_137 = getitem_138 = getitem_139 = getitem_140 = getitem_141 = getitem_142 = getitem_143 = None
        getitem_144: "bf16[4096, 4096]" = _foreach_addcdiv[0]
        getitem_145: "bf16[1024, 4096]" = _foreach_addcdiv[1]
        getitem_146: "bf16[1024, 4096]" = _foreach_addcdiv[2]
        getitem_147: "bf16[4096, 4096]" = _foreach_addcdiv[3]
        getitem_148: "bf16[14336, 4096]" = _foreach_addcdiv[4]
        getitem_149: "bf16[4096, 14336]" = _foreach_addcdiv[5]
        getitem_150: "bf16[14336, 4096]" = _foreach_addcdiv[6]
        getitem_151: "f32[4096]" = _foreach_addcdiv[7]
        getitem_152: "f32[4096]" = _foreach_addcdiv[8];  _foreach_addcdiv = None
        copy_: "bf16[4096, 4096]" = torch.ops.aten.copy_.default(arg9_1, getitem_144);  arg9_1 = getitem_144 = None
        copy__1: "bf16[1024, 4096]" = torch.ops.aten.copy_.default(arg10_1, getitem_145);  arg10_1 = getitem_145 = None
        copy__2: "bf16[1024, 4096]" = torch.ops.aten.copy_.default(arg11_1, getitem_146);  arg11_1 = getitem_146 = None
        copy__3: "bf16[4096, 4096]" = torch.ops.aten.copy_.default(arg12_1, getitem_147);  arg12_1 = getitem_147 = None
        copy__4: "bf16[14336, 4096]" = torch.ops.aten.copy_.default(arg13_1, getitem_148);  arg13_1 = getitem_148 = None
        copy__5: "bf16[4096, 14336]" = torch.ops.aten.copy_.default(arg14_1, getitem_149);  arg14_1 = getitem_149 = None
        copy__6: "bf16[14336, 4096]" = torch.ops.aten.copy_.default(arg15_1, getitem_150);  arg15_1 = getitem_150 = None
        copy__7: "f32[4096]" = torch.ops.aten.copy_.default(arg16_1, getitem_151);  arg16_1 = getitem_151 = None
        copy__8: "f32[4096]" = torch.ops.aten.copy_.default(arg17_1, getitem_152);  arg17_1 = getitem_152 = None
        copy__9: "f32[]" = torch.ops.aten.copy_.default(arg1_1, getitem_1);  arg1_1 = getitem_1 = None
        copy__10: "bf16[1024, 4096]" = torch.ops.aten.copy_.default(arg37_1, convert_element_type_7);  arg37_1 = convert_element_type_7 = None
        copy__11: "bf16[1024, 4096]" = torch.ops.aten.copy_.default(arg19_1, getitem_28);  arg19_1 = getitem_28 = None
        copy__12: "bf16[4096, 4096]" = torch.ops.aten.copy_.default(arg36_1, convert_element_type_3);  arg36_1 = convert_element_type_3 = None
        copy__13: "bf16[4096, 4096]" = torch.ops.aten.copy_.default(arg18_1, getitem_27);  arg18_1 = getitem_27 = None
        copy__14: "f32[]" = torch.ops.aten.copy_.default(arg0_1, getitem);  arg0_1 = getitem = None
        copy__15: "f32[]" = torch.ops.aten.copy_.default(arg2_1, getitem_2);  arg2_1 = getitem_2 = None
        copy__16: "f32[]" = torch.ops.aten.copy_.default(arg3_1, getitem_3);  arg3_1 = getitem_3 = None
        copy__17: "f32[]" = torch.ops.aten.copy_.default(arg4_1, getitem_4);  arg4_1 = getitem_4 = None
        copy__18: "f32[]" = torch.ops.aten.copy_.default(arg5_1, getitem_5);  arg5_1 = getitem_5 = None
        copy__19: "f32[]" = torch.ops.aten.copy_.default(arg6_1, getitem_6);  arg6_1 = getitem_6 = None
        copy__20: "f32[]" = torch.ops.aten.copy_.default(arg7_1, getitem_7);  arg7_1 = getitem_7 = None
        copy__21: "f32[]" = torch.ops.aten.copy_.default(arg8_1, getitem_8);  arg8_1 = getitem_8 = None
        copy__22: "bf16[1024, 4096]" = torch.ops.aten.copy_.default(arg38_1, convert_element_type_11);  arg38_1 = convert_element_type_11 = None
        copy__23: "bf16[4096, 4096]" = torch.ops.aten.copy_.default(arg39_1, convert_element_type_15);  arg39_1 = convert_element_type_15 = None
        copy__24: "bf16[14336, 4096]" = torch.ops.aten.copy_.default(arg40_1, convert_element_type_19);  arg40_1 = convert_element_type_19 = None
        copy__25: "bf16[4096, 14336]" = torch.ops.aten.copy_.default(arg41_1, convert_element_type_23);  arg41_1 = convert_element_type_23 = None
        copy__26: "bf16[14336, 4096]" = torch.ops.aten.copy_.default(arg42_1, convert_element_type_27);  arg42_1 = convert_element_type_27 = None
        copy__27: "f32[4096]" = torch.ops.aten.copy_.default(arg43_1, addcmul_7);  arg43_1 = addcmul_7 = None
        copy__28: "f32[4096]" = torch.ops.aten.copy_.default(arg44_1, addcmul_8);  arg44_1 = addcmul_8 = None
        copy__29: "bf16[1024, 4096]" = torch.ops.aten.copy_.default(arg20_1, getitem_29);  arg20_1 = getitem_29 = None
        copy__30: "bf16[4096, 4096]" = torch.ops.aten.copy_.default(arg21_1, getitem_30);  arg21_1 = getitem_30 = None
        copy__31: "bf16[14336, 4096]" = torch.ops.aten.copy_.default(arg22_1, getitem_31);  arg22_1 = getitem_31 = None
        copy__32: "bf16[4096, 14336]" = torch.ops.aten.copy_.default(arg23_1, getitem_32);  arg23_1 = getitem_32 = None
        copy__33: "bf16[14336, 4096]" = torch.ops.aten.copy_.default(arg24_1, getitem_33);  arg24_1 = getitem_33 = None
        copy__34: "f32[4096]" = torch.ops.aten.copy_.default(arg25_1, getitem_34);  arg25_1 = getitem_34 = None
        copy__35: "f32[4096]" = torch.ops.aten.copy_.default(arg26_1, getitem_35);  arg26_1 = getitem_35 = None
        return (copy_, copy__1, copy__2, copy__3, copy__4, copy__5, copy__6, copy__7, copy__8, copy__9, copy__10, copy__11, copy__12, copy__13, copy__14, copy__15, copy__16, copy__17, copy__18, copy__19, copy__20, copy__21, copy__22, copy__23, copy__24, copy__25, copy__26, copy__27, copy__28, copy__29, copy__30, copy__31, copy__32, copy__33, copy__34, copy__35)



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
