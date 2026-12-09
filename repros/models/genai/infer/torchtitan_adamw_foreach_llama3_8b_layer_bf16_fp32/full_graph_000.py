class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[4096, 4096][4096, 1]cuda:0", arg1_1: "bf16[1024, 4096][4096, 1]cuda:0", arg2_1: "bf16[1024, 4096][4096, 1]cuda:0", arg3_1: "bf16[4096, 4096][4096, 1]cuda:0", arg4_1: "bf16[14336, 4096][4096, 1]cuda:0", arg5_1: "bf16[4096, 14336][14336, 1]cuda:0", arg6_1: "bf16[14336, 4096][4096, 1]cuda:0", arg7_1: "f32[4096][1]cuda:0", arg8_1: "f32[4096][1]cuda:0", arg9_1: "f32[][]cuda:0", arg10_1: "bf16[1024, 4096][4096, 1]cuda:0", arg11_1: "bf16[1024, 4096][4096, 1]cuda:0", arg12_1: "bf16[4096, 4096][4096, 1]cuda:0", arg13_1: "bf16[4096, 4096][4096, 1]cuda:0", arg14_1: "f32[][]cuda:0", arg15_1: "f32[][]cuda:0", arg16_1: "f32[][]cuda:0", arg17_1: "f32[][]cuda:0", arg18_1: "f32[][]cuda:0", arg19_1: "f32[][]cuda:0", arg20_1: "f32[][]cuda:0", arg21_1: "f32[][]cuda:0", arg22_1: "bf16[1024, 4096][4096, 1]cuda:0", arg23_1: "bf16[4096, 4096][4096, 1]cuda:0", arg24_1: "bf16[14336, 4096][4096, 1]cuda:0", arg25_1: "bf16[4096, 14336][14336, 1]cuda:0", arg26_1: "bf16[14336, 4096][4096, 1]cuda:0", arg27_1: "f32[4096][1]cuda:0", arg28_1: "f32[4096][1]cuda:0", arg29_1: "bf16[1024, 4096][4096, 1]cuda:0", arg30_1: "bf16[4096, 4096][4096, 1]cuda:0", arg31_1: "bf16[14336, 4096][4096, 1]cuda:0", arg32_1: "bf16[4096, 14336][14336, 1]cuda:0", arg33_1: "bf16[14336, 4096][4096, 1]cuda:0", arg34_1: "f32[4096][1]cuda:0", arg35_1: "f32[4096][1]cuda:0", arg36_1: "bf16[4096, 4096][4096, 1]cuda:0", arg37_1: "bf16[1024, 4096][4096, 1]cuda:0", arg38_1: "bf16[1024, 4096][4096, 1]cuda:0", arg39_1: "bf16[4096, 4096][4096, 1]cuda:0", arg40_1: "bf16[14336, 4096][4096, 1]cuda:0", arg41_1: "bf16[4096, 14336][14336, 1]cuda:0", arg42_1: "bf16[14336, 4096][4096, 1]cuda:0", arg43_1: "f32[4096][1]cuda:0", arg44_1: "f32[4096][1]cuda:0"):
        # No stacktrace found for following nodes
        _foreach_add = torch.ops.aten._foreach_add.Scalar([arg14_1, arg9_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1], 1)
        getitem: "f32[][]cuda:0" = _foreach_add[0]
        getitem_1: "f32[][]cuda:0" = _foreach_add[1]
        getitem_2: "f32[][]cuda:0" = _foreach_add[2]
        getitem_3: "f32[][]cuda:0" = _foreach_add[3]
        getitem_4: "f32[][]cuda:0" = _foreach_add[4]
        getitem_5: "f32[][]cuda:0" = _foreach_add[5]
        getitem_6: "f32[][]cuda:0" = _foreach_add[6]
        getitem_7: "f32[][]cuda:0" = _foreach_add[7]
        getitem_8: "f32[][]cuda:0" = _foreach_add[8];  _foreach_add = None
        _foreach_mul = torch.ops.aten._foreach_mul.Scalar([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1], 0.99992)
        getitem_9: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_mul[0]
        getitem_10: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_mul[1]
        getitem_11: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_mul[2]
        getitem_12: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_mul[3]
        getitem_13: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_mul[4]
        getitem_14: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_mul[5]
        getitem_15: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_mul[6]
        getitem_16: "f32[4096][1]cuda:0" = _foreach_mul[7]
        getitem_17: "f32[4096][1]cuda:0" = _foreach_mul[8];  _foreach_mul = None
        _tensor_constant1: "f32[][]cuda:0" = self._tensor_constant1;  _tensor_constant1 = None
        _tensor_constant3: "f32[][]cuda:0" = self._tensor_constant3;  _tensor_constant3 = None
        _tensor_constant5: "f32[][]cuda:0" = self._tensor_constant5;  _tensor_constant5 = None
        _tensor_constant7: "f32[][]cuda:0" = self._tensor_constant7;  _tensor_constant7 = None
        _tensor_constant9: "f32[][]cuda:0" = self._tensor_constant9;  _tensor_constant9 = None
        _tensor_constant11: "f32[][]cuda:0" = self._tensor_constant11;  _tensor_constant11 = None
        _tensor_constant13: "f32[][]cuda:0" = self._tensor_constant13;  _tensor_constant13 = None
        _tensor_constant15: "f32[][]cuda:0" = self._tensor_constant15;  _tensor_constant15 = None
        _tensor_constant17: "f32[][]cuda:0" = self._tensor_constant17;  _tensor_constant17 = None
        _foreach_mul_1 = torch.ops.aten._foreach_mul.Scalar([arg13_1, arg11_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1], 0.95)
        getitem_18: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_mul_1[0]
        getitem_19: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_mul_1[1]
        getitem_20: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_mul_1[2]
        getitem_21: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_mul_1[3]
        getitem_22: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_mul_1[4]
        getitem_23: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_mul_1[5]
        getitem_24: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_mul_1[6]
        getitem_25: "f32[4096][1]cuda:0" = _foreach_mul_1[7]
        getitem_26: "f32[4096][1]cuda:0" = _foreach_mul_1[8];  _foreach_mul_1 = None
        _foreach_addcmul = torch.ops.aten._foreach_addcmul.Scalar([getitem_18, getitem_19, getitem_20, getitem_21, getitem_22, getitem_23, getitem_24, getitem_25, getitem_26], [arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1], [arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1], 0.050000000000000044);  getitem_18 = getitem_19 = getitem_20 = getitem_21 = getitem_22 = getitem_23 = getitem_24 = getitem_25 = getitem_26 = None
        getitem_27: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_addcmul[0]
        getitem_28: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_addcmul[1]
        getitem_29: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_addcmul[2]
        getitem_30: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_addcmul[3]
        getitem_31: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_addcmul[4]
        getitem_32: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_addcmul[5]
        getitem_33: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_addcmul[6]
        getitem_34: "f32[4096][1]cuda:0" = _foreach_addcmul[7]
        getitem_35: "f32[4096][1]cuda:0" = _foreach_addcmul[8];  _foreach_addcmul = None
        _foreach_pow = torch.ops.aten._foreach_pow.ScalarAndTensor(0.9, [getitem, getitem_1, getitem_2, getitem_3, getitem_4, getitem_5, getitem_6, getitem_7, getitem_8])
        getitem_36: "f32[][]cuda:0" = _foreach_pow[0]
        getitem_37: "f32[][]cuda:0" = _foreach_pow[1]
        getitem_38: "f32[][]cuda:0" = _foreach_pow[2]
        getitem_39: "f32[][]cuda:0" = _foreach_pow[3]
        getitem_40: "f32[][]cuda:0" = _foreach_pow[4]
        getitem_41: "f32[][]cuda:0" = _foreach_pow[5]
        getitem_42: "f32[][]cuda:0" = _foreach_pow[6]
        getitem_43: "f32[][]cuda:0" = _foreach_pow[7]
        getitem_44: "f32[][]cuda:0" = _foreach_pow[8];  _foreach_pow = None
        _foreach_pow_1 = torch.ops.aten._foreach_pow.ScalarAndTensor(0.95, [getitem, getitem_1, getitem_2, getitem_3, getitem_4, getitem_5, getitem_6, getitem_7, getitem_8])
        getitem_45: "f32[][]cuda:0" = _foreach_pow_1[0]
        getitem_46: "f32[][]cuda:0" = _foreach_pow_1[1]
        getitem_47: "f32[][]cuda:0" = _foreach_pow_1[2]
        getitem_48: "f32[][]cuda:0" = _foreach_pow_1[3]
        getitem_49: "f32[][]cuda:0" = _foreach_pow_1[4]
        getitem_50: "f32[][]cuda:0" = _foreach_pow_1[5]
        getitem_51: "f32[][]cuda:0" = _foreach_pow_1[6]
        getitem_52: "f32[][]cuda:0" = _foreach_pow_1[7]
        getitem_53: "f32[][]cuda:0" = _foreach_pow_1[8];  _foreach_pow_1 = None
        _foreach_sub = torch.ops.aten._foreach_sub.Scalar([getitem_36, getitem_37, getitem_38, getitem_39, getitem_40, getitem_41, getitem_42, getitem_43, getitem_44], 1);  getitem_36 = getitem_37 = getitem_38 = getitem_39 = getitem_40 = getitem_41 = getitem_42 = getitem_43 = getitem_44 = None
        getitem_54: "f32[][]cuda:0" = _foreach_sub[0]
        getitem_55: "f32[][]cuda:0" = _foreach_sub[1]
        getitem_56: "f32[][]cuda:0" = _foreach_sub[2]
        getitem_57: "f32[][]cuda:0" = _foreach_sub[3]
        getitem_58: "f32[][]cuda:0" = _foreach_sub[4]
        getitem_59: "f32[][]cuda:0" = _foreach_sub[5]
        getitem_60: "f32[][]cuda:0" = _foreach_sub[6]
        getitem_61: "f32[][]cuda:0" = _foreach_sub[7]
        getitem_62: "f32[][]cuda:0" = _foreach_sub[8];  _foreach_sub = None
        _foreach_sub_1 = torch.ops.aten._foreach_sub.Scalar([getitem_45, getitem_46, getitem_47, getitem_48, getitem_49, getitem_50, getitem_51, getitem_52, getitem_53], 1);  getitem_45 = getitem_46 = getitem_47 = getitem_48 = getitem_49 = getitem_50 = getitem_51 = getitem_52 = getitem_53 = None
        getitem_63: "f32[][]cuda:0" = _foreach_sub_1[0]
        getitem_64: "f32[][]cuda:0" = _foreach_sub_1[1]
        getitem_65: "f32[][]cuda:0" = _foreach_sub_1[2]
        getitem_66: "f32[][]cuda:0" = _foreach_sub_1[3]
        getitem_67: "f32[][]cuda:0" = _foreach_sub_1[4]
        getitem_68: "f32[][]cuda:0" = _foreach_sub_1[5]
        getitem_69: "f32[][]cuda:0" = _foreach_sub_1[6]
        getitem_70: "f32[][]cuda:0" = _foreach_sub_1[7]
        getitem_71: "f32[][]cuda:0" = _foreach_sub_1[8];  _foreach_sub_1 = None
        _foreach_neg = torch.ops.aten._foreach_neg.default([getitem_63, getitem_64, getitem_65, getitem_66, getitem_67, getitem_68, getitem_69, getitem_70, getitem_71]);  getitem_63 = getitem_64 = getitem_65 = getitem_66 = getitem_67 = getitem_68 = getitem_69 = getitem_70 = getitem_71 = None
        getitem_72: "f32[][]cuda:0" = _foreach_neg[0]
        getitem_73: "f32[][]cuda:0" = _foreach_neg[1]
        getitem_74: "f32[][]cuda:0" = _foreach_neg[2]
        getitem_75: "f32[][]cuda:0" = _foreach_neg[3]
        getitem_76: "f32[][]cuda:0" = _foreach_neg[4]
        getitem_77: "f32[][]cuda:0" = _foreach_neg[5]
        getitem_78: "f32[][]cuda:0" = _foreach_neg[6]
        getitem_79: "f32[][]cuda:0" = _foreach_neg[7]
        getitem_80: "f32[][]cuda:0" = _foreach_neg[8];  _foreach_neg = None
        _foreach_div = torch.ops.aten._foreach_div.Scalar([getitem_54, getitem_55, getitem_56, getitem_57, getitem_58, getitem_59, getitem_60, getitem_61, getitem_62], 0.0008);  getitem_54 = getitem_55 = getitem_56 = getitem_57 = getitem_58 = getitem_59 = getitem_60 = getitem_61 = getitem_62 = None
        getitem_81: "f32[][]cuda:0" = _foreach_div[0]
        getitem_82: "f32[][]cuda:0" = _foreach_div[1]
        getitem_83: "f32[][]cuda:0" = _foreach_div[2]
        getitem_84: "f32[][]cuda:0" = _foreach_div[3]
        getitem_85: "f32[][]cuda:0" = _foreach_div[4]
        getitem_86: "f32[][]cuda:0" = _foreach_div[5]
        getitem_87: "f32[][]cuda:0" = _foreach_div[6]
        getitem_88: "f32[][]cuda:0" = _foreach_div[7]
        getitem_89: "f32[][]cuda:0" = _foreach_div[8];  _foreach_div = None
        _foreach_reciprocal = torch.ops.aten._foreach_reciprocal.default([getitem_81, getitem_82, getitem_83, getitem_84, getitem_85, getitem_86, getitem_87, getitem_88, getitem_89]);  getitem_81 = getitem_82 = getitem_83 = getitem_84 = getitem_85 = getitem_86 = getitem_87 = getitem_88 = getitem_89 = None
        getitem_90: "f32[][]cuda:0" = _foreach_reciprocal[0]
        getitem_91: "f32[][]cuda:0" = _foreach_reciprocal[1]
        getitem_92: "f32[][]cuda:0" = _foreach_reciprocal[2]
        getitem_93: "f32[][]cuda:0" = _foreach_reciprocal[3]
        getitem_94: "f32[][]cuda:0" = _foreach_reciprocal[4]
        getitem_95: "f32[][]cuda:0" = _foreach_reciprocal[5]
        getitem_96: "f32[][]cuda:0" = _foreach_reciprocal[6]
        getitem_97: "f32[][]cuda:0" = _foreach_reciprocal[7]
        getitem_98: "f32[][]cuda:0" = _foreach_reciprocal[8];  _foreach_reciprocal = None
        _foreach_sqrt = torch.ops.aten._foreach_sqrt.default([getitem_72, getitem_73, getitem_74, getitem_75, getitem_76, getitem_77, getitem_78, getitem_79, getitem_80]);  getitem_72 = getitem_73 = getitem_74 = getitem_75 = getitem_76 = getitem_77 = getitem_78 = getitem_79 = getitem_80 = None
        getitem_99: "f32[][]cuda:0" = _foreach_sqrt[0]
        getitem_100: "f32[][]cuda:0" = _foreach_sqrt[1]
        getitem_101: "f32[][]cuda:0" = _foreach_sqrt[2]
        getitem_102: "f32[][]cuda:0" = _foreach_sqrt[3]
        getitem_103: "f32[][]cuda:0" = _foreach_sqrt[4]
        getitem_104: "f32[][]cuda:0" = _foreach_sqrt[5]
        getitem_105: "f32[][]cuda:0" = _foreach_sqrt[6]
        getitem_106: "f32[][]cuda:0" = _foreach_sqrt[7]
        getitem_107: "f32[][]cuda:0" = _foreach_sqrt[8];  _foreach_sqrt = None
        _foreach_sqrt_1 = torch.ops.aten._foreach_sqrt.default([getitem_27, getitem_28, getitem_29, getitem_30, getitem_31, getitem_32, getitem_33, getitem_34, getitem_35])
        getitem_108: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_sqrt_1[0]
        getitem_109: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_sqrt_1[1]
        getitem_110: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_sqrt_1[2]
        getitem_111: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_sqrt_1[3]
        getitem_112: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_sqrt_1[4]
        getitem_113: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_sqrt_1[5]
        getitem_114: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_sqrt_1[6]
        getitem_115: "f32[4096][1]cuda:0" = _foreach_sqrt_1[7]
        getitem_116: "f32[4096][1]cuda:0" = _foreach_sqrt_1[8];  _foreach_sqrt_1 = None
        _foreach_div_1 = torch.ops.aten._foreach_div.List([getitem_108, getitem_109, getitem_110, getitem_111, getitem_112, getitem_113, getitem_114, getitem_115, getitem_116], [getitem_99, getitem_100, getitem_101, getitem_102, getitem_103, getitem_104, getitem_105, getitem_106, getitem_107]);  getitem_108 = getitem_109 = getitem_110 = getitem_111 = getitem_112 = getitem_113 = getitem_114 = getitem_115 = getitem_116 = getitem_99 = getitem_100 = getitem_101 = getitem_102 = getitem_103 = getitem_104 = getitem_105 = getitem_106 = getitem_107 = None
        getitem_117: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_div_1[0]
        getitem_118: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_div_1[1]
        getitem_119: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_div_1[2]
        getitem_120: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_div_1[3]
        getitem_121: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_div_1[4]
        getitem_122: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_div_1[5]
        getitem_123: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_div_1[6]
        getitem_124: "f32[4096][1]cuda:0" = _foreach_div_1[7]
        getitem_125: "f32[4096][1]cuda:0" = _foreach_div_1[8];  _foreach_div_1 = None
        _foreach_add_1 = torch.ops.aten._foreach_add.Scalar([getitem_117, getitem_118, getitem_119, getitem_120, getitem_121, getitem_122, getitem_123, getitem_124, getitem_125], 1e-08);  getitem_117 = getitem_118 = getitem_119 = getitem_120 = getitem_121 = getitem_122 = getitem_123 = getitem_124 = getitem_125 = None
        getitem_126: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_add_1[0]
        getitem_127: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_add_1[1]
        getitem_128: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_add_1[2]
        getitem_129: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_add_1[3]
        getitem_130: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_add_1[4]
        getitem_131: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_add_1[5]
        getitem_132: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_add_1[6]
        getitem_133: "f32[4096][1]cuda:0" = _foreach_add_1[7]
        getitem_134: "f32[4096][1]cuda:0" = _foreach_add_1[8];  _foreach_add_1 = None
        _foreach_div_2 = torch.ops.aten._foreach_div.List([getitem_126, getitem_127, getitem_128, getitem_129, getitem_130, getitem_131, getitem_132, getitem_133, getitem_134], [getitem_90, getitem_91, getitem_92, getitem_93, getitem_94, getitem_95, getitem_96, getitem_97, getitem_98]);  getitem_126 = getitem_127 = getitem_128 = getitem_129 = getitem_130 = getitem_131 = getitem_132 = getitem_133 = getitem_134 = getitem_90 = getitem_91 = getitem_92 = getitem_93 = getitem_94 = getitem_95 = getitem_96 = getitem_97 = getitem_98 = None
        getitem_135: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_div_2[0]
        getitem_136: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_div_2[1]
        getitem_137: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_div_2[2]
        getitem_138: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_div_2[3]
        getitem_139: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_div_2[4]
        getitem_140: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_div_2[5]
        getitem_141: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_div_2[6]
        getitem_142: "f32[4096][1]cuda:0" = _foreach_div_2[7]
        getitem_143: "f32[4096][1]cuda:0" = _foreach_div_2[8];  _foreach_div_2 = None
        convert_element_type: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg12_1, torch.float32)
        full_default: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_1: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg36_1, torch.float32);  arg36_1 = None
        convert_element_type_2: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg12_1, torch.float32)
        sub: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_1, convert_element_type_2);  convert_element_type_1 = convert_element_type_2 = None
        addcmul: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.addcmul.default(convert_element_type, full_default, sub);  convert_element_type = full_default = sub = None
        convert_element_type_3: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(addcmul, torch.bfloat16);  addcmul = None
        convert_element_type_4: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg10_1, torch.float32)
        full_default_1: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_5: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg37_1, torch.float32);  arg37_1 = None
        convert_element_type_6: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg10_1, torch.float32)
        sub_1: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_5, convert_element_type_6);  convert_element_type_5 = convert_element_type_6 = None
        addcmul_1: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.addcmul.default(convert_element_type_4, full_default_1, sub_1);  convert_element_type_4 = full_default_1 = sub_1 = None
        convert_element_type_7: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(addcmul_1, torch.bfloat16);  addcmul_1 = None
        convert_element_type_8: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg22_1, torch.float32)
        full_default_2: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_9: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg38_1, torch.float32);  arg38_1 = None
        convert_element_type_10: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg22_1, torch.float32)
        sub_2: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_9, convert_element_type_10);  convert_element_type_9 = convert_element_type_10 = None
        addcmul_2: "f32[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.addcmul.default(convert_element_type_8, full_default_2, sub_2);  convert_element_type_8 = full_default_2 = sub_2 = None
        convert_element_type_11: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(addcmul_2, torch.bfloat16);  addcmul_2 = None
        convert_element_type_12: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg23_1, torch.float32)
        full_default_3: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_13: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg39_1, torch.float32);  arg39_1 = None
        convert_element_type_14: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg23_1, torch.float32)
        sub_3: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_13, convert_element_type_14);  convert_element_type_13 = convert_element_type_14 = None
        addcmul_3: "f32[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.addcmul.default(convert_element_type_12, full_default_3, sub_3);  convert_element_type_12 = full_default_3 = sub_3 = None
        convert_element_type_15: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(addcmul_3, torch.bfloat16);  addcmul_3 = None
        convert_element_type_16: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg24_1, torch.float32)
        full_default_4: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_17: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg40_1, torch.float32);  arg40_1 = None
        convert_element_type_18: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg24_1, torch.float32)
        sub_4: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_17, convert_element_type_18);  convert_element_type_17 = convert_element_type_18 = None
        addcmul_4: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.addcmul.default(convert_element_type_16, full_default_4, sub_4);  convert_element_type_16 = full_default_4 = sub_4 = None
        convert_element_type_19: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(addcmul_4, torch.bfloat16);  addcmul_4 = None
        convert_element_type_20: "f32[4096, 14336][14336, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg25_1, torch.float32)
        full_default_5: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_21: "f32[4096, 14336][14336, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg41_1, torch.float32);  arg41_1 = None
        convert_element_type_22: "f32[4096, 14336][14336, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg25_1, torch.float32)
        sub_5: "f32[4096, 14336][14336, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_21, convert_element_type_22);  convert_element_type_21 = convert_element_type_22 = None
        addcmul_5: "f32[4096, 14336][14336, 1]cuda:0" = torch.ops.aten.addcmul.default(convert_element_type_20, full_default_5, sub_5);  convert_element_type_20 = full_default_5 = sub_5 = None
        convert_element_type_23: "bf16[4096, 14336][14336, 1]cuda:0" = torch.ops.prims.convert_element_type.default(addcmul_5, torch.bfloat16);  addcmul_5 = None
        convert_element_type_24: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg26_1, torch.float32)
        full_default_6: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        convert_element_type_25: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg42_1, torch.float32);  arg42_1 = None
        convert_element_type_26: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg26_1, torch.float32)
        sub_6: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_25, convert_element_type_26);  convert_element_type_25 = convert_element_type_26 = None
        addcmul_6: "f32[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.addcmul.default(convert_element_type_24, full_default_6, sub_6);  convert_element_type_24 = full_default_6 = sub_6 = None
        convert_element_type_27: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(addcmul_6, torch.bfloat16);  addcmul_6 = None
        full_default_7: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        sub_7: "f32[4096][1]cuda:0" = torch.ops.aten.sub.Tensor(arg43_1, arg27_1);  arg43_1 = None
        addcmul_7: "f32[4096][1]cuda:0" = torch.ops.aten.addcmul.default(arg27_1, full_default_7, sub_7);  full_default_7 = sub_7 = None
        full_default_8: "f32[][]cuda:0" = torch.ops.aten.full.default([], 0.10000000149011612, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        sub_8: "f32[4096][1]cuda:0" = torch.ops.aten.sub.Tensor(arg44_1, arg28_1);  arg44_1 = None
        addcmul_8: "f32[4096][1]cuda:0" = torch.ops.aten.addcmul.default(arg28_1, full_default_8, sub_8);  full_default_8 = sub_8 = None
        _foreach_addcdiv = torch.ops.aten._foreach_addcdiv.Scalar([getitem_9, getitem_10, getitem_11, getitem_12, getitem_13, getitem_14, getitem_15, getitem_16, getitem_17], [convert_element_type_3, convert_element_type_7, convert_element_type_11, convert_element_type_15, convert_element_type_19, convert_element_type_23, convert_element_type_27, addcmul_7, addcmul_8], [getitem_135, getitem_136, getitem_137, getitem_138, getitem_139, getitem_140, getitem_141, getitem_142, getitem_143]);  getitem_9 = getitem_10 = getitem_11 = getitem_12 = getitem_13 = getitem_14 = getitem_15 = getitem_16 = getitem_17 = getitem_135 = getitem_136 = getitem_137 = getitem_138 = getitem_139 = getitem_140 = getitem_141 = getitem_142 = getitem_143 = None
        getitem_144: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_addcdiv[0]
        getitem_145: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_addcdiv[1]
        getitem_146: "bf16[1024, 4096][4096, 1]cuda:0" = _foreach_addcdiv[2]
        getitem_147: "bf16[4096, 4096][4096, 1]cuda:0" = _foreach_addcdiv[3]
        getitem_148: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_addcdiv[4]
        getitem_149: "bf16[4096, 14336][14336, 1]cuda:0" = _foreach_addcdiv[5]
        getitem_150: "bf16[14336, 4096][4096, 1]cuda:0" = _foreach_addcdiv[6]
        getitem_151: "f32[4096][1]cuda:0" = _foreach_addcdiv[7]
        getitem_152: "f32[4096][1]cuda:0" = _foreach_addcdiv[8];  _foreach_addcdiv = None
        copy_: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg0_1, getitem_144);  arg0_1 = getitem_144 = copy_ = None
        copy__1: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg1_1, getitem_145);  arg1_1 = getitem_145 = copy__1 = None
        copy__2: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg2_1, getitem_146);  arg2_1 = getitem_146 = copy__2 = None
        copy__3: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg3_1, getitem_147);  arg3_1 = getitem_147 = copy__3 = None
        copy__4: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg4_1, getitem_148);  arg4_1 = getitem_148 = copy__4 = None
        copy__5: "bf16[4096, 14336][14336, 1]cuda:0" = torch.ops.aten.copy_.default(arg5_1, getitem_149);  arg5_1 = getitem_149 = copy__5 = None
        copy__6: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg6_1, getitem_150);  arg6_1 = getitem_150 = copy__6 = None
        copy__7: "f32[4096][1]cuda:0" = torch.ops.aten.copy_.default(arg7_1, getitem_151);  arg7_1 = getitem_151 = copy__7 = None
        copy__8: "f32[4096][1]cuda:0" = torch.ops.aten.copy_.default(arg8_1, getitem_152);  arg8_1 = getitem_152 = copy__8 = None
        copy__9: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg9_1, getitem_1);  arg9_1 = getitem_1 = copy__9 = None
        copy__10: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg10_1, convert_element_type_7);  arg10_1 = convert_element_type_7 = copy__10 = None
        copy__11: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg11_1, getitem_28);  arg11_1 = getitem_28 = copy__11 = None
        copy__12: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg12_1, convert_element_type_3);  arg12_1 = convert_element_type_3 = copy__12 = None
        copy__13: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg13_1, getitem_27);  arg13_1 = getitem_27 = copy__13 = None
        copy__14: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg14_1, getitem);  arg14_1 = getitem = copy__14 = None
        copy__15: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg15_1, getitem_2);  arg15_1 = getitem_2 = copy__15 = None
        copy__16: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg16_1, getitem_3);  arg16_1 = getitem_3 = copy__16 = None
        copy__17: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg17_1, getitem_4);  arg17_1 = getitem_4 = copy__17 = None
        copy__18: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg18_1, getitem_5);  arg18_1 = getitem_5 = copy__18 = None
        copy__19: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg19_1, getitem_6);  arg19_1 = getitem_6 = copy__19 = None
        copy__20: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg20_1, getitem_7);  arg20_1 = getitem_7 = copy__20 = None
        copy__21: "f32[][]cuda:0" = torch.ops.aten.copy_.default(arg21_1, getitem_8);  arg21_1 = getitem_8 = copy__21 = None
        copy__22: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg22_1, convert_element_type_11);  arg22_1 = convert_element_type_11 = copy__22 = None
        copy__23: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg23_1, convert_element_type_15);  arg23_1 = convert_element_type_15 = copy__23 = None
        copy__24: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg24_1, convert_element_type_19);  arg24_1 = convert_element_type_19 = copy__24 = None
        copy__25: "bf16[4096, 14336][14336, 1]cuda:0" = torch.ops.aten.copy_.default(arg25_1, convert_element_type_23);  arg25_1 = convert_element_type_23 = copy__25 = None
        copy__26: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg26_1, convert_element_type_27);  arg26_1 = convert_element_type_27 = copy__26 = None
        copy__27: "f32[4096][1]cuda:0" = torch.ops.aten.copy_.default(arg27_1, addcmul_7);  arg27_1 = addcmul_7 = copy__27 = None
        copy__28: "f32[4096][1]cuda:0" = torch.ops.aten.copy_.default(arg28_1, addcmul_8);  arg28_1 = addcmul_8 = copy__28 = None
        copy__29: "bf16[1024, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg29_1, getitem_29);  arg29_1 = getitem_29 = copy__29 = None
        copy__30: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg30_1, getitem_30);  arg30_1 = getitem_30 = copy__30 = None
        copy__31: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg31_1, getitem_31);  arg31_1 = getitem_31 = copy__31 = None
        copy__32: "bf16[4096, 14336][14336, 1]cuda:0" = torch.ops.aten.copy_.default(arg32_1, getitem_32);  arg32_1 = getitem_32 = copy__32 = None
        copy__33: "bf16[14336, 4096][4096, 1]cuda:0" = torch.ops.aten.copy_.default(arg33_1, getitem_33);  arg33_1 = getitem_33 = copy__33 = None
        copy__34: "f32[4096][1]cuda:0" = torch.ops.aten.copy_.default(arg34_1, getitem_34);  arg34_1 = getitem_34 = copy__34 = None
        copy__35: "f32[4096][1]cuda:0" = torch.ops.aten.copy_.default(arg35_1, getitem_35);  arg35_1 = getitem_35 = copy__35 = None
        return ()
