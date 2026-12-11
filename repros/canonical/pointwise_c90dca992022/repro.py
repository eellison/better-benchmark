"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_deepseek_v3_mxfp8_silu_block_permute_b2_d7168_infer
Pattern hash: c90dca992022
Shape hash: 605e40cd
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
    def forward(self, arg0_1: "bf16[2, 2048, 7168]"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[2, 2048, 7168]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        neg: "f32[2, 2048, 7168]" = torch.ops.aten.neg.default(convert_element_type)
        exp: "f32[2, 2048, 7168]" = torch.ops.aten.exp.default(neg);  neg = None
        add: "f32[2, 2048, 7168]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[2, 2048, 7168]" = torch.ops.aten.div.Tensor(convert_element_type, add);  convert_element_type = add = None
        convert_element_type_1: "bf16[2, 2048, 7168]" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        split = torch.ops.aten.split.Tensor(convert_element_type_1, 8, 1);  convert_element_type_1 = None
        getitem: "bf16[2, 8, 7168]" = split[0]
        getitem_1: "bf16[2, 8, 7168]" = split[1]
        getitem_2: "bf16[2, 8, 7168]" = split[2]
        getitem_3: "bf16[2, 8, 7168]" = split[3]
        getitem_4: "bf16[2, 8, 7168]" = split[4]
        getitem_5: "bf16[2, 8, 7168]" = split[5]
        getitem_6: "bf16[2, 8, 7168]" = split[6]
        getitem_7: "bf16[2, 8, 7168]" = split[7]
        getitem_8: "bf16[2, 8, 7168]" = split[8]
        getitem_9: "bf16[2, 8, 7168]" = split[9]
        getitem_10: "bf16[2, 8, 7168]" = split[10]
        getitem_11: "bf16[2, 8, 7168]" = split[11]
        getitem_12: "bf16[2, 8, 7168]" = split[12]
        getitem_13: "bf16[2, 8, 7168]" = split[13]
        getitem_14: "bf16[2, 8, 7168]" = split[14]
        getitem_15: "bf16[2, 8, 7168]" = split[15]
        getitem_16: "bf16[2, 8, 7168]" = split[16]
        getitem_17: "bf16[2, 8, 7168]" = split[17]
        getitem_18: "bf16[2, 8, 7168]" = split[18]
        getitem_19: "bf16[2, 8, 7168]" = split[19]
        getitem_20: "bf16[2, 8, 7168]" = split[20]
        getitem_21: "bf16[2, 8, 7168]" = split[21]
        getitem_22: "bf16[2, 8, 7168]" = split[22]
        getitem_23: "bf16[2, 8, 7168]" = split[23]
        getitem_24: "bf16[2, 8, 7168]" = split[24]
        getitem_25: "bf16[2, 8, 7168]" = split[25]
        getitem_26: "bf16[2, 8, 7168]" = split[26]
        getitem_27: "bf16[2, 8, 7168]" = split[27]
        getitem_28: "bf16[2, 8, 7168]" = split[28]
        getitem_29: "bf16[2, 8, 7168]" = split[29]
        getitem_30: "bf16[2, 8, 7168]" = split[30]
        getitem_31: "bf16[2, 8, 7168]" = split[31]
        getitem_32: "bf16[2, 8, 7168]" = split[32]
        getitem_33: "bf16[2, 8, 7168]" = split[33]
        getitem_34: "bf16[2, 8, 7168]" = split[34]
        getitem_35: "bf16[2, 8, 7168]" = split[35]
        getitem_36: "bf16[2, 8, 7168]" = split[36]
        getitem_37: "bf16[2, 8, 7168]" = split[37]
        getitem_38: "bf16[2, 8, 7168]" = split[38]
        getitem_39: "bf16[2, 8, 7168]" = split[39]
        getitem_40: "bf16[2, 8, 7168]" = split[40]
        getitem_41: "bf16[2, 8, 7168]" = split[41]
        getitem_42: "bf16[2, 8, 7168]" = split[42]
        getitem_43: "bf16[2, 8, 7168]" = split[43]
        getitem_44: "bf16[2, 8, 7168]" = split[44]
        getitem_45: "bf16[2, 8, 7168]" = split[45]
        getitem_46: "bf16[2, 8, 7168]" = split[46]
        getitem_47: "bf16[2, 8, 7168]" = split[47]
        getitem_48: "bf16[2, 8, 7168]" = split[48]
        getitem_49: "bf16[2, 8, 7168]" = split[49]
        getitem_50: "bf16[2, 8, 7168]" = split[50]
        getitem_51: "bf16[2, 8, 7168]" = split[51]
        getitem_52: "bf16[2, 8, 7168]" = split[52]
        getitem_53: "bf16[2, 8, 7168]" = split[53]
        getitem_54: "bf16[2, 8, 7168]" = split[54]
        getitem_55: "bf16[2, 8, 7168]" = split[55]
        getitem_56: "bf16[2, 8, 7168]" = split[56]
        getitem_57: "bf16[2, 8, 7168]" = split[57]
        getitem_58: "bf16[2, 8, 7168]" = split[58]
        getitem_59: "bf16[2, 8, 7168]" = split[59]
        getitem_60: "bf16[2, 8, 7168]" = split[60]
        getitem_61: "bf16[2, 8, 7168]" = split[61]
        getitem_62: "bf16[2, 8, 7168]" = split[62]
        getitem_63: "bf16[2, 8, 7168]" = split[63]
        getitem_64: "bf16[2, 8, 7168]" = split[64]
        getitem_65: "bf16[2, 8, 7168]" = split[65]
        getitem_66: "bf16[2, 8, 7168]" = split[66]
        getitem_67: "bf16[2, 8, 7168]" = split[67]
        getitem_68: "bf16[2, 8, 7168]" = split[68]
        getitem_69: "bf16[2, 8, 7168]" = split[69]
        getitem_70: "bf16[2, 8, 7168]" = split[70]
        getitem_71: "bf16[2, 8, 7168]" = split[71]
        getitem_72: "bf16[2, 8, 7168]" = split[72]
        getitem_73: "bf16[2, 8, 7168]" = split[73]
        getitem_74: "bf16[2, 8, 7168]" = split[74]
        getitem_75: "bf16[2, 8, 7168]" = split[75]
        getitem_76: "bf16[2, 8, 7168]" = split[76]
        getitem_77: "bf16[2, 8, 7168]" = split[77]
        getitem_78: "bf16[2, 8, 7168]" = split[78]
        getitem_79: "bf16[2, 8, 7168]" = split[79]
        getitem_80: "bf16[2, 8, 7168]" = split[80]
        getitem_81: "bf16[2, 8, 7168]" = split[81]
        getitem_82: "bf16[2, 8, 7168]" = split[82]
        getitem_83: "bf16[2, 8, 7168]" = split[83]
        getitem_84: "bf16[2, 8, 7168]" = split[84]
        getitem_85: "bf16[2, 8, 7168]" = split[85]
        getitem_86: "bf16[2, 8, 7168]" = split[86]
        getitem_87: "bf16[2, 8, 7168]" = split[87]
        getitem_88: "bf16[2, 8, 7168]" = split[88]
        getitem_89: "bf16[2, 8, 7168]" = split[89]
        getitem_90: "bf16[2, 8, 7168]" = split[90]
        getitem_91: "bf16[2, 8, 7168]" = split[91]
        getitem_92: "bf16[2, 8, 7168]" = split[92]
        getitem_93: "bf16[2, 8, 7168]" = split[93]
        getitem_94: "bf16[2, 8, 7168]" = split[94]
        getitem_95: "bf16[2, 8, 7168]" = split[95]
        getitem_96: "bf16[2, 8, 7168]" = split[96]
        getitem_97: "bf16[2, 8, 7168]" = split[97]
        getitem_98: "bf16[2, 8, 7168]" = split[98]
        getitem_99: "bf16[2, 8, 7168]" = split[99]
        getitem_100: "bf16[2, 8, 7168]" = split[100]
        getitem_101: "bf16[2, 8, 7168]" = split[101]
        getitem_102: "bf16[2, 8, 7168]" = split[102]
        getitem_103: "bf16[2, 8, 7168]" = split[103]
        getitem_104: "bf16[2, 8, 7168]" = split[104]
        getitem_105: "bf16[2, 8, 7168]" = split[105]
        getitem_106: "bf16[2, 8, 7168]" = split[106]
        getitem_107: "bf16[2, 8, 7168]" = split[107]
        getitem_108: "bf16[2, 8, 7168]" = split[108]
        getitem_109: "bf16[2, 8, 7168]" = split[109]
        getitem_110: "bf16[2, 8, 7168]" = split[110]
        getitem_111: "bf16[2, 8, 7168]" = split[111]
        getitem_112: "bf16[2, 8, 7168]" = split[112]
        getitem_113: "bf16[2, 8, 7168]" = split[113]
        getitem_114: "bf16[2, 8, 7168]" = split[114]
        getitem_115: "bf16[2, 8, 7168]" = split[115]
        getitem_116: "bf16[2, 8, 7168]" = split[116]
        getitem_117: "bf16[2, 8, 7168]" = split[117]
        getitem_118: "bf16[2, 8, 7168]" = split[118]
        getitem_119: "bf16[2, 8, 7168]" = split[119]
        getitem_120: "bf16[2, 8, 7168]" = split[120]
        getitem_121: "bf16[2, 8, 7168]" = split[121]
        getitem_122: "bf16[2, 8, 7168]" = split[122]
        getitem_123: "bf16[2, 8, 7168]" = split[123]
        getitem_124: "bf16[2, 8, 7168]" = split[124]
        getitem_125: "bf16[2, 8, 7168]" = split[125]
        getitem_126: "bf16[2, 8, 7168]" = split[126]
        getitem_127: "bf16[2, 8, 7168]" = split[127]
        getitem_128: "bf16[2, 8, 7168]" = split[128]
        getitem_129: "bf16[2, 8, 7168]" = split[129]
        getitem_130: "bf16[2, 8, 7168]" = split[130]
        getitem_131: "bf16[2, 8, 7168]" = split[131]
        getitem_132: "bf16[2, 8, 7168]" = split[132]
        getitem_133: "bf16[2, 8, 7168]" = split[133]
        getitem_134: "bf16[2, 8, 7168]" = split[134]
        getitem_135: "bf16[2, 8, 7168]" = split[135]
        getitem_136: "bf16[2, 8, 7168]" = split[136]
        getitem_137: "bf16[2, 8, 7168]" = split[137]
        getitem_138: "bf16[2, 8, 7168]" = split[138]
        getitem_139: "bf16[2, 8, 7168]" = split[139]
        getitem_140: "bf16[2, 8, 7168]" = split[140]
        getitem_141: "bf16[2, 8, 7168]" = split[141]
        getitem_142: "bf16[2, 8, 7168]" = split[142]
        getitem_143: "bf16[2, 8, 7168]" = split[143]
        getitem_144: "bf16[2, 8, 7168]" = split[144]
        getitem_145: "bf16[2, 8, 7168]" = split[145]
        getitem_146: "bf16[2, 8, 7168]" = split[146]
        getitem_147: "bf16[2, 8, 7168]" = split[147]
        getitem_148: "bf16[2, 8, 7168]" = split[148]
        getitem_149: "bf16[2, 8, 7168]" = split[149]
        getitem_150: "bf16[2, 8, 7168]" = split[150]
        getitem_151: "bf16[2, 8, 7168]" = split[151]
        getitem_152: "bf16[2, 8, 7168]" = split[152]
        getitem_153: "bf16[2, 8, 7168]" = split[153]
        getitem_154: "bf16[2, 8, 7168]" = split[154]
        getitem_155: "bf16[2, 8, 7168]" = split[155]
        getitem_156: "bf16[2, 8, 7168]" = split[156]
        getitem_157: "bf16[2, 8, 7168]" = split[157]
        getitem_158: "bf16[2, 8, 7168]" = split[158]
        getitem_159: "bf16[2, 8, 7168]" = split[159]
        getitem_160: "bf16[2, 8, 7168]" = split[160]
        getitem_161: "bf16[2, 8, 7168]" = split[161]
        getitem_162: "bf16[2, 8, 7168]" = split[162]
        getitem_163: "bf16[2, 8, 7168]" = split[163]
        getitem_164: "bf16[2, 8, 7168]" = split[164]
        getitem_165: "bf16[2, 8, 7168]" = split[165]
        getitem_166: "bf16[2, 8, 7168]" = split[166]
        getitem_167: "bf16[2, 8, 7168]" = split[167]
        getitem_168: "bf16[2, 8, 7168]" = split[168]
        getitem_169: "bf16[2, 8, 7168]" = split[169]
        getitem_170: "bf16[2, 8, 7168]" = split[170]
        getitem_171: "bf16[2, 8, 7168]" = split[171]
        getitem_172: "bf16[2, 8, 7168]" = split[172]
        getitem_173: "bf16[2, 8, 7168]" = split[173]
        getitem_174: "bf16[2, 8, 7168]" = split[174]
        getitem_175: "bf16[2, 8, 7168]" = split[175]
        getitem_176: "bf16[2, 8, 7168]" = split[176]
        getitem_177: "bf16[2, 8, 7168]" = split[177]
        getitem_178: "bf16[2, 8, 7168]" = split[178]
        getitem_179: "bf16[2, 8, 7168]" = split[179]
        getitem_180: "bf16[2, 8, 7168]" = split[180]
        getitem_181: "bf16[2, 8, 7168]" = split[181]
        getitem_182: "bf16[2, 8, 7168]" = split[182]
        getitem_183: "bf16[2, 8, 7168]" = split[183]
        getitem_184: "bf16[2, 8, 7168]" = split[184]
        getitem_185: "bf16[2, 8, 7168]" = split[185]
        getitem_186: "bf16[2, 8, 7168]" = split[186]
        getitem_187: "bf16[2, 8, 7168]" = split[187]
        getitem_188: "bf16[2, 8, 7168]" = split[188]
        getitem_189: "bf16[2, 8, 7168]" = split[189]
        getitem_190: "bf16[2, 8, 7168]" = split[190]
        getitem_191: "bf16[2, 8, 7168]" = split[191]
        getitem_192: "bf16[2, 8, 7168]" = split[192]
        getitem_193: "bf16[2, 8, 7168]" = split[193]
        getitem_194: "bf16[2, 8, 7168]" = split[194]
        getitem_195: "bf16[2, 8, 7168]" = split[195]
        getitem_196: "bf16[2, 8, 7168]" = split[196]
        getitem_197: "bf16[2, 8, 7168]" = split[197]
        getitem_198: "bf16[2, 8, 7168]" = split[198]
        getitem_199: "bf16[2, 8, 7168]" = split[199]
        getitem_200: "bf16[2, 8, 7168]" = split[200]
        getitem_201: "bf16[2, 8, 7168]" = split[201]
        getitem_202: "bf16[2, 8, 7168]" = split[202]
        getitem_203: "bf16[2, 8, 7168]" = split[203]
        getitem_204: "bf16[2, 8, 7168]" = split[204]
        getitem_205: "bf16[2, 8, 7168]" = split[205]
        getitem_206: "bf16[2, 8, 7168]" = split[206]
        getitem_207: "bf16[2, 8, 7168]" = split[207]
        getitem_208: "bf16[2, 8, 7168]" = split[208]
        getitem_209: "bf16[2, 8, 7168]" = split[209]
        getitem_210: "bf16[2, 8, 7168]" = split[210]
        getitem_211: "bf16[2, 8, 7168]" = split[211]
        getitem_212: "bf16[2, 8, 7168]" = split[212]
        getitem_213: "bf16[2, 8, 7168]" = split[213]
        getitem_214: "bf16[2, 8, 7168]" = split[214]
        getitem_215: "bf16[2, 8, 7168]" = split[215]
        getitem_216: "bf16[2, 8, 7168]" = split[216]
        getitem_217: "bf16[2, 8, 7168]" = split[217]
        getitem_218: "bf16[2, 8, 7168]" = split[218]
        getitem_219: "bf16[2, 8, 7168]" = split[219]
        getitem_220: "bf16[2, 8, 7168]" = split[220]
        getitem_221: "bf16[2, 8, 7168]" = split[221]
        getitem_222: "bf16[2, 8, 7168]" = split[222]
        getitem_223: "bf16[2, 8, 7168]" = split[223]
        getitem_224: "bf16[2, 8, 7168]" = split[224]
        getitem_225: "bf16[2, 8, 7168]" = split[225]
        getitem_226: "bf16[2, 8, 7168]" = split[226]
        getitem_227: "bf16[2, 8, 7168]" = split[227]
        getitem_228: "bf16[2, 8, 7168]" = split[228]
        getitem_229: "bf16[2, 8, 7168]" = split[229]
        getitem_230: "bf16[2, 8, 7168]" = split[230]
        getitem_231: "bf16[2, 8, 7168]" = split[231]
        getitem_232: "bf16[2, 8, 7168]" = split[232]
        getitem_233: "bf16[2, 8, 7168]" = split[233]
        getitem_234: "bf16[2, 8, 7168]" = split[234]
        getitem_235: "bf16[2, 8, 7168]" = split[235]
        getitem_236: "bf16[2, 8, 7168]" = split[236]
        getitem_237: "bf16[2, 8, 7168]" = split[237]
        getitem_238: "bf16[2, 8, 7168]" = split[238]
        getitem_239: "bf16[2, 8, 7168]" = split[239]
        getitem_240: "bf16[2, 8, 7168]" = split[240]
        getitem_241: "bf16[2, 8, 7168]" = split[241]
        getitem_242: "bf16[2, 8, 7168]" = split[242]
        getitem_243: "bf16[2, 8, 7168]" = split[243]
        getitem_244: "bf16[2, 8, 7168]" = split[244]
        getitem_245: "bf16[2, 8, 7168]" = split[245]
        getitem_246: "bf16[2, 8, 7168]" = split[246]
        getitem_247: "bf16[2, 8, 7168]" = split[247]
        getitem_248: "bf16[2, 8, 7168]" = split[248]
        getitem_249: "bf16[2, 8, 7168]" = split[249]
        getitem_250: "bf16[2, 8, 7168]" = split[250]
        getitem_251: "bf16[2, 8, 7168]" = split[251]
        getitem_252: "bf16[2, 8, 7168]" = split[252]
        getitem_253: "bf16[2, 8, 7168]" = split[253]
        getitem_254: "bf16[2, 8, 7168]" = split[254]
        getitem_255: "bf16[2, 8, 7168]" = split[255];  split = None
        return (getitem, getitem_1, getitem_2, getitem_3, getitem_4, getitem_5, getitem_6, getitem_7, getitem_8, getitem_9, getitem_10, getitem_11, getitem_12, getitem_13, getitem_14, getitem_15, getitem_16, getitem_17, getitem_18, getitem_19, getitem_20, getitem_21, getitem_22, getitem_23, getitem_24, getitem_25, getitem_26, getitem_27, getitem_28, getitem_29, getitem_30, getitem_31, getitem_32, getitem_33, getitem_34, getitem_35, getitem_36, getitem_37, getitem_38, getitem_39, getitem_40, getitem_41, getitem_42, getitem_43, getitem_44, getitem_45, getitem_46, getitem_47, getitem_48, getitem_49, getitem_50, getitem_51, getitem_52, getitem_53, getitem_54, getitem_55, getitem_56, getitem_57, getitem_58, getitem_59, getitem_60, getitem_61, getitem_62, getitem_63, getitem_64, getitem_65, getitem_66, getitem_67, getitem_68, getitem_69, getitem_70, getitem_71, getitem_72, getitem_73, getitem_74, getitem_75, getitem_76, getitem_77, getitem_78, getitem_79, getitem_80, getitem_81, getitem_82, getitem_83, getitem_84, getitem_85, getitem_86, getitem_87, getitem_88, getitem_89, getitem_90, getitem_91, getitem_92, getitem_93, getitem_94, getitem_95, getitem_96, getitem_97, getitem_98, getitem_99, getitem_100, getitem_101, getitem_102, getitem_103, getitem_104, getitem_105, getitem_106, getitem_107, getitem_108, getitem_109, getitem_110, getitem_111, getitem_112, getitem_113, getitem_114, getitem_115, getitem_116, getitem_117, getitem_118, getitem_119, getitem_120, getitem_121, getitem_122, getitem_123, getitem_124, getitem_125, getitem_126, getitem_127, getitem_128, getitem_129, getitem_130, getitem_131, getitem_132, getitem_133, getitem_134, getitem_135, getitem_136, getitem_137, getitem_138, getitem_139, getitem_140, getitem_141, getitem_142, getitem_143, getitem_144, getitem_145, getitem_146, getitem_147, getitem_148, getitem_149, getitem_150, getitem_151, getitem_152, getitem_153, getitem_154, getitem_155, getitem_156, getitem_157, getitem_158, getitem_159, getitem_160, getitem_161, getitem_162, getitem_163, getitem_164, getitem_165, getitem_166, getitem_167, getitem_168, getitem_169, getitem_170, getitem_171, getitem_172, getitem_173, getitem_174, getitem_175, getitem_176, getitem_177, getitem_178, getitem_179, getitem_180, getitem_181, getitem_182, getitem_183, getitem_184, getitem_185, getitem_186, getitem_187, getitem_188, getitem_189, getitem_190, getitem_191, getitem_192, getitem_193, getitem_194, getitem_195, getitem_196, getitem_197, getitem_198, getitem_199, getitem_200, getitem_201, getitem_202, getitem_203, getitem_204, getitem_205, getitem_206, getitem_207, getitem_208, getitem_209, getitem_210, getitem_211, getitem_212, getitem_213, getitem_214, getitem_215, getitem_216, getitem_217, getitem_218, getitem_219, getitem_220, getitem_221, getitem_222, getitem_223, getitem_224, getitem_225, getitem_226, getitem_227, getitem_228, getitem_229, getitem_230, getitem_231, getitem_232, getitem_233, getitem_234, getitem_235, getitem_236, getitem_237, getitem_238, getitem_239, getitem_240, getitem_241, getitem_242, getitem_243, getitem_244, getitem_245, getitem_246, getitem_247, getitem_248, getitem_249, getitem_250, getitem_251, getitem_252, getitem_253, getitem_254, getitem_255)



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
