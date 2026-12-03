class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "i64[1, 4096][4096, 1]cuda:0", arg1_1: "bf16[154880, 6144][6144, 1]cuda:0", arg2_1: "f32[32][1]cuda:0", arg3_1: "bf16[6144][1]cuda:0", arg4_1: "bf16[2048, 6144][6144, 1]cuda:0", arg5_1: "bf16[2048][1]cuda:0", arg6_1: "bf16[16384, 2048][2048, 1]cuda:0", arg7_1: "bf16[576, 6144][6144, 1]cuda:0", arg8_1: "bf16[512][1]cuda:0", arg9_1: "bf16[28672, 512][512, 1]cuda:0", arg10_1: "bf16[4096, 2048][2048, 1]cuda:0", arg11_1: "bf16[128, 6144][6144, 1]cuda:0", arg12_1: "bf16[128][1]cuda:0", arg13_1: "bf16[128][1]cuda:0", arg14_1: "f32[32, 6144][6144, 1]cuda:0", arg15_1: "bf16[6144, 16384][16384, 1]cuda:0", arg16_1: "bf16[6144][1]cuda:0", arg17_1: "bf16[12288, 6144][6144, 1]cuda:0", arg18_1: "bf16[12288, 6144][6144, 1]cuda:0", arg19_1: "bf16[6144, 12288][12288, 1]cuda:0", arg20_1: "bf16[6144][1]cuda:0", arg21_1: "bf16[2048, 6144][6144, 1]cuda:0", arg22_1: "bf16[2048][1]cuda:0", arg23_1: "bf16[16384, 2048][2048, 1]cuda:0", arg24_1: "bf16[576, 6144][6144, 1]cuda:0", arg25_1: "bf16[512][1]cuda:0", arg26_1: "bf16[28672, 512][512, 1]cuda:0", arg27_1: "bf16[4096, 2048][2048, 1]cuda:0", arg28_1: "bf16[128, 6144][6144, 1]cuda:0", arg29_1: "bf16[128][1]cuda:0", arg30_1: "bf16[128][1]cuda:0", arg31_1: "f32[32, 6144][6144, 1]cuda:0", arg32_1: "bf16[6144, 16384][16384, 1]cuda:0", arg33_1: "bf16[6144][1]cuda:0", arg34_1: "bf16[12288, 6144][6144, 1]cuda:0", arg35_1: "bf16[12288, 6144][6144, 1]cuda:0", arg36_1: "bf16[6144, 12288][12288, 1]cuda:0", arg37_1: "bf16[6144][1]cuda:0", arg38_1: "bf16[2048, 6144][6144, 1]cuda:0", arg39_1: "bf16[2048][1]cuda:0", arg40_1: "bf16[16384, 2048][2048, 1]cuda:0", arg41_1: "bf16[576, 6144][6144, 1]cuda:0", arg42_1: "bf16[512][1]cuda:0", arg43_1: "bf16[28672, 512][512, 1]cuda:0", arg44_1: "bf16[4096, 2048][2048, 1]cuda:0", arg45_1: "bf16[128, 6144][6144, 1]cuda:0", arg46_1: "bf16[128][1]cuda:0", arg47_1: "bf16[128][1]cuda:0", arg48_1: "f32[32, 6144][6144, 1]cuda:0", arg49_1: "bf16[6144, 16384][16384, 1]cuda:0", arg50_1: "bf16[6144][1]cuda:0", arg51_1: "bf16[12288, 6144][6144, 1]cuda:0", arg52_1: "bf16[12288, 6144][6144, 1]cuda:0", arg53_1: "bf16[6144, 12288][12288, 1]cuda:0", arg54_1: "bf16[6144][1]cuda:0", arg55_1: "bf16[2048, 6144][6144, 1]cuda:0", arg56_1: "bf16[2048][1]cuda:0", arg57_1: "bf16[16384, 2048][2048, 1]cuda:0", arg58_1: "bf16[576, 6144][6144, 1]cuda:0", arg59_1: "bf16[512][1]cuda:0", arg60_1: "bf16[28672, 512][512, 1]cuda:0", arg61_1: "bf16[6144, 16384][16384, 1]cuda:0", arg62_1: "bf16[6144][1]cuda:0", arg63_1: "f32[256, 6144][6144, 1]cuda:0", arg64_1: "f32[256][1]cuda:0", arg65_1: "bf16[256, 4096, 6144][25165824, 6144, 1]cuda:0", arg66_1: "bf16[256, 6144, 2048][12582912, 2048, 1]cuda:0", arg67_1: "bf16[2048, 6144][6144, 1]cuda:0", arg68_1: "bf16[2048, 6144][6144, 1]cuda:0", arg69_1: "bf16[6144, 2048][2048, 1]cuda:0", arg70_1: "bf16[6144][1]cuda:0", arg71_1: "bf16[2048, 6144][6144, 1]cuda:0", arg72_1: "bf16[2048][1]cuda:0", arg73_1: "bf16[16384, 2048][2048, 1]cuda:0", arg74_1: "bf16[576, 6144][6144, 1]cuda:0", arg75_1: "bf16[512][1]cuda:0", arg76_1: "bf16[28672, 512][512, 1]cuda:0", arg77_1: "bf16[6144, 16384][16384, 1]cuda:0", arg78_1: "bf16[6144][1]cuda:0", arg79_1: "f32[256, 6144][6144, 1]cuda:0", arg80_1: "f32[256][1]cuda:0", arg81_1: "bf16[256, 4096, 6144][25165824, 6144, 1]cuda:0", arg82_1: "bf16[256, 6144, 2048][12582912, 2048, 1]cuda:0", arg83_1: "bf16[2048, 6144][6144, 1]cuda:0", arg84_1: "bf16[2048, 6144][6144, 1]cuda:0", arg85_1: "bf16[6144, 2048][2048, 1]cuda:0", arg86_1: "bf16[6144][1]cuda:0", arg87_1: "bf16[2048, 6144][6144, 1]cuda:0", arg88_1: "bf16[2048][1]cuda:0", arg89_1: "bf16[16384, 2048][2048, 1]cuda:0", arg90_1: "bf16[576, 6144][6144, 1]cuda:0", arg91_1: "bf16[512][1]cuda:0", arg92_1: "bf16[28672, 512][512, 1]cuda:0", arg93_1: "bf16[6144, 16384][16384, 1]cuda:0", arg94_1: "bf16[6144][1]cuda:0", arg95_1: "f32[256, 6144][6144, 1]cuda:0", arg96_1: "f32[256][1]cuda:0", arg97_1: "bf16[256, 4096, 6144][25165824, 6144, 1]cuda:0", arg98_1: "bf16[256, 6144, 2048][12582912, 2048, 1]cuda:0", arg99_1: "bf16[2048, 6144][6144, 1]cuda:0", arg100_1: "bf16[2048, 6144][6144, 1]cuda:0", arg101_1: "bf16[6144, 2048][2048, 1]cuda:0", arg102_1: "bf16[6144][1]cuda:0", arg103_1: "bf16[2048, 6144][6144, 1]cuda:0", arg104_1: "bf16[2048][1]cuda:0", arg105_1: "bf16[16384, 2048][2048, 1]cuda:0", arg106_1: "bf16[576, 6144][6144, 1]cuda:0", arg107_1: "bf16[512][1]cuda:0", arg108_1: "bf16[28672, 512][512, 1]cuda:0", arg109_1: "bf16[4096, 2048][2048, 1]cuda:0", arg110_1: "bf16[128, 6144][6144, 1]cuda:0", arg111_1: "bf16[128][1]cuda:0", arg112_1: "bf16[128][1]cuda:0", arg113_1: "f32[32, 6144][6144, 1]cuda:0", arg114_1: "bf16[6144, 16384][16384, 1]cuda:0", arg115_1: "bf16[6144][1]cuda:0", arg116_1: "f32[256, 6144][6144, 1]cuda:0", arg117_1: "f32[256][1]cuda:0", arg118_1: "bf16[256, 4096, 6144][25165824, 6144, 1]cuda:0", arg119_1: "bf16[256, 6144, 2048][12582912, 2048, 1]cuda:0", arg120_1: "bf16[2048, 6144][6144, 1]cuda:0", arg121_1: "bf16[2048, 6144][6144, 1]cuda:0", arg122_1: "bf16[6144, 2048][2048, 1]cuda:0", arg123_1: "bf16[6144][1]cuda:0", arg124_1: "bf16[2048, 6144][6144, 1]cuda:0", arg125_1: "bf16[2048][1]cuda:0", arg126_1: "bf16[16384, 2048][2048, 1]cuda:0", arg127_1: "bf16[576, 6144][6144, 1]cuda:0", arg128_1: "bf16[512][1]cuda:0", arg129_1: "bf16[28672, 512][512, 1]cuda:0", arg130_1: "bf16[6144, 16384][16384, 1]cuda:0", arg131_1: "bf16[6144][1]cuda:0", arg132_1: "f32[256, 6144][6144, 1]cuda:0", arg133_1: "f32[256][1]cuda:0", arg134_1: "bf16[256, 4096, 6144][25165824, 6144, 1]cuda:0", arg135_1: "bf16[256, 6144, 2048][12582912, 2048, 1]cuda:0", arg136_1: "bf16[2048, 6144][6144, 1]cuda:0", arg137_1: "bf16[2048, 6144][6144, 1]cuda:0", arg138_1: "bf16[6144, 2048][2048, 1]cuda:0", arg139_1: "bf16[6144][1]cuda:0", arg140_1: "bf16[154880, 6144][6144, 1]cuda:0"):
        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:671 in forward, code: inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)
        embedding: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.embedding.default(arg1_1, arg0_1, 154820);  arg1_1 = arg0_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_3: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(embedding, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_1: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_3, 2)
        mean: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_3: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean, 1e-05);  mean = None
        rsqrt: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        mul_3: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, rsqrt);  convert_element_type_3 = rsqrt = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_4: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        mul_4: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg3_1, convert_element_type_4);  arg3_1 = convert_element_type_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_1: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_4, [4096, 6144])
        permute: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
        mm: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_1, permute);  view_1 = permute = None
        view_2: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm, [1, 4096, 2048]);  mm = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_7: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_2, torch.float32);  view_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_2: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_7, 2)
        mean_1: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_2, [-1], True);  pow_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_4: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_1, 1e-06);  mean_1 = None
        rsqrt_1: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        mul_5: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_7, rsqrt_1);  convert_element_type_7 = rsqrt_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_8: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_5, torch.bfloat16);  mul_5 = None
        mul_6: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg5_1, convert_element_type_8);  arg5_1 = convert_element_type_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_3: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_6, [4096, 2048])
        permute_1: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg6_1, [1, 0]);  arg6_1 = None
        mm_1: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_3, permute_1);  view_3 = permute_1 = None
        view_4: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_1, [1, 4096, 16384]);  mm_1 = None
        view_5: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_4, [1, 4096, -1, 256]);  view_4 = None
        permute_2: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes = torch.ops.aten.split_with_sizes.default(permute_2, [192, 64], -1);  permute_2 = None
        getitem: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes[0]
        getitem_1: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes[1];  split_with_sizes = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_6: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_4, [4096, 6144])
        permute_3: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        mm_2: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_6, permute_3);  view_6 = permute_3 = None
        view_7: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_2, [1, 4096, 576]);  mm_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(view_7, [512, 64], -1);  view_7 = None
        getitem_2: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_1[0]
        getitem_3: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_1[1];  split_with_sizes_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_13: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_2, torch.float32);  getitem_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_3: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_13, 2)
        mean_2: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_3, [-1], True);  pow_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_5: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_2, 1e-06);  mean_2 = None
        rsqrt_2: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_5);  add_5 = None
        mul_7: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_13, rsqrt_2);  convert_element_type_13 = rsqrt_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_14: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_7, torch.bfloat16);  mul_7 = None
        mul_8: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg8_1, convert_element_type_14);  arg8_1 = convert_element_type_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_8: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_8, [1, 1, 4096, 512]);  mul_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_10: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_8, [4096, 512]);  view_8 = None
        permute_4: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        mm_3: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_10, permute_4);  view_10 = permute_4 = None
        view_11: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_3, [1, 1, 4096, 28672]);  mm_3 = None
        view_12: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_11, [1, 4096, -1, 448]);  view_11 = None
        permute_5: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3]);  view_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_2 = torch.ops.aten.split_with_sizes.default(permute_5, [192, 256], -1);  permute_5 = None
        getitem_4: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_2[0]
        getitem_5: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_2[1];  split_with_sizes_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:213 in forward, code: q = self.wq_b(q_resid)  # [B, S, H*D]
        view_13: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_6, [4096, 2048]);  mul_6 = None
        permute_6: "bf16[2048, 4096][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg10_1, [1, 0]);  arg10_1 = None
        mm_4: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.mm.default(view_13, permute_6);  view_13 = permute_6 = None
        view_14: "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(mm_4, [1, 4096, 4096]);  mm_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:214 in forward, code: q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)  # [B, S, H, D]
        view_15: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(view_14, [1, 4096, 32, 128]);  view_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:215 in forward, code: q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_3 = torch.ops.aten.split_with_sizes.default(view_15, [64, 64], -1);  view_15 = None
        getitem_6: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_3[0]
        getitem_7: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_3[1];  split_with_sizes_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:217 in forward, code: k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)  # [B, S, 1, D]
        view_16: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_4, [4096, 6144])
        permute_7: "bf16[6144, 128][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        mm_5: "bf16[4096, 128][128, 1]cuda:0" = torch.ops.aten.mm.default(view_16, permute_7);  view_16 = permute_7 = None
        view_17: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.reshape.default(mm_5, [1, 4096, 128]);  mm_5 = None
        convert_element_type_21: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_17, torch.float32);  view_17 = None
        var_mean = torch.ops.aten.var_mean.correction(convert_element_type_21, [2], correction = 0, keepdim = True)
        getitem_8: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean[0]
        getitem_9: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean[1];  var_mean = None
        sub_4: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_21, getitem_9);  convert_element_type_21 = getitem_9 = None
        add_8: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(getitem_8, 1e-06);  getitem_8 = None
        rsqrt_3: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        mul_17: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_3);  sub_4 = rsqrt_3 = None
        mul_18: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_17, arg12_1);  mul_17 = arg12_1 = None
        add_9: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_18, arg13_1);  mul_18 = arg13_1 = None
        convert_element_type_22: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_9, torch.bfloat16);  add_9 = None
        unsqueeze_14: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_22, 2);  convert_element_type_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:218 in forward, code: k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_4 = torch.ops.aten.split_with_sizes.default(unsqueeze_14, [64, 64], -1);  unsqueeze_14 = None
        getitem_10: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_4[0]
        getitem_11: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_4[1];  split_with_sizes_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:52 in and_mask, code: result = q_idx.new_ones((), dtype=torch.bool)
        full_default: "b8[][]cuda:0" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:678 in forward, code: position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        iota: "i64[4096][1]cuda:0" = torch.ops.prims.iota.default(4096, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:679 in forward, code: position_ids = position_ids.unsqueeze(0)
        unsqueeze: "i64[1, 4096][4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:994 in create_causal_mask, code: mask_factory_function, position_ids.expand(batch_size, -1)
        expand: "i64[1, 4096][4096, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze, [1, -1])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:528 in sdpa_mask, code: batch_arange = torch.arange(batch_size, device=device)
        iota_1: "i64[1][1]cuda:0" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:388 in _non_vmap_expansion_sdpa, code: batch_indices = batch_indices[:, None, None, None]
        unsqueeze_1: "i64[1, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(iota_1, 1);  iota_1 = None
        unsqueeze_2: "i64[1, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        unsqueeze_3: "i64[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_2, 3);  unsqueeze_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:531 in sdpa_mask, code: kv_arange = torch.arange(kv_length, device=device) + kv_offset
        iota_4: "i64[4096][1]cuda:0" = torch.ops.prims.iota.default(4096, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:391 in _non_vmap_expansion_sdpa, code: kv_indices = kv_indices[None, None, None, :]
        unsqueeze_7: "i64[1, 4096][4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(iota_4, 0);  iota_4 = None
        unsqueeze_8: "i64[1, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_7, 1);  unsqueeze_7 = None
        unsqueeze_9: "i64[1, 1, 1, 4096][4096, 4096, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_8, 2);  unsqueeze_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:205 in inner_mask, code: return mask_function(batch_idx, head_idx, position_ids[batch_idx, q_idx], position_ids[batch_idx, kv_idx])
        index_1: "i64[1, 1, 1, 4096][4096, 4096, 4096, 1]cuda:0" = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_9])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:530 in sdpa_mask, code: q_arange = torch.arange(q_length, device=device) + q_offset
        iota_3: "i64[4096][1]cuda:0" = torch.ops.prims.iota.default(4096, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:390 in _non_vmap_expansion_sdpa, code: q_indices = q_indices[None, None, :, None]
        unsqueeze_4: "i64[1, 4096][4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(iota_3, 0);  iota_3 = None
        unsqueeze_5: "i64[1, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 1);  unsqueeze_4 = None
        unsqueeze_6: "i64[1, 1, 4096, 1][4096, 4096, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze_5, 3);  unsqueeze_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:205 in inner_mask, code: return mask_function(batch_idx, head_idx, position_ids[batch_idx, q_idx], position_ids[batch_idx, kv_idx])
        index: "i64[1, 1, 4096, 1][4096, 4096, 1, 1]cuda:0" = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_6]);  expand = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:78 in causal_mask_function, code: return kv_idx <= q_idx
        le: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.le.Tensor(index_1, index);  index_1 = index = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(full_default, le);  full_default = le = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:756 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        slice_1: "i64[1, 1][4096, 1]cuda:0" = torch.ops.aten.slice.Tensor(unsqueeze, 1, 0, 1)
        sub: "i64[1, 1][1, 1]cuda:0" = torch.ops.aten.sub.Tensor(slice_1, 1);  slice_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:757 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        cat: "i64[1, 4097][4097, 1]cuda:0" = torch.ops.aten.cat.default([sub, unsqueeze], -1);  sub = None
        slice_3: "i64[1, 4096][4097, 1]cuda:0" = torch.ops.aten.slice.Tensor(cat, -1, 1, 4097)
        slice_2: "i64[1, 4096][4097, 1]cuda:0" = torch.ops.aten.slice.Tensor(cat, -1, 0, 4096);  cat = None
        sub_1: "i64[1, 4096][4096, 1]cuda:0" = torch.ops.aten.sub.Tensor(slice_3, slice_2);  slice_3 = slice_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:758 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, 4096][4096, 1]cuda:0" = torch.ops.aten.ne.Scalar(sub_1, 1);  sub_1 = None
        cumsum: "i64[1, 4096][4096, 1]cuda:0" = torch.ops.aten.cumsum.default(ne, -1);  ne = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:190 in inner_mask, code: return packed_sequence_mask[batch_idx, q_idx] == packed_sequence_mask[batch_idx, kv_idx]
        index_2: "i64[1, 1, 4096, 1][4096, 4096, 1, 1]cuda:0" = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_6]);  unsqueeze_6 = None
        index_3: "i64[1, 1, 1, 4096][4096, 4096, 4096, 1]cuda:0" = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_9]);  cumsum = unsqueeze_3 = unsqueeze_9 = None
        eq: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and_1: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(bitwise_and, eq);  bitwise_and = eq = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/masking_utils.py:539 in sdpa_mask, code: attention_mask = attention_mask.expand(batch_size, -1, q_length, kv_length)
        expand_1: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.expand.default(bitwise_and_1, [1, -1, 4096, 4096]);  bitwise_and_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:395 in forward, code: attention_mask[:, 0, :, :],
        select: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.select.int(expand_1, 1, 0)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        bitwise_not: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(select);  select = None
        full_default_1: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:232 in forward, code: weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
        convert_element_type_25: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_4, torch.float32);  mul_4 = None
        view_21: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_25, [4096, 6144]);  convert_element_type_25 = None
        permute_9: "f32[6144, 32][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg14_1, [1, 0]);  arg14_1 = None
        mm_6: "f32[4096, 32][32, 1]cuda:0" = torch.ops.aten.mm.default(view_21, permute_9);  view_21 = permute_9 = None
        view_22: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.reshape.default(mm_6, [1, 4096, 32]);  mm_6 = None
        mul_28: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_22, 0.1767766952966369);  view_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        unsqueeze_18: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(mul_28, -2);  mul_28 = None
        expand_6: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze_18, [1, 4096, 1, 32]);  unsqueeze_18 = None
        view_23: "f32[4096, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.reshape.default(expand_6, [4096, 1, 32]);  expand_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_17: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_6, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:105 in forward, code: freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        unsqueeze_10: "i64[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        convert_element_type: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, arg2_1);  convert_element_type = arg2_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:106 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        unsqueeze_11: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_2: "f32[1, 4096, 2, 32][131072, 32, 0, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze_11, [1, 4096, 2, 32]);  unsqueeze_11 = None
        clone: "f32[1, 4096, 2, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.clone.default(expand_2, memory_format = torch.contiguous_format);  expand_2 = None
        view: "f32[1, 4096, 64][262144, 64, 1]cuda:0" = torch.ops.aten.reshape.default(clone, [1, 4096, 64]);  clone = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:107 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, 4096, 64][262144, 64, 1]cuda:0" = torch.ops.aten.cos.default(view)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:110 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        convert_element_type_1: "bf16[1, 4096, 64][262144, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cos, torch.bfloat16);  cos = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_15: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_15: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_15, 2);  slice_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_19: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_17, unsqueeze_15)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_18: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_6, 3, 1, 9223372036854775807, 2);  getitem_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:108 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, 4096, 64][262144, 64, 1]cuda:0" = torch.ops.aten.sin.default(view);  view = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:110 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        convert_element_type_2: "bf16[1, 4096, 64][262144, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sin, torch.bfloat16);  sin = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_16: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_16: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_16, 2);  slice_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_20: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_18, unsqueeze_16)
        sub_5: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_19, mul_20);  mul_19 = mul_20 = None
        mul_21: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_18, unsqueeze_15);  slice_18 = None
        mul_22: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_17, unsqueeze_16);  slice_17 = None
        add_10: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_21, mul_22);  mul_21 = mul_22 = None
        cat_4: "bf16[1, 4096, 32, 64][8388608, 2048, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_5, add_10], -1);  sub_5 = add_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:222 in forward, code: q = torch.cat([q_rot, q_pass], dim=-1)  # [B, S, H, D]
        cat_6: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_4, getitem_7], -1);  cat_4 = getitem_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        convert_element_type_23: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_6, torch.float32);  cat_6 = None
        expand_4: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.expand.default(convert_element_type_23, [1, 4096, 32, 128]);  convert_element_type_23 = None
        view_18: "f32[4096, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(expand_4, [4096, 32, 128]);  expand_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_19: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_10, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_23: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_19, unsqueeze_15)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_20: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_10, 3, 1, 9223372036854775807, 2);  getitem_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_24: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_20, unsqueeze_16)
        sub_6: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_23, mul_24);  mul_23 = mul_24 = None
        mul_25: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_20, unsqueeze_15);  slice_20 = unsqueeze_15 = None
        mul_26: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_19, unsqueeze_16);  slice_19 = unsqueeze_16 = None
        add_11: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_25, mul_26);  mul_25 = mul_26 = None
        cat_5: "bf16[1, 4096, 1, 64][262144, 64, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_6, add_11], -1);  sub_6 = add_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:223 in forward, code: k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)  # [B, S, D]
        cat_7: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_5, getitem_11], -1);  cat_5 = getitem_11 = None
        squeeze: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.squeeze.dim(cat_7, 2);  cat_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        permute_8: "bf16[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.aten.permute.default(squeeze, [0, 2, 1]);  squeeze = None
        convert_element_type_24: "f32[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.prims.convert_element_type.default(permute_8, torch.float32);  permute_8 = None
        unsqueeze_17: "f32[1, 1, 128, 4096][524288, 128, 1, 128]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_24, 1);  convert_element_type_24 = None
        expand_5: "f32[1, 4096, 128, 4096][524288, 0, 1, 128]cuda:0" = torch.ops.aten.expand.default(unsqueeze_17, [1, 4096, 128, 4096]);  unsqueeze_17 = None
        view_19: "f32[4096, 128, 4096][0, 1, 128]cuda:0" = torch.ops.aten.reshape.default(expand_5, [4096, 128, 4096]);  expand_5 = None
        bmm: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_18, view_19);  view_18 = view_19 = None
        view_20: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm, [1, 4096, 32, 4096]);  bmm = None
        mul_27: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_20, 0.08838834764831845);  view_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:229 in forward, code: scores = F.relu(scores)
        relu: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.relu.default(mul_27);  mul_27 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        expand_7: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.expand.default(relu, [1, 4096, 32, 4096]);  relu = None
        view_24: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(expand_7, [4096, 32, 4096]);  expand_7 = None
        bmm_1: "f32[4096, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_23, view_24);  view_23 = view_24 = None
        view_25: "f32[1, 4096, 1, 4096][16777216, 4096, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm_1, [1, 4096, 1, 4096]);  bmm_1 = None
        squeeze_1: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.squeeze.dim(view_25, -2);  view_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        where: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not, full_default_1, squeeze_1);  bitwise_not = full_default_1 = squeeze_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        topk = torch.ops.aten.topk.default(where, 2048);  where = None
        getitem_13: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = topk[1];  topk = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_6: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_1, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_4: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_12: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_4, 1);  slice_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_9: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_6, unsqueeze_12)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_7: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_1, 3, 1, 9223372036854775807, 2);  getitem_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_5: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_13: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_5, 1);  slice_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_10: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_7, unsqueeze_13)
        sub_2: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
        mul_11: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_7, unsqueeze_12);  slice_7 = None
        mul_12: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_6, unsqueeze_13);  slice_6 = None
        add_6: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_11, mul_12);  mul_11 = mul_12 = None
        cat_1: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_2, add_6], -1);  sub_2 = add_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_3: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem, cat_1], -1);  getitem = cat_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_10: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty, 3, 0, 192)
        copy: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_10, getitem_4);  slice_10 = getitem_4 = None
        slice_scatter: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty, copy, 3, 0, 192);  empty = copy = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_13: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_9: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_3, [1, 1, 4096, 64]);  getitem_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_8: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_9, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_13: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_8, unsqueeze_12)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_9: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_9, 3, 1, 9223372036854775807, 2);  view_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_14: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_9, unsqueeze_13)
        sub_3: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_13, mul_14);  mul_13 = mul_14 = None
        mul_15: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_9, unsqueeze_12);  slice_9 = unsqueeze_12 = None
        mul_16: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_8, unsqueeze_13);  slice_8 = unsqueeze_13 = None
        add_7: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_15, mul_16);  mul_15 = mul_16 = None
        cat_2: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_3, add_7], -1);  sub_3 = add_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_3: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_2, [-1, 64, -1, -1]);  cat_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_1: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_13, expand_3);  slice_13 = expand_3 = None
        slice_scatter_1: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter, copy_1, 3, 192, 9223372036854775807);  slice_scatter = copy_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_2: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        convert_element_type_26: "i32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_13, torch.int32);  getitem_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_27: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_26, torch.int64);  convert_element_type_26 = None
        scatter: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_2, -1, convert_element_type_27, False);  full_default_2 = convert_element_type_27 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_19: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter, 1);  scatter = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_1: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_19);  unsqueeze_19 = None
        bitwise_and_2: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_1);  bitwise_not_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_4: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_2, full_default_4, full_default_3);  bitwise_and_2 = full_default_4 = full_default_3 = None
        expand_8: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_1, [1, 64, 4096, 4096]);  where_1 = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_3, slice_scatter_1, getitem_5, expand_8, False, scale = 0.0625);  cat_3 = slice_scatter_1 = getitem_5 = expand_8 = None
        getitem_14: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_10: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_14, [0, 2, 1, 3]);  getitem_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_27: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_10, [1, 4096, -1]);  permute_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_28: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_27, [4096, 16384]);  view_27 = None
        permute_11: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg15_1, [1, 0]);  arg15_1 = None
        mm_7: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_28, permute_11);  view_28 = permute_11 = None
        view_29: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_7, [1, 4096, 6144]);  mm_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_12: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(embedding, view_29);  embedding = view_29 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_30: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_12, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_4: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_30, 2)
        mean_3: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_4, [-1], True);  pow_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_13: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_3, 1e-05);  mean_3 = None
        rsqrt_4: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        mul_29: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_30, rsqrt_4);  convert_element_type_30 = rsqrt_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_31: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_29, torch.bfloat16);  mul_29 = None
        mul_30: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg16_1, convert_element_type_31);  arg16_1 = convert_element_type_31 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_30: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_30, [4096, 6144])
        permute_12: "bf16[6144, 12288][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg17_1, [1, 0]);  arg17_1 = None
        mm_8: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.mm.default(view_30, permute_12);  view_30 = permute_12 = None
        view_31: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.reshape.default(mm_8, [1, 4096, 12288]);  mm_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_34: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_31, torch.float32);  view_31 = None
        neg: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_34)
        exp: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.exp.default(neg);  neg = None
        add_14: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_34, add_14);  convert_element_type_34 = add_14 = None
        convert_element_type_35: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_32: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_30, [4096, 6144]);  mul_30 = None
        permute_13: "bf16[6144, 12288][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg18_1, [1, 0]);  arg18_1 = None
        mm_9: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.mm.default(view_32, permute_13);  view_32 = permute_13 = None
        view_33: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.reshape.default(mm_9, [1, 4096, 12288]);  mm_9 = None
        mul_31: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_35, view_33);  convert_element_type_35 = view_33 = None
        view_34: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.reshape.default(mul_31, [4096, 12288]);  mul_31 = None
        permute_14: "bf16[12288, 6144][1, 12288]cuda:0" = torch.ops.aten.permute.default(arg19_1, [1, 0]);  arg19_1 = None
        mm_10: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_34, permute_14);  view_34 = permute_14 = None
        view_35: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_10, [1, 4096, 6144]);  mm_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_15: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_12, view_35);  add_12 = view_35 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_40: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_15, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_5: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_40, 2)
        mean_4: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_5, [-1], True);  pow_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_16: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_4, 1e-05);  mean_4 = None
        rsqrt_5: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        mul_32: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_40, rsqrt_5);  convert_element_type_40 = rsqrt_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_41: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_32, torch.bfloat16);  mul_32 = None
        mul_33: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg20_1, convert_element_type_41);  arg20_1 = convert_element_type_41 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_36: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_33, [4096, 6144])
        permute_15: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg21_1, [1, 0]);  arg21_1 = None
        mm_11: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_36, permute_15);  view_36 = permute_15 = None
        view_37: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_11, [1, 4096, 2048]);  mm_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_44: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_37, torch.float32);  view_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_6: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_44, 2)
        mean_5: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_6, [-1], True);  pow_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_17: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_5, 1e-06);  mean_5 = None
        rsqrt_6: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        mul_34: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_44, rsqrt_6);  convert_element_type_44 = rsqrt_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_45: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_34, torch.bfloat16);  mul_34 = None
        mul_35: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg22_1, convert_element_type_45);  arg22_1 = convert_element_type_45 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_38: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_35, [4096, 2048])
        permute_16: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg23_1, [1, 0]);  arg23_1 = None
        mm_12: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_38, permute_16);  view_38 = permute_16 = None
        view_39: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_12, [1, 4096, 16384]);  mm_12 = None
        view_40: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_39, [1, 4096, -1, 256]);  view_39 = None
        permute_17: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3]);  view_40 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_5 = torch.ops.aten.split_with_sizes.default(permute_17, [192, 64], -1);  permute_17 = None
        getitem_18: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_5[0]
        getitem_19: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_5[1];  split_with_sizes_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_41: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_33, [4096, 6144])
        permute_18: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg24_1, [1, 0]);  arg24_1 = None
        mm_13: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_41, permute_18);  view_41 = permute_18 = None
        view_42: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_13, [1, 4096, 576]);  mm_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_6 = torch.ops.aten.split_with_sizes.default(view_42, [512, 64], -1);  view_42 = None
        getitem_20: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_6[0]
        getitem_21: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_6[1];  split_with_sizes_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_50: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_20, torch.float32);  getitem_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_7: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_50, 2)
        mean_6: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_7, [-1], True);  pow_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_18: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_6, 1e-06);  mean_6 = None
        rsqrt_7: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_36: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_50, rsqrt_7);  convert_element_type_50 = rsqrt_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_51: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_36, torch.bfloat16);  mul_36 = None
        mul_37: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg25_1, convert_element_type_51);  arg25_1 = convert_element_type_51 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_43: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_37, [1, 1, 4096, 512]);  mul_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_45: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_43, [4096, 512]);  view_43 = None
        permute_19: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg26_1, [1, 0]);  arg26_1 = None
        mm_14: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_45, permute_19);  view_45 = permute_19 = None
        view_46: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_14, [1, 1, 4096, 28672]);  mm_14 = None
        view_47: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_46, [1, 4096, -1, 448]);  view_46 = None
        permute_20: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_47, [0, 2, 1, 3]);  view_47 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_7 = torch.ops.aten.split_with_sizes.default(permute_20, [192, 256], -1);  permute_20 = None
        getitem_22: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_7[0]
        getitem_23: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_7[1];  split_with_sizes_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:213 in forward, code: q = self.wq_b(q_resid)  # [B, S, H*D]
        view_48: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_35, [4096, 2048]);  mul_35 = None
        permute_21: "bf16[2048, 4096][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg27_1, [1, 0]);  arg27_1 = None
        mm_15: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.mm.default(view_48, permute_21);  view_48 = permute_21 = None
        view_49: "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(mm_15, [1, 4096, 4096]);  mm_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:214 in forward, code: q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)  # [B, S, H, D]
        view_50: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(view_49, [1, 4096, 32, 128]);  view_49 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:215 in forward, code: q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_8 = torch.ops.aten.split_with_sizes.default(view_50, [64, 64], -1);  view_50 = None
        getitem_24: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_8[0]
        getitem_25: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_8[1];  split_with_sizes_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:217 in forward, code: k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)  # [B, S, 1, D]
        view_51: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_33, [4096, 6144])
        permute_22: "bf16[6144, 128][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg28_1, [1, 0]);  arg28_1 = None
        mm_16: "bf16[4096, 128][128, 1]cuda:0" = torch.ops.aten.mm.default(view_51, permute_22);  view_51 = permute_22 = None
        view_52: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.reshape.default(mm_16, [1, 4096, 128]);  mm_16 = None
        convert_element_type_58: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_52, torch.float32);  view_52 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(convert_element_type_58, [2], correction = 0, keepdim = True)
        getitem_26: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean_1[0]
        getitem_27: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean_1[1];  var_mean_1 = None
        sub_9: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_58, getitem_27);  convert_element_type_58 = getitem_27 = None
        add_21: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(getitem_26, 1e-06);  getitem_26 = None
        rsqrt_8: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_46: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_8);  sub_9 = rsqrt_8 = None
        mul_47: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_46, arg29_1);  mul_46 = arg29_1 = None
        add_22: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_47, arg30_1);  mul_47 = arg30_1 = None
        convert_element_type_59: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_22, torch.bfloat16);  add_22 = None
        unsqueeze_22: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_59, 2);  convert_element_type_59 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:218 in forward, code: k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_9 = torch.ops.aten.split_with_sizes.default(unsqueeze_22, [64, 64], -1);  unsqueeze_22 = None
        getitem_28: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_9[0]
        getitem_29: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_9[1];  split_with_sizes_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:395 in forward, code: attention_mask[:, 0, :, :],
        select_1: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.select.int(expand_1, 1, 0)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        bitwise_not_2: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(select_1);  select_1 = None
        full_default_5: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:232 in forward, code: weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
        convert_element_type_62: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_33, torch.float32);  mul_33 = None
        view_56: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_62, [4096, 6144]);  convert_element_type_62 = None
        permute_24: "f32[6144, 32][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        mm_17: "f32[4096, 32][32, 1]cuda:0" = torch.ops.aten.mm.default(view_56, permute_24);  view_56 = permute_24 = None
        view_57: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.reshape.default(mm_17, [1, 4096, 32]);  mm_17 = None
        mul_57: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_57, 0.1767766952966369);  view_57 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        unsqueeze_26: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(mul_57, -2);  mul_57 = None
        expand_12: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze_26, [1, 4096, 1, 32]);  unsqueeze_26 = None
        view_58: "f32[4096, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.reshape.default(expand_12, [4096, 1, 32]);  expand_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_34: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_24, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_32: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_23: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_32, 2);  slice_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_48: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_34, unsqueeze_23)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_35: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_24, 3, 1, 9223372036854775807, 2);  getitem_24 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_33: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_24: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_33, 2);  slice_33 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_49: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_35, unsqueeze_24)
        sub_10: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_48, mul_49);  mul_48 = mul_49 = None
        mul_50: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_35, unsqueeze_23);  slice_35 = None
        mul_51: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_34, unsqueeze_24);  slice_34 = None
        add_23: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_50, mul_51);  mul_50 = mul_51 = None
        cat_11: "bf16[1, 4096, 32, 64][8388608, 2048, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_10, add_23], -1);  sub_10 = add_23 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:222 in forward, code: q = torch.cat([q_rot, q_pass], dim=-1)  # [B, S, H, D]
        cat_13: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_11, getitem_25], -1);  cat_11 = getitem_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        convert_element_type_60: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_13, torch.float32);  cat_13 = None
        expand_10: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.expand.default(convert_element_type_60, [1, 4096, 32, 128]);  convert_element_type_60 = None
        view_53: "f32[4096, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(expand_10, [4096, 32, 128]);  expand_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_36: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_28, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_52: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_36, unsqueeze_23)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_37: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_28, 3, 1, 9223372036854775807, 2);  getitem_28 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_53: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_37, unsqueeze_24)
        sub_11: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_52, mul_53);  mul_52 = mul_53 = None
        mul_54: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_37, unsqueeze_23);  slice_37 = unsqueeze_23 = None
        mul_55: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_36, unsqueeze_24);  slice_36 = unsqueeze_24 = None
        add_24: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_54, mul_55);  mul_54 = mul_55 = None
        cat_12: "bf16[1, 4096, 1, 64][262144, 64, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_11, add_24], -1);  sub_11 = add_24 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:223 in forward, code: k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)  # [B, S, D]
        cat_14: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_12, getitem_29], -1);  cat_12 = getitem_29 = None
        squeeze_2: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.squeeze.dim(cat_14, 2);  cat_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        permute_23: "bf16[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.aten.permute.default(squeeze_2, [0, 2, 1]);  squeeze_2 = None
        convert_element_type_61: "f32[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.prims.convert_element_type.default(permute_23, torch.float32);  permute_23 = None
        unsqueeze_25: "f32[1, 1, 128, 4096][524288, 128, 1, 128]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_61, 1);  convert_element_type_61 = None
        expand_11: "f32[1, 4096, 128, 4096][524288, 0, 1, 128]cuda:0" = torch.ops.aten.expand.default(unsqueeze_25, [1, 4096, 128, 4096]);  unsqueeze_25 = None
        view_54: "f32[4096, 128, 4096][0, 1, 128]cuda:0" = torch.ops.aten.reshape.default(expand_11, [4096, 128, 4096]);  expand_11 = None
        bmm_2: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_53, view_54);  view_53 = view_54 = None
        view_55: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm_2, [1, 4096, 32, 4096]);  bmm_2 = None
        mul_56: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_55, 0.08838834764831845);  view_55 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:229 in forward, code: scores = F.relu(scores)
        relu_1: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.relu.default(mul_56);  mul_56 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        expand_13: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.expand.default(relu_1, [1, 4096, 32, 4096]);  relu_1 = None
        view_59: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(expand_13, [4096, 32, 4096]);  expand_13 = None
        bmm_3: "f32[4096, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_58, view_59);  view_58 = view_59 = None
        view_60: "f32[1, 4096, 1, 4096][16777216, 4096, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm_3, [1, 4096, 1, 4096]);  bmm_3 = None
        squeeze_3: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.squeeze.dim(view_60, -2);  view_60 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        where_2: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_2, full_default_5, squeeze_3);  bitwise_not_2 = full_default_5 = squeeze_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        topk_1 = torch.ops.aten.topk.default(where_2, 2048);  where_2 = None
        getitem_31: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = topk_1[1];  topk_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_23: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_19, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_21: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_20: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_21, 1);  slice_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_38: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_23, unsqueeze_20)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_24: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_19, 3, 1, 9223372036854775807, 2);  getitem_19 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_22: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_21: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_22, 1);  slice_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_39: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_24, unsqueeze_21)
        sub_7: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_38, mul_39);  mul_38 = mul_39 = None
        mul_40: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_24, unsqueeze_20);  slice_24 = None
        mul_41: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_23, unsqueeze_21);  slice_23 = None
        add_19: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_40, mul_41);  mul_40 = mul_41 = None
        cat_8: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_7, add_19], -1);  sub_7 = add_19 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_10: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem_18, cat_8], -1);  getitem_18 = cat_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty_1: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_27: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty_1, 3, 0, 192)
        copy_2: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_27, getitem_22);  slice_27 = getitem_22 = None
        slice_scatter_2: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty_1, copy_2, 3, 0, 192);  empty_1 = copy_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_30: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter_2, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_44: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_21, [1, 1, 4096, 64]);  getitem_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_25: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_44, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_42: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_25, unsqueeze_20)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_26: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_44, 3, 1, 9223372036854775807, 2);  view_44 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_43: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_26, unsqueeze_21)
        sub_8: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_42, mul_43);  mul_42 = mul_43 = None
        mul_44: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_26, unsqueeze_20);  slice_26 = unsqueeze_20 = None
        mul_45: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_25, unsqueeze_21);  slice_25 = unsqueeze_21 = None
        add_20: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_44, mul_45);  mul_44 = mul_45 = None
        cat_9: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_8, add_20], -1);  sub_8 = add_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_9: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_9, [-1, 64, -1, -1]);  cat_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_3: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_30, expand_9);  slice_30 = expand_9 = None
        slice_scatter_3: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter_2, copy_3, 3, 192, 9223372036854775807);  slice_scatter_2 = copy_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_6: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        convert_element_type_63: "i32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_31, torch.int32);  getitem_31 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_64: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_63, torch.int64);  convert_element_type_63 = None
        scatter_1: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_6, -1, convert_element_type_64, False);  full_default_6 = convert_element_type_64 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_27: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter_1, 1);  scatter_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_3: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_27);  unsqueeze_27 = None
        bitwise_and_3: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_3);  bitwise_not_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_8: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_7: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_3: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_3, full_default_8, full_default_7);  bitwise_and_3 = full_default_8 = full_default_7 = None
        expand_14: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_3, [1, 64, 4096, 4096]);  where_3 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_10, slice_scatter_3, getitem_23, expand_14, False, scale = 0.0625);  cat_10 = slice_scatter_3 = getitem_23 = expand_14 = None
        getitem_32: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_25: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_32, [0, 2, 1, 3]);  getitem_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_62: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_25, [1, 4096, -1]);  permute_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_63: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_62, [4096, 16384]);  view_62 = None
        permute_26: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg32_1, [1, 0]);  arg32_1 = None
        mm_18: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_63, permute_26);  view_63 = permute_26 = None
        view_64: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_18, [1, 4096, 6144]);  mm_18 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_25: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_15, view_64);  add_15 = view_64 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_67: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_25, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_8: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_67, 2)
        mean_7: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_8, [-1], True);  pow_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_26: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_7, 1e-05);  mean_7 = None
        rsqrt_9: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        mul_58: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_67, rsqrt_9);  convert_element_type_67 = rsqrt_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_68: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_58, torch.bfloat16);  mul_58 = None
        mul_59: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg33_1, convert_element_type_68);  arg33_1 = convert_element_type_68 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_65: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_59, [4096, 6144])
        permute_27: "bf16[6144, 12288][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg34_1, [1, 0]);  arg34_1 = None
        mm_19: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.mm.default(view_65, permute_27);  view_65 = permute_27 = None
        view_66: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.reshape.default(mm_19, [1, 4096, 12288]);  mm_19 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_71: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_66, torch.float32);  view_66 = None
        neg_1: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_71)
        exp_1: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.exp.default(neg_1);  neg_1 = None
        add_27: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_71, add_27);  convert_element_type_71 = add_27 = None
        convert_element_type_72: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_1, torch.bfloat16);  div_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_67: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_59, [4096, 6144]);  mul_59 = None
        permute_28: "bf16[6144, 12288][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        mm_20: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.mm.default(view_67, permute_28);  view_67 = permute_28 = None
        view_68: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.reshape.default(mm_20, [1, 4096, 12288]);  mm_20 = None
        mul_60: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_72, view_68);  convert_element_type_72 = view_68 = None
        view_69: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.reshape.default(mul_60, [4096, 12288]);  mul_60 = None
        permute_29: "bf16[12288, 6144][1, 12288]cuda:0" = torch.ops.aten.permute.default(arg36_1, [1, 0]);  arg36_1 = None
        mm_21: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_69, permute_29);  view_69 = permute_29 = None
        view_70: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_21, [1, 4096, 6144]);  mm_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_28: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_25, view_70);  add_25 = view_70 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_77: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_28, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_9: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_77, 2)
        mean_8: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_9, [-1], True);  pow_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_29: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_8, 1e-05);  mean_8 = None
        rsqrt_10: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        mul_61: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_77, rsqrt_10);  convert_element_type_77 = rsqrt_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_78: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_61, torch.bfloat16);  mul_61 = None
        mul_62: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg37_1, convert_element_type_78);  arg37_1 = convert_element_type_78 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_71: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_62, [4096, 6144])
        permute_30: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg38_1, [1, 0]);  arg38_1 = None
        mm_22: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_71, permute_30);  view_71 = permute_30 = None
        view_72: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_22, [1, 4096, 2048]);  mm_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_81: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_72, torch.float32);  view_72 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_10: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_81, 2)
        mean_9: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_10, [-1], True);  pow_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_30: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_9, 1e-06);  mean_9 = None
        rsqrt_11: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        mul_63: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_81, rsqrt_11);  convert_element_type_81 = rsqrt_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_82: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_63, torch.bfloat16);  mul_63 = None
        mul_64: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg39_1, convert_element_type_82);  arg39_1 = convert_element_type_82 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_73: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_64, [4096, 2048])
        permute_31: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg40_1, [1, 0]);  arg40_1 = None
        mm_23: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_73, permute_31);  view_73 = permute_31 = None
        view_74: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_23, [1, 4096, 16384]);  mm_23 = None
        view_75: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_74, [1, 4096, -1, 256]);  view_74 = None
        permute_32: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_75, [0, 2, 1, 3]);  view_75 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_10 = torch.ops.aten.split_with_sizes.default(permute_32, [192, 64], -1);  permute_32 = None
        getitem_36: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_10[0]
        getitem_37: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_10[1];  split_with_sizes_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_76: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_62, [4096, 6144])
        permute_33: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        mm_24: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_76, permute_33);  view_76 = permute_33 = None
        view_77: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_24, [1, 4096, 576]);  mm_24 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_11 = torch.ops.aten.split_with_sizes.default(view_77, [512, 64], -1);  view_77 = None
        getitem_38: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_11[0]
        getitem_39: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_11[1];  split_with_sizes_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_87: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_38, torch.float32);  getitem_38 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_11: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_87, 2)
        mean_10: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_11, [-1], True);  pow_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_31: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_10, 1e-06);  mean_10 = None
        rsqrt_12: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        mul_65: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_87, rsqrt_12);  convert_element_type_87 = rsqrt_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_88: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_65, torch.bfloat16);  mul_65 = None
        mul_66: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg42_1, convert_element_type_88);  arg42_1 = convert_element_type_88 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_78: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_66, [1, 1, 4096, 512]);  mul_66 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_80: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_78, [4096, 512]);  view_78 = None
        permute_34: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        mm_25: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_80, permute_34);  view_80 = permute_34 = None
        view_81: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_25, [1, 1, 4096, 28672]);  mm_25 = None
        view_82: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_81, [1, 4096, -1, 448]);  view_81 = None
        permute_35: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_12 = torch.ops.aten.split_with_sizes.default(permute_35, [192, 256], -1);  permute_35 = None
        getitem_40: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_12[0]
        getitem_41: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_12[1];  split_with_sizes_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:213 in forward, code: q = self.wq_b(q_resid)  # [B, S, H*D]
        view_83: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_64, [4096, 2048]);  mul_64 = None
        permute_36: "bf16[2048, 4096][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg44_1, [1, 0]);  arg44_1 = None
        mm_26: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.mm.default(view_83, permute_36);  view_83 = permute_36 = None
        view_84: "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(mm_26, [1, 4096, 4096]);  mm_26 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:214 in forward, code: q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)  # [B, S, H, D]
        view_85: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(view_84, [1, 4096, 32, 128]);  view_84 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:215 in forward, code: q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_13 = torch.ops.aten.split_with_sizes.default(view_85, [64, 64], -1);  view_85 = None
        getitem_42: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_13[0]
        getitem_43: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_13[1];  split_with_sizes_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:217 in forward, code: k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)  # [B, S, 1, D]
        view_86: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_62, [4096, 6144])
        permute_37: "bf16[6144, 128][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg45_1, [1, 0]);  arg45_1 = None
        mm_27: "bf16[4096, 128][128, 1]cuda:0" = torch.ops.aten.mm.default(view_86, permute_37);  view_86 = permute_37 = None
        view_87: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.reshape.default(mm_27, [1, 4096, 128]);  mm_27 = None
        convert_element_type_95: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_87, torch.float32);  view_87 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(convert_element_type_95, [2], correction = 0, keepdim = True)
        getitem_44: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean_2[0]
        getitem_45: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean_2[1];  var_mean_2 = None
        sub_14: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_95, getitem_45);  convert_element_type_95 = getitem_45 = None
        add_34: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(getitem_44, 1e-06);  getitem_44 = None
        rsqrt_13: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        mul_75: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_13);  sub_14 = rsqrt_13 = None
        mul_76: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_75, arg46_1);  mul_75 = arg46_1 = None
        add_35: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_76, arg47_1);  mul_76 = arg47_1 = None
        convert_element_type_96: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_35, torch.bfloat16);  add_35 = None
        unsqueeze_30: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_96, 2);  convert_element_type_96 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:218 in forward, code: k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_14 = torch.ops.aten.split_with_sizes.default(unsqueeze_30, [64, 64], -1);  unsqueeze_30 = None
        getitem_46: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_14[0]
        getitem_47: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_14[1];  split_with_sizes_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:395 in forward, code: attention_mask[:, 0, :, :],
        select_2: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.select.int(expand_1, 1, 0)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        bitwise_not_4: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(select_2);  select_2 = None
        full_default_9: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:232 in forward, code: weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
        convert_element_type_99: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_62, torch.float32);  mul_62 = None
        view_91: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_99, [4096, 6144]);  convert_element_type_99 = None
        permute_39: "f32[6144, 32][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg48_1, [1, 0]);  arg48_1 = None
        mm_28: "f32[4096, 32][32, 1]cuda:0" = torch.ops.aten.mm.default(view_91, permute_39);  view_91 = permute_39 = None
        view_92: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.reshape.default(mm_28, [1, 4096, 32]);  mm_28 = None
        mul_86: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_92, 0.1767766952966369);  view_92 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        unsqueeze_34: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(mul_86, -2);  mul_86 = None
        expand_18: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze_34, [1, 4096, 1, 32]);  unsqueeze_34 = None
        view_93: "f32[4096, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.reshape.default(expand_18, [4096, 1, 32]);  expand_18 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_51: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_42, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_49: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_31: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_49, 2);  slice_49 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_77: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_51, unsqueeze_31)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_52: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_42, 3, 1, 9223372036854775807, 2);  getitem_42 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_50: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_32: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_50, 2);  slice_50 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_78: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_52, unsqueeze_32)
        sub_15: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_77, mul_78);  mul_77 = mul_78 = None
        mul_79: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_52, unsqueeze_31);  slice_52 = None
        mul_80: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_51, unsqueeze_32);  slice_51 = None
        add_36: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_79, mul_80);  mul_79 = mul_80 = None
        cat_18: "bf16[1, 4096, 32, 64][8388608, 2048, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_15, add_36], -1);  sub_15 = add_36 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:222 in forward, code: q = torch.cat([q_rot, q_pass], dim=-1)  # [B, S, H, D]
        cat_20: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_18, getitem_43], -1);  cat_18 = getitem_43 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        convert_element_type_97: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_20, torch.float32);  cat_20 = None
        expand_16: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.expand.default(convert_element_type_97, [1, 4096, 32, 128]);  convert_element_type_97 = None
        view_88: "f32[4096, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(expand_16, [4096, 32, 128]);  expand_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_53: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_46, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_81: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_53, unsqueeze_31)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_54: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_46, 3, 1, 9223372036854775807, 2);  getitem_46 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_82: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_54, unsqueeze_32)
        sub_16: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_81, mul_82);  mul_81 = mul_82 = None
        mul_83: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_54, unsqueeze_31);  slice_54 = unsqueeze_31 = None
        mul_84: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_53, unsqueeze_32);  slice_53 = unsqueeze_32 = None
        add_37: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_83, mul_84);  mul_83 = mul_84 = None
        cat_19: "bf16[1, 4096, 1, 64][262144, 64, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_16, add_37], -1);  sub_16 = add_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:223 in forward, code: k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)  # [B, S, D]
        cat_21: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_19, getitem_47], -1);  cat_19 = getitem_47 = None
        squeeze_4: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.squeeze.dim(cat_21, 2);  cat_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        permute_38: "bf16[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.aten.permute.default(squeeze_4, [0, 2, 1]);  squeeze_4 = None
        convert_element_type_98: "f32[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.prims.convert_element_type.default(permute_38, torch.float32);  permute_38 = None
        unsqueeze_33: "f32[1, 1, 128, 4096][524288, 128, 1, 128]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_98, 1);  convert_element_type_98 = None
        expand_17: "f32[1, 4096, 128, 4096][524288, 0, 1, 128]cuda:0" = torch.ops.aten.expand.default(unsqueeze_33, [1, 4096, 128, 4096]);  unsqueeze_33 = None
        view_89: "f32[4096, 128, 4096][0, 1, 128]cuda:0" = torch.ops.aten.reshape.default(expand_17, [4096, 128, 4096]);  expand_17 = None
        bmm_4: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_88, view_89);  view_88 = view_89 = None
        view_90: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm_4, [1, 4096, 32, 4096]);  bmm_4 = None
        mul_85: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_90, 0.08838834764831845);  view_90 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:229 in forward, code: scores = F.relu(scores)
        relu_2: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.relu.default(mul_85);  mul_85 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        expand_19: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.expand.default(relu_2, [1, 4096, 32, 4096]);  relu_2 = None
        view_94: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(expand_19, [4096, 32, 4096]);  expand_19 = None
        bmm_5: "f32[4096, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_93, view_94);  view_93 = view_94 = None
        view_95: "f32[1, 4096, 1, 4096][16777216, 4096, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm_5, [1, 4096, 1, 4096]);  bmm_5 = None
        squeeze_5: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.squeeze.dim(view_95, -2);  view_95 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        where_4: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_4, full_default_9, squeeze_5);  bitwise_not_4 = full_default_9 = squeeze_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        topk_2 = torch.ops.aten.topk.default(where_4, 2048);  where_4 = None
        getitem_49: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = topk_2[1];  topk_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_40: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_37, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_38: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_28: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_38, 1);  slice_38 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_67: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_40, unsqueeze_28)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_41: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_37, 3, 1, 9223372036854775807, 2);  getitem_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_39: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_29: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_39, 1);  slice_39 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_68: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_41, unsqueeze_29)
        sub_12: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_67, mul_68);  mul_67 = mul_68 = None
        mul_69: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_41, unsqueeze_28);  slice_41 = None
        mul_70: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_40, unsqueeze_29);  slice_40 = None
        add_32: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_69, mul_70);  mul_69 = mul_70 = None
        cat_15: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_12, add_32], -1);  sub_12 = add_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_17: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem_36, cat_15], -1);  getitem_36 = cat_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty_2: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_44: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty_2, 3, 0, 192)
        copy_4: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_44, getitem_40);  slice_44 = getitem_40 = None
        slice_scatter_4: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty_2, copy_4, 3, 0, 192);  empty_2 = copy_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_47: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter_4, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_79: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_39, [1, 1, 4096, 64]);  getitem_39 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_42: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_79, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_71: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_42, unsqueeze_28)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_43: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_79, 3, 1, 9223372036854775807, 2);  view_79 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_72: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_43, unsqueeze_29)
        sub_13: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_71, mul_72);  mul_71 = mul_72 = None
        mul_73: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_43, unsqueeze_28);  slice_43 = unsqueeze_28 = None
        mul_74: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_42, unsqueeze_29);  slice_42 = unsqueeze_29 = None
        add_33: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_73, mul_74);  mul_73 = mul_74 = None
        cat_16: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_13, add_33], -1);  sub_13 = add_33 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_15: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_16, [-1, 64, -1, -1]);  cat_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_5: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_47, expand_15);  slice_47 = expand_15 = None
        slice_scatter_5: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter_4, copy_5, 3, 192, 9223372036854775807);  slice_scatter_4 = copy_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_10: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        convert_element_type_100: "i32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_49, torch.int32);  getitem_49 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_101: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_100, torch.int64)
        scatter_2: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_10, -1, convert_element_type_101, False);  full_default_10 = convert_element_type_101 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_35: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter_2, 1);  scatter_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_5: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_35);  unsqueeze_35 = None
        bitwise_and_4: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_5);  bitwise_not_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_12: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_11: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_5: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_4, full_default_12, full_default_11);  bitwise_and_4 = full_default_12 = full_default_11 = None
        expand_20: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_5, [1, 64, 4096, 4096]);  where_5 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_17, slice_scatter_5, getitem_41, expand_20, False, scale = 0.0625);  cat_17 = slice_scatter_5 = getitem_41 = expand_20 = None
        getitem_50: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_40: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_50, [0, 2, 1, 3]);  getitem_50 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_97: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_40, [1, 4096, -1]);  permute_40 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_98: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_97, [4096, 16384]);  view_97 = None
        permute_41: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg49_1, [1, 0]);  arg49_1 = None
        mm_29: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_98, permute_41);  view_98 = permute_41 = None
        view_99: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_29, [1, 4096, 6144]);  mm_29 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_38: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_28, view_99);  add_28 = view_99 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_104: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_38, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_12: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_104, 2)
        mean_11: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_12, [-1], True);  pow_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_39: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_11, 1e-05);  mean_11 = None
        rsqrt_14: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_87: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_104, rsqrt_14);  convert_element_type_104 = rsqrt_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_105: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_87, torch.bfloat16);  mul_87 = None
        mul_88: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg50_1, convert_element_type_105);  arg50_1 = convert_element_type_105 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_100: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_88, [4096, 6144])
        permute_42: "bf16[6144, 12288][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg51_1, [1, 0]);  arg51_1 = None
        mm_30: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.mm.default(view_100, permute_42);  view_100 = permute_42 = None
        view_101: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.reshape.default(mm_30, [1, 4096, 12288]);  mm_30 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_108: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_101, torch.float32);  view_101 = None
        neg_2: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_108)
        exp_2: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_40: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2: "f32[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_108, add_40);  convert_element_type_108 = add_40 = None
        convert_element_type_109: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_2, torch.bfloat16);  div_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_102: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_88, [4096, 6144]);  mul_88 = None
        permute_43: "bf16[6144, 12288][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg52_1, [1, 0]);  arg52_1 = None
        mm_31: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.mm.default(view_102, permute_43);  view_102 = permute_43 = None
        view_103: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.reshape.default(mm_31, [1, 4096, 12288]);  mm_31 = None
        mul_89: "bf16[1, 4096, 12288][50331648, 12288, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_109, view_103);  convert_element_type_109 = view_103 = None
        view_104: "bf16[4096, 12288][12288, 1]cuda:0" = torch.ops.aten.reshape.default(mul_89, [4096, 12288]);  mul_89 = None
        permute_44: "bf16[12288, 6144][1, 12288]cuda:0" = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        mm_32: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_104, permute_44);  view_104 = permute_44 = None
        view_105: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_32, [1, 4096, 6144]);  mm_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_41: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_38, view_105);  add_38 = view_105 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_114: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_41, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_13: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_114, 2)
        mean_12: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_13, [-1], True);  pow_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_42: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_12, 1e-05);  mean_12 = None
        rsqrt_15: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_90: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_114, rsqrt_15);  convert_element_type_114 = rsqrt_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_115: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_90, torch.bfloat16);  mul_90 = None
        mul_91: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg54_1, convert_element_type_115);  arg54_1 = convert_element_type_115 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_106: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_91, [4096, 6144])
        permute_45: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg55_1, [1, 0]);  arg55_1 = None
        mm_33: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_106, permute_45);  view_106 = permute_45 = None
        view_107: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_33, [1, 4096, 2048]);  mm_33 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_118: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_107, torch.float32);  view_107 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_14: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_118, 2)
        mean_13: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_14, [-1], True);  pow_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_43: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_13, 1e-06);  mean_13 = None
        rsqrt_16: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        mul_92: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_118, rsqrt_16);  convert_element_type_118 = rsqrt_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_119: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_92, torch.bfloat16);  mul_92 = None
        mul_93: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg56_1, convert_element_type_119);  arg56_1 = convert_element_type_119 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_108: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_93, [4096, 2048]);  mul_93 = None
        permute_46: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg57_1, [1, 0]);  arg57_1 = None
        mm_34: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_108, permute_46);  view_108 = permute_46 = None
        view_109: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_34, [1, 4096, 16384]);  mm_34 = None
        view_110: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_109, [1, 4096, -1, 256]);  view_109 = None
        permute_47: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3]);  view_110 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_15 = torch.ops.aten.split_with_sizes.default(permute_47, [192, 64], -1);  permute_47 = None
        getitem_54: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_15[0]
        getitem_55: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_15[1];  split_with_sizes_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_111: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_91, [4096, 6144]);  mul_91 = None
        permute_48: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg58_1, [1, 0]);  arg58_1 = None
        mm_35: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_111, permute_48);  view_111 = permute_48 = None
        view_112: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_35, [1, 4096, 576]);  mm_35 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_16 = torch.ops.aten.split_with_sizes.default(view_112, [512, 64], -1);  view_112 = None
        getitem_56: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_16[0]
        getitem_57: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_16[1];  split_with_sizes_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_124: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_56, torch.float32);  getitem_56 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_15: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_124, 2)
        mean_14: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_15, [-1], True);  pow_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_44: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_14, 1e-06);  mean_14 = None
        rsqrt_17: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        mul_94: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_124, rsqrt_17);  convert_element_type_124 = rsqrt_17 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_125: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_94, torch.bfloat16);  mul_94 = None
        mul_95: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg59_1, convert_element_type_125);  arg59_1 = convert_element_type_125 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_113: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_95, [1, 1, 4096, 512]);  mul_95 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_115: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_113, [4096, 512]);  view_113 = None
        permute_49: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg60_1, [1, 0]);  arg60_1 = None
        mm_36: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_115, permute_49);  view_115 = permute_49 = None
        view_116: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_36, [1, 1, 4096, 28672]);  mm_36 = None
        view_117: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_116, [1, 4096, -1, 448]);  view_116 = None
        permute_50: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3]);  view_117 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_17 = torch.ops.aten.split_with_sizes.default(permute_50, [192, 256], -1);  permute_50 = None
        getitem_58: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_17[0]
        getitem_59: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_17[1];  split_with_sizes_17 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_57: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_55, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_55: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_36: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_55, 1);  slice_55 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_96: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_57, unsqueeze_36)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_58: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_55, 3, 1, 9223372036854775807, 2);  getitem_55 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_56: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_37: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_56, 1);  slice_56 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_97: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_58, unsqueeze_37)
        sub_17: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_96, mul_97);  mul_96 = mul_97 = None
        mul_98: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_58, unsqueeze_36);  slice_58 = None
        mul_99: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_57, unsqueeze_37);  slice_57 = None
        add_45: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_98, mul_99);  mul_98 = mul_99 = None
        cat_22: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_17, add_45], -1);  sub_17 = add_45 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_24: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem_54, cat_22], -1);  getitem_54 = cat_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty_3: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_61: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty_3, 3, 0, 192)
        copy_6: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_61, getitem_58);  slice_61 = getitem_58 = None
        slice_scatter_6: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty_3, copy_6, 3, 0, 192);  empty_3 = copy_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_64: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter_6, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_114: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_57, [1, 1, 4096, 64]);  getitem_57 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_59: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_114, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_100: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_59, unsqueeze_36)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_60: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_114, 3, 1, 9223372036854775807, 2);  view_114 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_101: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_60, unsqueeze_37)
        sub_18: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_100, mul_101);  mul_100 = mul_101 = None
        mul_102: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_60, unsqueeze_36);  slice_60 = unsqueeze_36 = None
        mul_103: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_59, unsqueeze_37);  slice_59 = unsqueeze_37 = None
        add_46: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_102, mul_103);  mul_102 = mul_103 = None
        cat_23: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_18, add_46], -1);  sub_18 = add_46 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_21: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_23, [-1, 64, -1, -1]);  cat_23 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_7: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_64, expand_21);  slice_64 = expand_21 = None
        slice_scatter_7: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter_6, copy_7, 3, 192, 9223372036854775807);  slice_scatter_6 = copy_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_13: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_128: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_100, torch.int64)
        scatter_3: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_13, -1, convert_element_type_128, False);  full_default_13 = convert_element_type_128 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_38: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter_3, 1);  scatter_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_6: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_38);  unsqueeze_38 = None
        bitwise_and_5: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_6);  bitwise_not_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_15: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_14: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_6: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_5, full_default_15, full_default_14);  bitwise_and_5 = full_default_15 = full_default_14 = None
        expand_22: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_6, [1, 64, 4096, 4096]);  where_6 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_24, slice_scatter_7, getitem_59, expand_22, False, scale = 0.0625);  cat_24 = slice_scatter_7 = getitem_59 = expand_22 = None
        getitem_60: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        iota_7: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_51: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_119: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_51, [1, 4096, -1]);  permute_51 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_120: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_119, [4096, 16384]);  view_119 = None
        permute_52: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        mm_37: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_120, permute_52);  view_120 = permute_52 = None
        view_121: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_37, [1, 4096, 6144]);  mm_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_47: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_41, view_121);  add_41 = view_121 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_131: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_47, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_16: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_131, 2)
        mean_15: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_16, [-1], True);  pow_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_48: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_15, 1e-05);  mean_15 = None
        rsqrt_18: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        mul_104: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_131, rsqrt_18);  convert_element_type_131 = rsqrt_18 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_132: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_104, torch.bfloat16);  mul_104 = None
        mul_105: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg62_1, convert_element_type_132);  arg62_1 = convert_element_type_132 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:469 in forward, code: hidden_states = hidden_states.view(-1, self.hidden_dim)
        view_122: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_105, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:470 in forward, code: router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        convert_element_type_133: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_122, torch.float32);  view_122 = None
        permute_53: "f32[6144, 256][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg63_1, [1, 0]);  arg63_1 = None
        mm_38: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.mm.default(convert_element_type_133, permute_53);  convert_element_type_133 = permute_53 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:471 in forward, code: scores = router_logits.sigmoid()
        sigmoid: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.sigmoid.default(mm_38);  mm_38 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:472 in forward, code: scores_for_choice = scores + self.e_score_correction_bias
        add_49: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.add.Tensor(sigmoid, arg64_1);  arg64_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:474 in forward, code: scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
        view_123: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.reshape.default(add_49, [-1, 1, 256])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:475 in forward, code: .topk(2, dim=-1)[0]
        isnan: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.isnan.default(view_123)
        full_default_16: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_7: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(isnan, full_default_16, view_123);  isnan = full_default_16 = None
        view_124: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.view.dtype(where_7, torch.int32);  where_7 = None
        lt: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_124, 0)
        bitwise_xor: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_124, 2147483647)
        where_8: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(lt, bitwise_xor, view_124);  lt = bitwise_xor = view_124 = None
        argmax: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_8, 2, True)
        gather: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_123, 2, argmax)
        iota_5: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        eq_1: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_5, argmax);  iota_5 = argmax = None
        full_default_17: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_9: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(eq_1, full_default_17, where_8);  eq_1 = full_default_17 = where_8 = None
        argmax_1: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_9, 2, True);  where_9 = None
        gather_1: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_123, 2, argmax_1);  view_123 = argmax_1 = None
        cat_25: "f32[4096, 1, 2][2, 2, 1]cuda:0" = torch.ops.aten.cat.default([gather, gather_1], 2);  gather = gather_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:476 in forward, code: .sum(dim=-1)
        sum_1: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(cat_25, [-1]);  cat_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:478 in forward, code: group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        isnan_1: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.isnan.default(sum_1)
        full_default_18: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_11: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(isnan_1, full_default_18, sum_1);  isnan_1 = full_default_18 = sum_1 = None
        view_125: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.view.dtype(where_11, torch.int32);  where_11 = None
        lt_1: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_125, 0)
        bitwise_xor_1: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_125, 2147483647)
        where_12: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(lt_1, bitwise_xor_1, view_125);  lt_1 = bitwise_xor_1 = view_125 = None
        argmax_2: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_12, 1, True);  where_12 = None

        # No stacktrace found for following nodes
        expand_default_4: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.expand.default(argmax_2, [4096, 1]);  argmax_2 = None
        iota_default_4: "i64[1][1]cuda:0" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view_default_4: "i64[1, 1][1, 1]cuda:0" = torch.ops.aten.reshape.default(iota_default_4, [1, 1]);  iota_default_4 = None
        eq_tensor_4: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.eq.Tensor(expand_default_4, view_default_4);  expand_default_4 = view_default_4 = None
        scalar_tensor_default_9: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_default_8: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        where_self_4: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(eq_tensor_4, scalar_tensor_default_9, scalar_tensor_default_8);  eq_tensor_4 = scalar_tensor_default_9 = scalar_tensor_default_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:480 in forward, code: group_mask.scatter_(1, group_idx, 1)
        convert_element_type_default_4: "f32[4096, 1][1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(where_self_4, torch.float32);  where_self_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:484 in forward, code: .reshape(-1, self.num_experts)
        unsqueeze_42: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_default_4, -1);  convert_element_type_default_4 = None
        expand_25: "f32[4096, 1, 256][1, 1, 0]cuda:0" = torch.ops.aten.expand.default(unsqueeze_42, [-1, 1, 256]);  unsqueeze_42 = None
        view_127: "f32[4096, 256][1, 0]cuda:0" = torch.ops.aten.reshape.default(expand_25, [4096, 256]);  expand_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:486 in forward, code: scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        convert_element_type_134: "b8[4096, 256][256, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_127, torch.bool);  view_127 = None
        bitwise_not_7: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_not.default(convert_element_type_134);  convert_element_type_134 = None
        full_default_20: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_14: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_7, full_default_20, add_49);  bitwise_not_7 = full_default_20 = add_49 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        isnan_2: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.isnan.default(where_14)
        full_default_21: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_15: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(isnan_2, full_default_21, where_14);  isnan_2 = full_default_21 = where_14 = None
        view_128: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.view.dtype(where_15, torch.int32);  where_15 = None
        lt_2: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_128, 0)
        bitwise_xor_2: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_128, 2147483647)
        where_16: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(lt_2, bitwise_xor_2, view_128);  lt_2 = bitwise_xor_2 = view_128 = None
        argmax_3: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_16, 1, True)
        eq_4: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_7, argmax_3)
        full_default_22: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_17: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_4, full_default_22, where_16);  eq_4 = full_default_22 = where_16 = None
        argmax_4: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_17, 1, True)
        eq_5: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_7, argmax_4)
        full_default_23: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_18: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_5, full_default_23, where_17);  eq_5 = full_default_23 = where_17 = None
        argmax_5: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_18, 1, True)
        eq_6: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_7, argmax_5)
        full_default_24: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_19: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_6, full_default_24, where_18);  eq_6 = full_default_24 = where_18 = None
        argmax_6: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_19, 1, True)
        eq_7: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_7, argmax_6)
        full_default_25: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_20: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_7, full_default_25, where_19);  eq_7 = full_default_25 = where_19 = None
        argmax_7: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_20, 1, True)
        eq_8: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_7, argmax_7)
        full_default_26: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_21: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_8, full_default_26, where_20);  eq_8 = full_default_26 = where_20 = None
        argmax_8: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_21, 1, True)
        eq_9: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_7, argmax_8)
        full_default_27: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_22: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_9, full_default_27, where_21);  eq_9 = full_default_27 = where_21 = None
        argmax_9: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_22, 1, True)
        eq_10: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_7, argmax_9);  iota_7 = None
        full_default_28: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_23: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_10, full_default_28, where_22);  eq_10 = full_default_28 = where_22 = None
        argmax_10: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_23, 1, True);  where_23 = None
        cat_28: "i64[4096, 8][8, 1]cuda:0" = torch.ops.aten.cat.default([argmax_3, argmax_4, argmax_5, argmax_6, argmax_7, argmax_8, argmax_9, argmax_10], 1);  argmax_3 = argmax_4 = argmax_5 = argmax_6 = argmax_7 = argmax_8 = argmax_9 = argmax_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:437 in grouped_mm_experts_forward, code: expert_ids = top_k_index.reshape(-1)  # (S,)
        view_131: "i64[32768][1]cuda:0" = torch.ops.aten.reshape.default(cat_28, [-1])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:440 in grouped_mm_experts_forward, code: expert_ids_g, perm = torch.sort(expert_ids)
        sort = torch.ops.aten.sort.default(view_131);  view_131 = None
        getitem_64: "i64[32768][1]cuda:0" = sort[0]
        getitem_65: "i64[32768][1]cuda:0" = sort[1];  sort = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:554 in forward, code: hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        view_129: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_105, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:441 in grouped_mm_experts_forward, code: selected_hidden_states_g = hidden_states[perm // num_top_k]
        div_4: "i64[32768][1]cuda:0" = torch.ops.aten.div.Tensor_mode(getitem_65, 8, rounding_mode = 'floor')
        index_4: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(view_129, [div_4]);  view_129 = div_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_54: "bf16[256, 6144, 4096][25165824, 1, 6144]cuda:0" = torch.ops.aten.permute.default(arg65_1, [0, 2, 1]);  arg65_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:448 in grouped_mm_experts_forward, code: histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
        convert_element_type_135: "i32[32768][1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_64, torch.int32);  getitem_64 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:449 in grouped_mm_experts_forward, code: tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
        histc: "i32[256][1]cuda:0" = torch.ops.aten.histc.default(convert_element_type_135, 256, 0, 255);  convert_element_type_135 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:450 in grouped_mm_experts_forward, code: offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        cumsum_1: "i32[256][1]cuda:0" = torch.ops.aten.cumsum.default(histc, 0, dtype = torch.int32);  histc = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm: "bf16[32768, 4096][4096, 1]cuda:0" = torch.ops.aten._grouped_mm.default(index_4, permute_54, cumsum_1);  index_4 = permute_54 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:578 in _default_apply_gate, code: gate, up = gate_up_out.chunk(2, dim=-1)  # (S, intermediate_dim)
        split = torch.ops.aten.split.Tensor(_grouped_mm, 2048, -1);  _grouped_mm = None
        getitem_66: "bf16[32768, 2048][4096, 1]cuda:0" = split[0]
        getitem_67: "bf16[32768, 2048][4096, 1]cuda:0" = split[1];  split = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_136: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_66, torch.float32);  getitem_66 = None
        neg_3: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_136)
        exp_3: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_51: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_5: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_136, add_51);  convert_element_type_136 = add_51 = None
        convert_element_type_137: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_5, torch.bfloat16);  div_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:579 in _default_apply_gate, code: return self.act_fn(gate) * up  # (S, intermediate_dim)
        mul_107: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_137, getitem_67);  convert_element_type_137 = getitem_67 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_55: "bf16[256, 2048, 6144][12582912, 1, 2048]cuda:0" = torch.ops.aten.permute.default(arg66_1, [0, 2, 1]);  arg66_1 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_1: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten._grouped_mm.default(mul_107, permute_55, cumsum_1);  mul_107 = permute_55 = cumsum_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:488 in forward, code: topk_weights = scores.gather(1, topk_indices)
        gather_11: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.gather.default(sigmoid, 1, cat_28);  sigmoid = cat_28 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:490 in forward, code: denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        sum_2: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather_11, [-1], True)
        add_50: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_2, 1e-20);  sum_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:491 in forward, code: topk_weights /= denominator
        div_3: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(gather_11, add_50);  gather_11 = add_50 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:492 in forward, code: topk_weights = topk_weights * self.routed_scaling_factor
        mul_106: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_3, 2.5);  div_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:436 in grouped_mm_experts_forward, code: sample_weights = top_k_weights.reshape(-1)  # (S,)
        view_130: "f32[32768][1]cuda:0" = torch.ops.aten.reshape.default(mul_106, [-1]);  mul_106 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:442 in grouped_mm_experts_forward, code: sample_weights_g = sample_weights[perm]
        index_5: "f32[32768][1]cuda:0" = torch.ops.aten.index.Tensor(view_130, [getitem_65]);  view_130 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:524 in grouped_mm_experts_forward, code: weighted_out = proj_out * sample_weights_g.unsqueeze(-1)  # (S, hidden_dim)
        unsqueeze_43: "f32[32768, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(index_5, -1);  index_5 = None
        mul_108: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(_grouped_mm_1, unsqueeze_43);  _grouped_mm_1 = unsqueeze_43 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:527 in grouped_mm_experts_forward, code: inv_perm = torch.empty_like(perm)
        empty_4: "i64[32768][1]cuda:0" = torch.ops.aten.empty.memory_format([32768], dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:528 in grouped_mm_experts_forward, code: inv_perm[perm] = torch.arange(perm.size(0), device=device)
        iota_8: "i64[32768][1]cuda:0" = torch.ops.prims.iota.default(32768, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        index_put: "i64[32768][1]cuda:0" = torch.ops.aten.index_put.default(empty_4, [getitem_65], iota_8);  empty_4 = getitem_65 = iota_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:529 in grouped_mm_experts_forward, code: weighted_out = weighted_out[inv_perm]  # (S, hidden_dim)
        index_6: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(mul_108, [index_put]);  mul_108 = index_put = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:535 in grouped_mm_experts_forward, code: final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
        view_132: "f32[4096, 8, 6144][49152, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(index_6, [4096, 8, 6144]);  index_6 = None
        sum_3: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(view_132, [1]);  view_132 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:537 in grouped_mm_experts_forward, code: return final_hidden_states.to(hidden_states.dtype)
        convert_element_type_138: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_3, torch.bfloat16);  sum_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:555 in forward, code: hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        view_133: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_138, [1, 4096, 6144]);  convert_element_type_138 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_134: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_105, [4096, 6144])
        permute_56: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg67_1, [1, 0]);  arg67_1 = None
        mm_39: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_134, permute_56);  view_134 = permute_56 = None
        view_135: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_39, [1, 4096, 2048]);  mm_39 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_141: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_135, torch.float32);  view_135 = None
        neg_4: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_141)
        exp_4: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_52: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_6: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_141, add_52);  convert_element_type_141 = add_52 = None
        convert_element_type_142: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_6, torch.bfloat16);  div_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_136: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_105, [4096, 6144]);  mul_105 = None
        permute_57: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg68_1, [1, 0]);  arg68_1 = None
        mm_40: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_136, permute_57);  view_136 = permute_57 = None
        view_137: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_40, [1, 4096, 2048]);  mm_40 = None
        mul_109: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_142, view_137);  convert_element_type_142 = view_137 = None
        view_138: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_109, [4096, 2048]);  mul_109 = None
        permute_58: "bf16[2048, 6144][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg69_1, [1, 0]);  arg69_1 = None
        mm_41: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_138, permute_58);  view_138 = permute_58 = None
        view_139: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_41, [1, 4096, 6144]);  mm_41 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:556 in forward, code: hidden_states = hidden_states + self.shared_experts(residuals)
        add_53: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(view_133, view_139);  view_133 = view_139 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_54: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_47, add_53);  add_47 = add_53 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_147: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_54, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_17: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_147, 2)
        mean_16: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_17, [-1], True);  pow_17 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_55: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_16, 1e-05);  mean_16 = None
        rsqrt_19: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        mul_110: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_147, rsqrt_19);  convert_element_type_147 = rsqrt_19 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_148: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_110, torch.bfloat16);  mul_110 = None
        mul_111: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg70_1, convert_element_type_148);  arg70_1 = convert_element_type_148 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_140: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_111, [4096, 6144])
        permute_59: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg71_1, [1, 0]);  arg71_1 = None
        mm_42: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_140, permute_59);  view_140 = permute_59 = None
        view_141: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_42, [1, 4096, 2048]);  mm_42 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_151: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_141, torch.float32);  view_141 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_18: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_151, 2)
        mean_17: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_18, [-1], True);  pow_18 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_56: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_17, 1e-06);  mean_17 = None
        rsqrt_20: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_112: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_151, rsqrt_20);  convert_element_type_151 = rsqrt_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_152: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_112, torch.bfloat16);  mul_112 = None
        mul_113: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg72_1, convert_element_type_152);  arg72_1 = convert_element_type_152 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_142: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_113, [4096, 2048]);  mul_113 = None
        permute_60: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg73_1, [1, 0]);  arg73_1 = None
        mm_43: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_142, permute_60);  view_142 = permute_60 = None
        view_143: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_43, [1, 4096, 16384]);  mm_43 = None
        view_144: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_143, [1, 4096, -1, 256]);  view_143 = None
        permute_61: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_144, [0, 2, 1, 3]);  view_144 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_18 = torch.ops.aten.split_with_sizes.default(permute_61, [192, 64], -1);  permute_61 = None
        getitem_68: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_18[0]
        getitem_69: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_18[1];  split_with_sizes_18 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_145: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_111, [4096, 6144]);  mul_111 = None
        permute_62: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg74_1, [1, 0]);  arg74_1 = None
        mm_44: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_145, permute_62);  view_145 = permute_62 = None
        view_146: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_44, [1, 4096, 576]);  mm_44 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_19 = torch.ops.aten.split_with_sizes.default(view_146, [512, 64], -1);  view_146 = None
        getitem_70: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_19[0]
        getitem_71: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_19[1];  split_with_sizes_19 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_157: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_70, torch.float32);  getitem_70 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_19: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_157, 2)
        mean_18: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_19, [-1], True);  pow_19 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_57: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_18, 1e-06);  mean_18 = None
        rsqrt_21: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        mul_114: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_157, rsqrt_21);  convert_element_type_157 = rsqrt_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_158: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_114, torch.bfloat16);  mul_114 = None
        mul_115: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg75_1, convert_element_type_158);  arg75_1 = convert_element_type_158 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_147: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_115, [1, 1, 4096, 512]);  mul_115 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_149: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_147, [4096, 512]);  view_147 = None
        permute_63: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg76_1, [1, 0]);  arg76_1 = None
        mm_45: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_149, permute_63);  view_149 = permute_63 = None
        view_150: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_45, [1, 1, 4096, 28672]);  mm_45 = None
        view_151: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_150, [1, 4096, -1, 448]);  view_150 = None
        permute_64: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_151, [0, 2, 1, 3]);  view_151 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_20 = torch.ops.aten.split_with_sizes.default(permute_64, [192, 256], -1);  permute_64 = None
        getitem_72: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_20[0]
        getitem_73: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_20[1];  split_with_sizes_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_68: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_69, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_66: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_44: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_66, 1);  slice_66 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_116: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_68, unsqueeze_44)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_69: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_69, 3, 1, 9223372036854775807, 2);  getitem_69 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_67: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_45: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_67, 1);  slice_67 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_117: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_69, unsqueeze_45)
        sub_19: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_116, mul_117);  mul_116 = mul_117 = None
        mul_118: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_69, unsqueeze_44);  slice_69 = None
        mul_119: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_68, unsqueeze_45);  slice_68 = None
        add_58: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_118, mul_119);  mul_118 = mul_119 = None
        cat_29: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_19, add_58], -1);  sub_19 = add_58 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_31: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem_68, cat_29], -1);  getitem_68 = cat_29 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty_5: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_72: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty_5, 3, 0, 192)
        copy_8: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_72, getitem_72);  slice_72 = getitem_72 = None
        slice_scatter_8: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty_5, copy_8, 3, 0, 192);  empty_5 = copy_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_75: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter_8, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_148: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_71, [1, 1, 4096, 64]);  getitem_71 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_70: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_148, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_120: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_70, unsqueeze_44)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_71: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_148, 3, 1, 9223372036854775807, 2);  view_148 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_121: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_71, unsqueeze_45)
        sub_20: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_120, mul_121);  mul_120 = mul_121 = None
        mul_122: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_71, unsqueeze_44);  slice_71 = unsqueeze_44 = None
        mul_123: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_70, unsqueeze_45);  slice_70 = unsqueeze_45 = None
        add_59: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_122, mul_123);  mul_122 = mul_123 = None
        cat_30: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_20, add_59], -1);  sub_20 = add_59 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_26: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_30, [-1, 64, -1, -1]);  cat_30 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_9: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_75, expand_26);  slice_75 = expand_26 = None
        slice_scatter_9: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter_8, copy_9, 3, 192, 9223372036854775807);  slice_scatter_8 = copy_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_29: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_161: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_100, torch.int64)
        scatter_5: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_29, -1, convert_element_type_161, False);  full_default_29 = convert_element_type_161 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_46: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter_5, 1);  scatter_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_8: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_46);  unsqueeze_46 = None
        bitwise_and_6: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_8);  bitwise_not_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_31: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_30: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_25: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_6, full_default_31, full_default_30);  bitwise_and_6 = full_default_31 = full_default_30 = None
        expand_27: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_25, [1, 64, 4096, 4096]);  where_25 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_31, slice_scatter_9, getitem_73, expand_27, False, scale = 0.0625);  cat_31 = slice_scatter_9 = getitem_73 = expand_27 = None
        getitem_74: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        iota_11: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_65: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_74, [0, 2, 1, 3]);  getitem_74 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_153: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_65, [1, 4096, -1]);  permute_65 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_154: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_153, [4096, 16384]);  view_153 = None
        permute_66: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg77_1, [1, 0]);  arg77_1 = None
        mm_46: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_154, permute_66);  view_154 = permute_66 = None
        view_155: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_46, [1, 4096, 6144]);  mm_46 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_60: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_54, view_155);  add_54 = view_155 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_164: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_60, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_20: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_164, 2)
        mean_19: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_20, [-1], True);  pow_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_61: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_19, 1e-05);  mean_19 = None
        rsqrt_22: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        mul_124: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_164, rsqrt_22);  convert_element_type_164 = rsqrt_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_165: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_124, torch.bfloat16);  mul_124 = None
        mul_125: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg78_1, convert_element_type_165);  arg78_1 = convert_element_type_165 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:469 in forward, code: hidden_states = hidden_states.view(-1, self.hidden_dim)
        view_156: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_125, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:470 in forward, code: router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        convert_element_type_166: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_156, torch.float32);  view_156 = None
        permute_67: "f32[6144, 256][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        mm_47: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.mm.default(convert_element_type_166, permute_67);  convert_element_type_166 = permute_67 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:471 in forward, code: scores = router_logits.sigmoid()
        sigmoid_1: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.sigmoid.default(mm_47);  mm_47 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:472 in forward, code: scores_for_choice = scores + self.e_score_correction_bias
        add_62: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.add.Tensor(sigmoid_1, arg80_1);  arg80_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:474 in forward, code: scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
        view_157: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.reshape.default(add_62, [-1, 1, 256])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:475 in forward, code: .topk(2, dim=-1)[0]
        isnan_3: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.isnan.default(view_157)
        full_default_32: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_26: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(isnan_3, full_default_32, view_157);  isnan_3 = full_default_32 = None
        view_158: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.view.dtype(where_26, torch.int32);  where_26 = None
        lt_3: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_158, 0)
        bitwise_xor_3: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_158, 2147483647)
        where_27: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(lt_3, bitwise_xor_3, view_158);  lt_3 = bitwise_xor_3 = view_158 = None
        argmax_11: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_27, 2, True)
        gather_12: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_157, 2, argmax_11)
        iota_9: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        eq_12: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_9, argmax_11);  iota_9 = argmax_11 = None
        full_default_33: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_28: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(eq_12, full_default_33, where_27);  eq_12 = full_default_33 = where_27 = None
        argmax_12: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_28, 2, True);  where_28 = None
        gather_13: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_157, 2, argmax_12);  view_157 = argmax_12 = None
        cat_32: "f32[4096, 1, 2][2, 2, 1]cuda:0" = torch.ops.aten.cat.default([gather_12, gather_13], 2);  gather_12 = gather_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:476 in forward, code: .sum(dim=-1)
        sum_4: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(cat_32, [-1]);  cat_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:478 in forward, code: group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        isnan_4: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.isnan.default(sum_4)
        full_default_34: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_30: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(isnan_4, full_default_34, sum_4);  isnan_4 = full_default_34 = sum_4 = None
        view_159: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.view.dtype(where_30, torch.int32);  where_30 = None
        lt_4: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_159, 0)
        bitwise_xor_4: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_159, 2147483647)
        where_31: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(lt_4, bitwise_xor_4, view_159);  lt_4 = bitwise_xor_4 = view_159 = None
        argmax_13: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_31, 1, True);  where_31 = None

        # No stacktrace found for following nodes
        expand_default_3: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.expand.default(argmax_13, [4096, 1]);  argmax_13 = None
        iota_default_3: "i64[1][1]cuda:0" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view_default_3: "i64[1, 1][1, 1]cuda:0" = torch.ops.aten.reshape.default(iota_default_3, [1, 1]);  iota_default_3 = None
        eq_tensor_3: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.eq.Tensor(expand_default_3, view_default_3);  expand_default_3 = view_default_3 = None
        scalar_tensor_default_7: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_default_6: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        where_self_3: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(eq_tensor_3, scalar_tensor_default_7, scalar_tensor_default_6);  eq_tensor_3 = scalar_tensor_default_7 = scalar_tensor_default_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:480 in forward, code: group_mask.scatter_(1, group_idx, 1)
        convert_element_type_default_3: "f32[4096, 1][1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(where_self_3, torch.float32);  where_self_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:484 in forward, code: .reshape(-1, self.num_experts)
        unsqueeze_50: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_default_3, -1);  convert_element_type_default_3 = None
        expand_30: "f32[4096, 1, 256][1, 1, 0]cuda:0" = torch.ops.aten.expand.default(unsqueeze_50, [-1, 1, 256]);  unsqueeze_50 = None
        view_161: "f32[4096, 256][1, 0]cuda:0" = torch.ops.aten.reshape.default(expand_30, [4096, 256]);  expand_30 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:486 in forward, code: scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        convert_element_type_167: "b8[4096, 256][256, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_161, torch.bool);  view_161 = None
        bitwise_not_9: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_not.default(convert_element_type_167);  convert_element_type_167 = None
        full_default_36: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_33: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_9, full_default_36, add_62);  bitwise_not_9 = full_default_36 = add_62 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        isnan_5: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.isnan.default(where_33)
        full_default_37: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_34: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(isnan_5, full_default_37, where_33);  isnan_5 = full_default_37 = where_33 = None
        view_162: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.view.dtype(where_34, torch.int32);  where_34 = None
        lt_5: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_162, 0)
        bitwise_xor_5: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_162, 2147483647)
        where_35: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(lt_5, bitwise_xor_5, view_162);  lt_5 = bitwise_xor_5 = view_162 = None
        argmax_14: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_35, 1, True)
        eq_15: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_11, argmax_14)
        full_default_38: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_36: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_15, full_default_38, where_35);  eq_15 = full_default_38 = where_35 = None
        argmax_15: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_36, 1, True)
        eq_16: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_11, argmax_15)
        full_default_39: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_37: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_16, full_default_39, where_36);  eq_16 = full_default_39 = where_36 = None
        argmax_16: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_37, 1, True)
        eq_17: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_11, argmax_16)
        full_default_40: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_38: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_17, full_default_40, where_37);  eq_17 = full_default_40 = where_37 = None
        argmax_17: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_38, 1, True)
        eq_18: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_11, argmax_17)
        full_default_41: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_39: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_18, full_default_41, where_38);  eq_18 = full_default_41 = where_38 = None
        argmax_18: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_39, 1, True)
        eq_19: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_11, argmax_18)
        full_default_42: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_40: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_19, full_default_42, where_39);  eq_19 = full_default_42 = where_39 = None
        argmax_19: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_40, 1, True)
        eq_20: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_11, argmax_19)
        full_default_43: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_41: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_20, full_default_43, where_40);  eq_20 = full_default_43 = where_40 = None
        argmax_20: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_41, 1, True)
        eq_21: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_11, argmax_20);  iota_11 = None
        full_default_44: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_42: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_21, full_default_44, where_41);  eq_21 = full_default_44 = where_41 = None
        argmax_21: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_42, 1, True);  where_42 = None
        cat_35: "i64[4096, 8][8, 1]cuda:0" = torch.ops.aten.cat.default([argmax_14, argmax_15, argmax_16, argmax_17, argmax_18, argmax_19, argmax_20, argmax_21], 1);  argmax_14 = argmax_15 = argmax_16 = argmax_17 = argmax_18 = argmax_19 = argmax_20 = argmax_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:437 in grouped_mm_experts_forward, code: expert_ids = top_k_index.reshape(-1)  # (S,)
        view_165: "i64[32768][1]cuda:0" = torch.ops.aten.reshape.default(cat_35, [-1])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:440 in grouped_mm_experts_forward, code: expert_ids_g, perm = torch.sort(expert_ids)
        sort_1 = torch.ops.aten.sort.default(view_165);  view_165 = None
        getitem_78: "i64[32768][1]cuda:0" = sort_1[0]
        getitem_79: "i64[32768][1]cuda:0" = sort_1[1];  sort_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:554 in forward, code: hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        view_163: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_125, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:441 in grouped_mm_experts_forward, code: selected_hidden_states_g = hidden_states[perm // num_top_k]
        div_8: "i64[32768][1]cuda:0" = torch.ops.aten.div.Tensor_mode(getitem_79, 8, rounding_mode = 'floor')
        index_7: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(view_163, [div_8]);  view_163 = div_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_68: "bf16[256, 6144, 4096][25165824, 1, 6144]cuda:0" = torch.ops.aten.permute.default(arg81_1, [0, 2, 1]);  arg81_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:448 in grouped_mm_experts_forward, code: histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
        convert_element_type_168: "i32[32768][1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_78, torch.int32);  getitem_78 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:449 in grouped_mm_experts_forward, code: tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
        histc_1: "i32[256][1]cuda:0" = torch.ops.aten.histc.default(convert_element_type_168, 256, 0, 255);  convert_element_type_168 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:450 in grouped_mm_experts_forward, code: offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        cumsum_2: "i32[256][1]cuda:0" = torch.ops.aten.cumsum.default(histc_1, 0, dtype = torch.int32);  histc_1 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_2: "bf16[32768, 4096][4096, 1]cuda:0" = torch.ops.aten._grouped_mm.default(index_7, permute_68, cumsum_2);  index_7 = permute_68 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:578 in _default_apply_gate, code: gate, up = gate_up_out.chunk(2, dim=-1)  # (S, intermediate_dim)
        split_1 = torch.ops.aten.split.Tensor(_grouped_mm_2, 2048, -1);  _grouped_mm_2 = None
        getitem_80: "bf16[32768, 2048][4096, 1]cuda:0" = split_1[0]
        getitem_81: "bf16[32768, 2048][4096, 1]cuda:0" = split_1[1];  split_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_169: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_80, torch.float32);  getitem_80 = None
        neg_5: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_169)
        exp_5: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_64: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_9: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_169, add_64);  convert_element_type_169 = add_64 = None
        convert_element_type_170: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_9, torch.bfloat16);  div_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:579 in _default_apply_gate, code: return self.act_fn(gate) * up  # (S, intermediate_dim)
        mul_127: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_170, getitem_81);  convert_element_type_170 = getitem_81 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_69: "bf16[256, 2048, 6144][12582912, 1, 2048]cuda:0" = torch.ops.aten.permute.default(arg82_1, [0, 2, 1]);  arg82_1 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_3: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten._grouped_mm.default(mul_127, permute_69, cumsum_2);  mul_127 = permute_69 = cumsum_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:488 in forward, code: topk_weights = scores.gather(1, topk_indices)
        gather_23: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.gather.default(sigmoid_1, 1, cat_35);  sigmoid_1 = cat_35 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:490 in forward, code: denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        sum_5: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather_23, [-1], True)
        add_63: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_5, 1e-20);  sum_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:491 in forward, code: topk_weights /= denominator
        div_7: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(gather_23, add_63);  gather_23 = add_63 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:492 in forward, code: topk_weights = topk_weights * self.routed_scaling_factor
        mul_126: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_7, 2.5);  div_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:436 in grouped_mm_experts_forward, code: sample_weights = top_k_weights.reshape(-1)  # (S,)
        view_164: "f32[32768][1]cuda:0" = torch.ops.aten.reshape.default(mul_126, [-1]);  mul_126 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:442 in grouped_mm_experts_forward, code: sample_weights_g = sample_weights[perm]
        index_8: "f32[32768][1]cuda:0" = torch.ops.aten.index.Tensor(view_164, [getitem_79]);  view_164 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:524 in grouped_mm_experts_forward, code: weighted_out = proj_out * sample_weights_g.unsqueeze(-1)  # (S, hidden_dim)
        unsqueeze_51: "f32[32768, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(index_8, -1);  index_8 = None
        mul_128: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(_grouped_mm_3, unsqueeze_51);  _grouped_mm_3 = unsqueeze_51 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:527 in grouped_mm_experts_forward, code: inv_perm = torch.empty_like(perm)
        empty_6: "i64[32768][1]cuda:0" = torch.ops.aten.empty.memory_format([32768], dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:528 in grouped_mm_experts_forward, code: inv_perm[perm] = torch.arange(perm.size(0), device=device)
        iota_12: "i64[32768][1]cuda:0" = torch.ops.prims.iota.default(32768, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        index_put_1: "i64[32768][1]cuda:0" = torch.ops.aten.index_put.default(empty_6, [getitem_79], iota_12);  empty_6 = getitem_79 = iota_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:529 in grouped_mm_experts_forward, code: weighted_out = weighted_out[inv_perm]  # (S, hidden_dim)
        index_9: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(mul_128, [index_put_1]);  mul_128 = index_put_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:535 in grouped_mm_experts_forward, code: final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
        view_166: "f32[4096, 8, 6144][49152, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(index_9, [4096, 8, 6144]);  index_9 = None
        sum_6: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(view_166, [1]);  view_166 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:537 in grouped_mm_experts_forward, code: return final_hidden_states.to(hidden_states.dtype)
        convert_element_type_171: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_6, torch.bfloat16);  sum_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:555 in forward, code: hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        view_167: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_171, [1, 4096, 6144]);  convert_element_type_171 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_168: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_125, [4096, 6144])
        permute_70: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg83_1, [1, 0]);  arg83_1 = None
        mm_48: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_168, permute_70);  view_168 = permute_70 = None
        view_169: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_48, [1, 4096, 2048]);  mm_48 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_174: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_169, torch.float32);  view_169 = None
        neg_6: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_174)
        exp_6: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_65: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_10: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_174, add_65);  convert_element_type_174 = add_65 = None
        convert_element_type_175: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_10, torch.bfloat16);  div_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_170: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_125, [4096, 6144]);  mul_125 = None
        permute_71: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg84_1, [1, 0]);  arg84_1 = None
        mm_49: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_170, permute_71);  view_170 = permute_71 = None
        view_171: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_49, [1, 4096, 2048]);  mm_49 = None
        mul_129: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_175, view_171);  convert_element_type_175 = view_171 = None
        view_172: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_129, [4096, 2048]);  mul_129 = None
        permute_72: "bf16[2048, 6144][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        mm_50: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_172, permute_72);  view_172 = permute_72 = None
        view_173: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_50, [1, 4096, 6144]);  mm_50 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:556 in forward, code: hidden_states = hidden_states + self.shared_experts(residuals)
        add_66: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(view_167, view_173);  view_167 = view_173 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_67: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_60, add_66);  add_60 = add_66 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_180: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_67, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_21: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_180, 2)
        mean_20: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_21, [-1], True);  pow_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_68: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_20, 1e-05);  mean_20 = None
        rsqrt_23: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        mul_130: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_180, rsqrt_23);  convert_element_type_180 = rsqrt_23 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_181: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_130, torch.bfloat16);  mul_130 = None
        mul_131: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg86_1, convert_element_type_181);  arg86_1 = convert_element_type_181 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_174: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_131, [4096, 6144])
        permute_73: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg87_1, [1, 0]);  arg87_1 = None
        mm_51: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_174, permute_73);  view_174 = permute_73 = None
        view_175: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_51, [1, 4096, 2048]);  mm_51 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_184: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_175, torch.float32);  view_175 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_22: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_184, 2)
        mean_21: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_22, [-1], True);  pow_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_69: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_21, 1e-06);  mean_21 = None
        rsqrt_24: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        mul_132: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_184, rsqrt_24);  convert_element_type_184 = rsqrt_24 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_185: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_132, torch.bfloat16);  mul_132 = None
        mul_133: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg88_1, convert_element_type_185);  arg88_1 = convert_element_type_185 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_176: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_133, [4096, 2048]);  mul_133 = None
        permute_74: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        mm_52: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_176, permute_74);  view_176 = permute_74 = None
        view_177: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_52, [1, 4096, 16384]);  mm_52 = None
        view_178: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_177, [1, 4096, -1, 256]);  view_177 = None
        permute_75: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_178, [0, 2, 1, 3]);  view_178 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_21 = torch.ops.aten.split_with_sizes.default(permute_75, [192, 64], -1);  permute_75 = None
        getitem_82: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_21[0]
        getitem_83: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_21[1];  split_with_sizes_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_179: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_131, [4096, 6144]);  mul_131 = None
        permute_76: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg90_1, [1, 0]);  arg90_1 = None
        mm_53: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_179, permute_76);  view_179 = permute_76 = None
        view_180: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_53, [1, 4096, 576]);  mm_53 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_22 = torch.ops.aten.split_with_sizes.default(view_180, [512, 64], -1);  view_180 = None
        getitem_84: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_22[0]
        getitem_85: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_22[1];  split_with_sizes_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_190: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_84, torch.float32);  getitem_84 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_23: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_190, 2)
        mean_22: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_23, [-1], True);  pow_23 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_70: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_22, 1e-06);  mean_22 = None
        rsqrt_25: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        mul_134: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_190, rsqrt_25);  convert_element_type_190 = rsqrt_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_191: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_134, torch.bfloat16);  mul_134 = None
        mul_135: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg91_1, convert_element_type_191);  arg91_1 = convert_element_type_191 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_181: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_135, [1, 1, 4096, 512]);  mul_135 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_183: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_181, [4096, 512]);  view_181 = None
        permute_77: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg92_1, [1, 0]);  arg92_1 = None
        mm_54: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_183, permute_77);  view_183 = permute_77 = None
        view_184: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_54, [1, 1, 4096, 28672]);  mm_54 = None
        view_185: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_184, [1, 4096, -1, 448]);  view_184 = None
        permute_78: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_185, [0, 2, 1, 3]);  view_185 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_23 = torch.ops.aten.split_with_sizes.default(permute_78, [192, 256], -1);  permute_78 = None
        getitem_86: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_23[0]
        getitem_87: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_23[1];  split_with_sizes_23 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_79: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_83, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_77: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_52: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_77, 1);  slice_77 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_136: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_79, unsqueeze_52)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_80: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_83, 3, 1, 9223372036854775807, 2);  getitem_83 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_78: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_53: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_78, 1);  slice_78 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_137: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_80, unsqueeze_53)
        sub_21: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_136, mul_137);  mul_136 = mul_137 = None
        mul_138: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_80, unsqueeze_52);  slice_80 = None
        mul_139: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_79, unsqueeze_53);  slice_79 = None
        add_71: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_138, mul_139);  mul_138 = mul_139 = None
        cat_36: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_21, add_71], -1);  sub_21 = add_71 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_38: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem_82, cat_36], -1);  getitem_82 = cat_36 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty_7: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_83: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty_7, 3, 0, 192)
        copy_10: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_83, getitem_86);  slice_83 = getitem_86 = None
        slice_scatter_10: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty_7, copy_10, 3, 0, 192);  empty_7 = copy_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_86: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter_10, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_182: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_85, [1, 1, 4096, 64]);  getitem_85 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_81: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_182, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_140: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_81, unsqueeze_52)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_82: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_182, 3, 1, 9223372036854775807, 2);  view_182 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_141: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_82, unsqueeze_53)
        sub_22: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_140, mul_141);  mul_140 = mul_141 = None
        mul_142: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_82, unsqueeze_52);  slice_82 = unsqueeze_52 = None
        mul_143: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_81, unsqueeze_53);  slice_81 = unsqueeze_53 = None
        add_72: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_142, mul_143);  mul_142 = mul_143 = None
        cat_37: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_22, add_72], -1);  sub_22 = add_72 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_31: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_37, [-1, 64, -1, -1]);  cat_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_11: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_86, expand_31);  slice_86 = expand_31 = None
        slice_scatter_11: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter_10, copy_11, 3, 192, 9223372036854775807);  slice_scatter_10 = copy_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_45: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_194: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_100, torch.int64);  convert_element_type_100 = None
        scatter_7: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_45, -1, convert_element_type_194, False);  full_default_45 = convert_element_type_194 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_54: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter_7, 1);  scatter_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_10: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_54);  unsqueeze_54 = None
        bitwise_and_7: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_10);  bitwise_not_10 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_47: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_46: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_44: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_7, full_default_47, full_default_46);  bitwise_and_7 = full_default_47 = full_default_46 = None
        expand_32: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_44, [1, 64, 4096, 4096]);  where_44 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_38, slice_scatter_11, getitem_87, expand_32, False, scale = 0.0625);  cat_38 = slice_scatter_11 = getitem_87 = expand_32 = None
        getitem_88: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        iota_15: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_79: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_88, [0, 2, 1, 3]);  getitem_88 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_187: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_79, [1, 4096, -1]);  permute_79 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_188: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_187, [4096, 16384]);  view_187 = None
        permute_80: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg93_1, [1, 0]);  arg93_1 = None
        mm_55: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_188, permute_80);  view_188 = permute_80 = None
        view_189: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_55, [1, 4096, 6144]);  mm_55 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_73: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_67, view_189);  add_67 = view_189 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_197: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_73, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_24: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_197, 2)
        mean_23: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_24, [-1], True);  pow_24 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_74: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_23, 1e-05);  mean_23 = None
        rsqrt_26: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        mul_144: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_197, rsqrt_26);  convert_element_type_197 = rsqrt_26 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_198: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_144, torch.bfloat16);  mul_144 = None
        mul_145: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg94_1, convert_element_type_198);  arg94_1 = convert_element_type_198 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:469 in forward, code: hidden_states = hidden_states.view(-1, self.hidden_dim)
        view_190: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_145, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:470 in forward, code: router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        convert_element_type_199: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_190, torch.float32);  view_190 = None
        permute_81: "f32[6144, 256][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg95_1, [1, 0]);  arg95_1 = None
        mm_56: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.mm.default(convert_element_type_199, permute_81);  convert_element_type_199 = permute_81 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:471 in forward, code: scores = router_logits.sigmoid()
        sigmoid_2: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.sigmoid.default(mm_56);  mm_56 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:472 in forward, code: scores_for_choice = scores + self.e_score_correction_bias
        add_75: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.add.Tensor(sigmoid_2, arg96_1);  arg96_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:474 in forward, code: scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
        view_191: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.reshape.default(add_75, [-1, 1, 256])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:475 in forward, code: .topk(2, dim=-1)[0]
        isnan_6: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.isnan.default(view_191)
        full_default_48: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_45: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(isnan_6, full_default_48, view_191);  isnan_6 = full_default_48 = None
        view_192: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.view.dtype(where_45, torch.int32);  where_45 = None
        lt_6: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_192, 0)
        bitwise_xor_6: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_192, 2147483647)
        where_46: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(lt_6, bitwise_xor_6, view_192);  lt_6 = bitwise_xor_6 = view_192 = None
        argmax_22: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_46, 2, True)
        gather_24: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_191, 2, argmax_22)
        iota_13: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        eq_23: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_13, argmax_22);  iota_13 = argmax_22 = None
        full_default_49: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_47: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(eq_23, full_default_49, where_46);  eq_23 = full_default_49 = where_46 = None
        argmax_23: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_47, 2, True);  where_47 = None
        gather_25: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_191, 2, argmax_23);  view_191 = argmax_23 = None
        cat_39: "f32[4096, 1, 2][2, 2, 1]cuda:0" = torch.ops.aten.cat.default([gather_24, gather_25], 2);  gather_24 = gather_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:476 in forward, code: .sum(dim=-1)
        sum_7: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(cat_39, [-1]);  cat_39 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:478 in forward, code: group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        isnan_7: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.isnan.default(sum_7)
        full_default_50: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_49: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(isnan_7, full_default_50, sum_7);  isnan_7 = full_default_50 = sum_7 = None
        view_193: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.view.dtype(where_49, torch.int32);  where_49 = None
        lt_7: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_193, 0)
        bitwise_xor_7: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_193, 2147483647)
        where_50: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(lt_7, bitwise_xor_7, view_193);  lt_7 = bitwise_xor_7 = view_193 = None
        argmax_24: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_50, 1, True);  where_50 = None

        # No stacktrace found for following nodes
        expand_default_2: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.expand.default(argmax_24, [4096, 1]);  argmax_24 = None
        iota_default_2: "i64[1][1]cuda:0" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view_default_2: "i64[1, 1][1, 1]cuda:0" = torch.ops.aten.reshape.default(iota_default_2, [1, 1]);  iota_default_2 = None
        eq_tensor_2: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.eq.Tensor(expand_default_2, view_default_2);  expand_default_2 = view_default_2 = None
        scalar_tensor_default_5: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_default_4: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        where_self_2: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(eq_tensor_2, scalar_tensor_default_5, scalar_tensor_default_4);  eq_tensor_2 = scalar_tensor_default_5 = scalar_tensor_default_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:480 in forward, code: group_mask.scatter_(1, group_idx, 1)
        convert_element_type_default_2: "f32[4096, 1][1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(where_self_2, torch.float32);  where_self_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:484 in forward, code: .reshape(-1, self.num_experts)
        unsqueeze_58: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_default_2, -1);  convert_element_type_default_2 = None
        expand_35: "f32[4096, 1, 256][1, 1, 0]cuda:0" = torch.ops.aten.expand.default(unsqueeze_58, [-1, 1, 256]);  unsqueeze_58 = None
        view_195: "f32[4096, 256][1, 0]cuda:0" = torch.ops.aten.reshape.default(expand_35, [4096, 256]);  expand_35 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:486 in forward, code: scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        convert_element_type_200: "b8[4096, 256][256, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_195, torch.bool);  view_195 = None
        bitwise_not_11: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_not.default(convert_element_type_200);  convert_element_type_200 = None
        full_default_52: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_52: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_11, full_default_52, add_75);  bitwise_not_11 = full_default_52 = add_75 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        isnan_8: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.isnan.default(where_52)
        full_default_53: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_53: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(isnan_8, full_default_53, where_52);  isnan_8 = full_default_53 = where_52 = None
        view_196: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.view.dtype(where_53, torch.int32);  where_53 = None
        lt_8: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_196, 0)
        bitwise_xor_8: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_196, 2147483647)
        where_54: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(lt_8, bitwise_xor_8, view_196);  lt_8 = bitwise_xor_8 = view_196 = None
        argmax_25: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_54, 1, True)
        eq_26: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_15, argmax_25)
        full_default_54: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_55: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_26, full_default_54, where_54);  eq_26 = full_default_54 = where_54 = None
        argmax_26: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_55, 1, True)
        eq_27: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_15, argmax_26)
        full_default_55: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_56: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_27, full_default_55, where_55);  eq_27 = full_default_55 = where_55 = None
        argmax_27: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_56, 1, True)
        eq_28: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_15, argmax_27)
        full_default_56: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_57: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_28, full_default_56, where_56);  eq_28 = full_default_56 = where_56 = None
        argmax_28: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_57, 1, True)
        eq_29: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_15, argmax_28)
        full_default_57: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_58: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_29, full_default_57, where_57);  eq_29 = full_default_57 = where_57 = None
        argmax_29: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_58, 1, True)
        eq_30: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_15, argmax_29)
        full_default_58: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_59: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_30, full_default_58, where_58);  eq_30 = full_default_58 = where_58 = None
        argmax_30: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_59, 1, True)
        eq_31: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_15, argmax_30)
        full_default_59: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_60: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_31, full_default_59, where_59);  eq_31 = full_default_59 = where_59 = None
        argmax_31: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_60, 1, True)
        eq_32: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_15, argmax_31);  iota_15 = None
        full_default_60: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_61: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_32, full_default_60, where_60);  eq_32 = full_default_60 = where_60 = None
        argmax_32: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_61, 1, True);  where_61 = None
        cat_42: "i64[4096, 8][8, 1]cuda:0" = torch.ops.aten.cat.default([argmax_25, argmax_26, argmax_27, argmax_28, argmax_29, argmax_30, argmax_31, argmax_32], 1);  argmax_25 = argmax_26 = argmax_27 = argmax_28 = argmax_29 = argmax_30 = argmax_31 = argmax_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:437 in grouped_mm_experts_forward, code: expert_ids = top_k_index.reshape(-1)  # (S,)
        view_199: "i64[32768][1]cuda:0" = torch.ops.aten.reshape.default(cat_42, [-1])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:440 in grouped_mm_experts_forward, code: expert_ids_g, perm = torch.sort(expert_ids)
        sort_2 = torch.ops.aten.sort.default(view_199);  view_199 = None
        getitem_92: "i64[32768][1]cuda:0" = sort_2[0]
        getitem_93: "i64[32768][1]cuda:0" = sort_2[1];  sort_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:554 in forward, code: hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        view_197: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_145, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:441 in grouped_mm_experts_forward, code: selected_hidden_states_g = hidden_states[perm // num_top_k]
        div_12: "i64[32768][1]cuda:0" = torch.ops.aten.div.Tensor_mode(getitem_93, 8, rounding_mode = 'floor')
        index_10: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(view_197, [div_12]);  view_197 = div_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_82: "bf16[256, 6144, 4096][25165824, 1, 6144]cuda:0" = torch.ops.aten.permute.default(arg97_1, [0, 2, 1]);  arg97_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:448 in grouped_mm_experts_forward, code: histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
        convert_element_type_201: "i32[32768][1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_92, torch.int32);  getitem_92 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:449 in grouped_mm_experts_forward, code: tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
        histc_2: "i32[256][1]cuda:0" = torch.ops.aten.histc.default(convert_element_type_201, 256, 0, 255);  convert_element_type_201 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:450 in grouped_mm_experts_forward, code: offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        cumsum_3: "i32[256][1]cuda:0" = torch.ops.aten.cumsum.default(histc_2, 0, dtype = torch.int32);  histc_2 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_4: "bf16[32768, 4096][4096, 1]cuda:0" = torch.ops.aten._grouped_mm.default(index_10, permute_82, cumsum_3);  index_10 = permute_82 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:578 in _default_apply_gate, code: gate, up = gate_up_out.chunk(2, dim=-1)  # (S, intermediate_dim)
        split_2 = torch.ops.aten.split.Tensor(_grouped_mm_4, 2048, -1);  _grouped_mm_4 = None
        getitem_94: "bf16[32768, 2048][4096, 1]cuda:0" = split_2[0]
        getitem_95: "bf16[32768, 2048][4096, 1]cuda:0" = split_2[1];  split_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_202: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_94, torch.float32);  getitem_94 = None
        neg_7: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_202)
        exp_7: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_77: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_13: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_202, add_77);  convert_element_type_202 = add_77 = None
        convert_element_type_203: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_13, torch.bfloat16);  div_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:579 in _default_apply_gate, code: return self.act_fn(gate) * up  # (S, intermediate_dim)
        mul_147: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_203, getitem_95);  convert_element_type_203 = getitem_95 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_83: "bf16[256, 2048, 6144][12582912, 1, 2048]cuda:0" = torch.ops.aten.permute.default(arg98_1, [0, 2, 1]);  arg98_1 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_5: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten._grouped_mm.default(mul_147, permute_83, cumsum_3);  mul_147 = permute_83 = cumsum_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:488 in forward, code: topk_weights = scores.gather(1, topk_indices)
        gather_35: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.gather.default(sigmoid_2, 1, cat_42);  sigmoid_2 = cat_42 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:490 in forward, code: denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        sum_8: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather_35, [-1], True)
        add_76: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_8, 1e-20);  sum_8 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:491 in forward, code: topk_weights /= denominator
        div_11: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(gather_35, add_76);  gather_35 = add_76 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:492 in forward, code: topk_weights = topk_weights * self.routed_scaling_factor
        mul_146: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_11, 2.5);  div_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:436 in grouped_mm_experts_forward, code: sample_weights = top_k_weights.reshape(-1)  # (S,)
        view_198: "f32[32768][1]cuda:0" = torch.ops.aten.reshape.default(mul_146, [-1]);  mul_146 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:442 in grouped_mm_experts_forward, code: sample_weights_g = sample_weights[perm]
        index_11: "f32[32768][1]cuda:0" = torch.ops.aten.index.Tensor(view_198, [getitem_93]);  view_198 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:524 in grouped_mm_experts_forward, code: weighted_out = proj_out * sample_weights_g.unsqueeze(-1)  # (S, hidden_dim)
        unsqueeze_59: "f32[32768, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(index_11, -1);  index_11 = None
        mul_148: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(_grouped_mm_5, unsqueeze_59);  _grouped_mm_5 = unsqueeze_59 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:527 in grouped_mm_experts_forward, code: inv_perm = torch.empty_like(perm)
        empty_8: "i64[32768][1]cuda:0" = torch.ops.aten.empty.memory_format([32768], dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:528 in grouped_mm_experts_forward, code: inv_perm[perm] = torch.arange(perm.size(0), device=device)
        iota_16: "i64[32768][1]cuda:0" = torch.ops.prims.iota.default(32768, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        index_put_2: "i64[32768][1]cuda:0" = torch.ops.aten.index_put.default(empty_8, [getitem_93], iota_16);  empty_8 = getitem_93 = iota_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:529 in grouped_mm_experts_forward, code: weighted_out = weighted_out[inv_perm]  # (S, hidden_dim)
        index_12: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(mul_148, [index_put_2]);  mul_148 = index_put_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:535 in grouped_mm_experts_forward, code: final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
        view_200: "f32[4096, 8, 6144][49152, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(index_12, [4096, 8, 6144]);  index_12 = None
        sum_9: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(view_200, [1]);  view_200 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:537 in grouped_mm_experts_forward, code: return final_hidden_states.to(hidden_states.dtype)
        convert_element_type_204: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_9, torch.bfloat16);  sum_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:555 in forward, code: hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        view_201: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_204, [1, 4096, 6144]);  convert_element_type_204 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_202: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_145, [4096, 6144])
        permute_84: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        mm_57: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_202, permute_84);  view_202 = permute_84 = None
        view_203: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_57, [1, 4096, 2048]);  mm_57 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_207: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_203, torch.float32);  view_203 = None
        neg_8: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_207)
        exp_8: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_78: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_14: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_207, add_78);  convert_element_type_207 = add_78 = None
        convert_element_type_208: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_14, torch.bfloat16);  div_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_204: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_145, [4096, 6144]);  mul_145 = None
        permute_85: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg100_1, [1, 0]);  arg100_1 = None
        mm_58: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_204, permute_85);  view_204 = permute_85 = None
        view_205: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_58, [1, 4096, 2048]);  mm_58 = None
        mul_149: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_208, view_205);  convert_element_type_208 = view_205 = None
        view_206: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_149, [4096, 2048]);  mul_149 = None
        permute_86: "bf16[2048, 6144][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        mm_59: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_206, permute_86);  view_206 = permute_86 = None
        view_207: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_59, [1, 4096, 6144]);  mm_59 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:556 in forward, code: hidden_states = hidden_states + self.shared_experts(residuals)
        add_79: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(view_201, view_207);  view_201 = view_207 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_80: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_73, add_79);  add_73 = add_79 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_213: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_80, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_25: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_213, 2)
        mean_24: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_25, [-1], True);  pow_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_81: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_24, 1e-05);  mean_24 = None
        rsqrt_27: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        mul_150: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_213, rsqrt_27);  convert_element_type_213 = rsqrt_27 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_214: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_150, torch.bfloat16);  mul_150 = None
        mul_151: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg102_1, convert_element_type_214);  arg102_1 = convert_element_type_214 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_208: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_151, [4096, 6144])
        permute_87: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        mm_60: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_208, permute_87);  view_208 = permute_87 = None
        view_209: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_60, [1, 4096, 2048]);  mm_60 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_217: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_209, torch.float32);  view_209 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_26: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_217, 2)
        mean_25: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_26, [-1], True);  pow_26 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_82: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_25, 1e-06);  mean_25 = None
        rsqrt_28: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        mul_152: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_217, rsqrt_28);  convert_element_type_217 = rsqrt_28 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_218: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_152, torch.bfloat16);  mul_152 = None
        mul_153: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg104_1, convert_element_type_218);  arg104_1 = convert_element_type_218 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_210: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_153, [4096, 2048])
        permute_88: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg105_1, [1, 0]);  arg105_1 = None
        mm_61: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_210, permute_88);  view_210 = permute_88 = None
        view_211: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_61, [1, 4096, 16384]);  mm_61 = None
        view_212: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_211, [1, 4096, -1, 256]);  view_211 = None
        permute_89: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_212, [0, 2, 1, 3]);  view_212 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_24 = torch.ops.aten.split_with_sizes.default(permute_89, [192, 64], -1);  permute_89 = None
        getitem_96: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_24[0]
        getitem_97: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_24[1];  split_with_sizes_24 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_213: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_151, [4096, 6144])
        permute_90: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg106_1, [1, 0]);  arg106_1 = None
        mm_62: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_213, permute_90);  view_213 = permute_90 = None
        view_214: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_62, [1, 4096, 576]);  mm_62 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_25 = torch.ops.aten.split_with_sizes.default(view_214, [512, 64], -1);  view_214 = None
        getitem_98: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_25[0]
        getitem_99: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_25[1];  split_with_sizes_25 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_223: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_98, torch.float32);  getitem_98 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_27: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_223, 2)
        mean_26: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_27, [-1], True);  pow_27 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_83: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_26, 1e-06);  mean_26 = None
        rsqrt_29: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        mul_154: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_223, rsqrt_29);  convert_element_type_223 = rsqrt_29 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_224: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_154, torch.bfloat16);  mul_154 = None
        mul_155: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg107_1, convert_element_type_224);  arg107_1 = convert_element_type_224 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_215: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_155, [1, 1, 4096, 512]);  mul_155 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_217: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_215, [4096, 512]);  view_215 = None
        permute_91: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg108_1, [1, 0]);  arg108_1 = None
        mm_63: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_217, permute_91);  view_217 = permute_91 = None
        view_218: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_63, [1, 1, 4096, 28672]);  mm_63 = None
        view_219: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_218, [1, 4096, -1, 448]);  view_218 = None
        permute_92: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_219, [0, 2, 1, 3]);  view_219 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_26 = torch.ops.aten.split_with_sizes.default(permute_92, [192, 256], -1);  permute_92 = None
        getitem_100: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_26[0]
        getitem_101: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_26[1];  split_with_sizes_26 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:213 in forward, code: q = self.wq_b(q_resid)  # [B, S, H*D]
        view_220: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_153, [4096, 2048]);  mul_153 = None
        permute_93: "bf16[2048, 4096][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg109_1, [1, 0]);  arg109_1 = None
        mm_64: "bf16[4096, 4096][4096, 1]cuda:0" = torch.ops.aten.mm.default(view_220, permute_93);  view_220 = permute_93 = None
        view_221: "bf16[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(mm_64, [1, 4096, 4096]);  mm_64 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:214 in forward, code: q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)  # [B, S, H, D]
        view_222: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(view_221, [1, 4096, 32, 128]);  view_221 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:215 in forward, code: q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_27 = torch.ops.aten.split_with_sizes.default(view_222, [64, 64], -1);  view_222 = None
        getitem_102: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_27[0]
        getitem_103: "bf16[1, 4096, 32, 64][16777216, 4096, 128, 1]cuda:0" = split_with_sizes_27[1];  split_with_sizes_27 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:217 in forward, code: k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)  # [B, S, 1, D]
        view_223: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_151, [4096, 6144])
        permute_94: "bf16[6144, 128][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg110_1, [1, 0]);  arg110_1 = None
        mm_65: "bf16[4096, 128][128, 1]cuda:0" = torch.ops.aten.mm.default(view_223, permute_94);  view_223 = permute_94 = None
        view_224: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.reshape.default(mm_65, [1, 4096, 128]);  mm_65 = None
        convert_element_type_231: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_224, torch.float32);  view_224 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(convert_element_type_231, [2], correction = 0, keepdim = True)
        getitem_104: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean_3[0]
        getitem_105: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = var_mean_3[1];  var_mean_3 = None
        sub_25: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_231, getitem_105);  convert_element_type_231 = getitem_105 = None
        add_86: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(getitem_104, 1e-06);  getitem_104 = None
        rsqrt_30: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        mul_164: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_25, rsqrt_30);  sub_25 = rsqrt_30 = None
        mul_165: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_164, arg111_1);  mul_164 = arg111_1 = None
        add_87: "f32[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_165, arg112_1);  mul_165 = arg112_1 = None
        convert_element_type_232: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_87, torch.bfloat16);  add_87 = None
        unsqueeze_62: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_232, 2);  convert_element_type_232 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:218 in forward, code: k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
        split_with_sizes_28 = torch.ops.aten.split_with_sizes.default(unsqueeze_62, [64, 64], -1);  unsqueeze_62 = None
        getitem_106: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_28[0]
        getitem_107: "bf16[1, 4096, 1, 64][524288, 128, 128, 1]cuda:0" = split_with_sizes_28[1];  split_with_sizes_28 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:395 in forward, code: attention_mask[:, 0, :, :],
        select_3: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.select.int(expand_1, 1, 0)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        bitwise_not_12: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(select_3);  select_3 = None
        full_default_61: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:232 in forward, code: weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
        convert_element_type_235: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_151, torch.float32);  mul_151 = None
        view_228: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_235, [4096, 6144]);  convert_element_type_235 = None
        permute_96: "f32[6144, 32][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg113_1, [1, 0]);  arg113_1 = None
        mm_66: "f32[4096, 32][32, 1]cuda:0" = torch.ops.aten.mm.default(view_228, permute_96);  view_228 = permute_96 = None
        view_229: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.reshape.default(mm_66, [1, 4096, 32]);  mm_66 = None
        mul_175: "f32[1, 4096, 32][131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_229, 0.1767766952966369);  view_229 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        unsqueeze_66: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(mul_175, -2);  mul_175 = None
        expand_39: "f32[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.expand.default(unsqueeze_66, [1, 4096, 1, 32]);  unsqueeze_66 = None
        view_230: "f32[4096, 1, 32][32, 32, 1]cuda:0" = torch.ops.aten.reshape.default(expand_39, [4096, 1, 32]);  expand_39 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_101: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_102, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_99: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_63: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_99, 2);  slice_99 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_166: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_101, unsqueeze_63)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_102: "bf16[1, 4096, 32, 32][16777216, 4096, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_102, 3, 1, 9223372036854775807, 2);  getitem_102 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_100: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_64: "bf16[1, 4096, 1, 32][262144, 64, 32, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_100, 2);  slice_100 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_167: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_102, unsqueeze_64)
        sub_26: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_166, mul_167);  mul_166 = mul_167 = None
        mul_168: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_102, unsqueeze_63);  slice_102 = None
        mul_169: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_101, unsqueeze_64);  slice_101 = None
        add_88: "bf16[1, 4096, 32, 32][4194304, 1024, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_168, mul_169);  mul_168 = mul_169 = None
        cat_46: "bf16[1, 4096, 32, 64][8388608, 2048, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_26, add_88], -1);  sub_26 = add_88 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:222 in forward, code: q = torch.cat([q_rot, q_pass], dim=-1)  # [B, S, H, D]
        cat_48: "bf16[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_46, getitem_103], -1);  cat_46 = getitem_103 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        convert_element_type_233: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_48, torch.float32);  cat_48 = None
        expand_37: "f32[1, 4096, 32, 128][16777216, 4096, 128, 1]cuda:0" = torch.ops.aten.expand.default(convert_element_type_233, [1, 4096, 32, 128]);  convert_element_type_233 = None
        view_225: "f32[4096, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.reshape.default(expand_37, [4096, 32, 128]);  expand_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_103: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_106, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_170: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_103, unsqueeze_63)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_104: "bf16[1, 4096, 1, 32][524288, 128, 128, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_106, 3, 1, 9223372036854775807, 2);  getitem_106 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_171: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_104, unsqueeze_64)
        sub_27: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_170, mul_171);  mul_170 = mul_171 = None
        mul_172: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_104, unsqueeze_63);  slice_104 = unsqueeze_63 = None
        mul_173: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_103, unsqueeze_64);  slice_103 = unsqueeze_64 = None
        add_89: "bf16[1, 4096, 1, 32][131072, 32, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_172, mul_173);  mul_172 = mul_173 = None
        cat_47: "bf16[1, 4096, 1, 64][262144, 64, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_27, add_89], -1);  sub_27 = add_89 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:223 in forward, code: k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)  # [B, S, D]
        cat_49: "bf16[1, 4096, 1, 128][524288, 128, 128, 1]cuda:0" = torch.ops.aten.cat.default([cat_47, getitem_107], -1);  cat_47 = getitem_107 = None
        squeeze_6: "bf16[1, 4096, 128][524288, 128, 1]cuda:0" = torch.ops.aten.squeeze.dim(cat_49, 2);  cat_49 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:228 in forward, code: scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
        permute_95: "bf16[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.aten.permute.default(squeeze_6, [0, 2, 1]);  squeeze_6 = None
        convert_element_type_234: "f32[1, 128, 4096][524288, 1, 128]cuda:0" = torch.ops.prims.convert_element_type.default(permute_95, torch.float32);  permute_95 = None
        unsqueeze_65: "f32[1, 1, 128, 4096][524288, 128, 1, 128]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_234, 1);  convert_element_type_234 = None
        expand_38: "f32[1, 4096, 128, 4096][524288, 0, 1, 128]cuda:0" = torch.ops.aten.expand.default(unsqueeze_65, [1, 4096, 128, 4096]);  unsqueeze_65 = None
        view_226: "f32[4096, 128, 4096][0, 1, 128]cuda:0" = torch.ops.aten.reshape.default(expand_38, [4096, 128, 4096]);  expand_38 = None
        bmm_6: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_225, view_226);  view_225 = view_226 = None
        view_227: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm_6, [1, 4096, 32, 4096]);  bmm_6 = None
        mul_174: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(view_227, 0.08838834764831845);  view_227 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:229 in forward, code: scores = F.relu(scores)
        relu_3: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.relu.default(mul_174);  mul_174 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:233 in forward, code: index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        expand_40: "f32[1, 4096, 32, 4096][536870912, 131072, 4096, 1]cuda:0" = torch.ops.aten.expand.default(relu_3, [1, 4096, 32, 4096]);  relu_3 = None
        view_231: "f32[4096, 32, 4096][131072, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(expand_40, [4096, 32, 4096]);  expand_40 = None
        bmm_7: "f32[4096, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.bmm.default(view_230, view_231);  view_230 = view_231 = None
        view_232: "f32[1, 4096, 1, 4096][16777216, 4096, 4096, 1]cuda:0" = torch.ops.aten.reshape.default(bmm_7, [1, 4096, 1, 4096]);  bmm_7 = None
        squeeze_7: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.squeeze.dim(view_232, -2);  view_232 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:237 in forward, code: index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
        where_63: "f32[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_12, full_default_61, squeeze_7);  bitwise_not_12 = full_default_61 = squeeze_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        topk_3 = torch.ops.aten.topk.default(where_63, 2048);  where_63 = None
        getitem_109: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = topk_3[1];  topk_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_90: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_97, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_88: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32)
        unsqueeze_60: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_88, 1);  slice_88 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_156: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_90, unsqueeze_60)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_91: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_97, 3, 1, 9223372036854775807, 2);  getitem_97 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_89: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32)
        unsqueeze_61: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_89, 1);  slice_89 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_157: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_91, unsqueeze_61)
        sub_23: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_156, mul_157);  mul_156 = mul_157 = None
        mul_158: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_91, unsqueeze_60);  slice_91 = None
        mul_159: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_90, unsqueeze_61);  slice_90 = None
        add_84: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_158, mul_159);  mul_158 = mul_159 = None
        cat_43: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_23, add_84], -1);  sub_23 = add_84 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_45: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem_96, cat_43], -1);  getitem_96 = cat_43 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty_9: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_94: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty_9, 3, 0, 192)
        copy_12: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_94, getitem_100);  slice_94 = getitem_100 = None
        slice_scatter_12: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty_9, copy_12, 3, 0, 192);  empty_9 = copy_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_97: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter_12, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_216: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_99, [1, 1, 4096, 64]);  getitem_99 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_92: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_216, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_160: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_92, unsqueeze_60)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_93: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_216, 3, 1, 9223372036854775807, 2);  view_216 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_161: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_93, unsqueeze_61)
        sub_24: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_160, mul_161);  mul_160 = mul_161 = None
        mul_162: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_93, unsqueeze_60);  slice_93 = unsqueeze_60 = None
        mul_163: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_92, unsqueeze_61);  slice_92 = unsqueeze_61 = None
        add_85: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_162, mul_163);  mul_162 = mul_163 = None
        cat_44: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_24, add_85], -1);  sub_24 = add_85 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_36: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_44, [-1, 64, -1, -1]);  cat_44 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_13: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_97, expand_36);  slice_97 = expand_36 = None
        slice_scatter_13: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter_12, copy_13, 3, 192, 9223372036854775807);  slice_scatter_12 = copy_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_62: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:242 in forward, code: return index_scores.topk(topk, dim=-1).indices.to(torch.int32)  # [B, S, topk]
        convert_element_type_236: "i32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_109, torch.int32);  getitem_109 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_237: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_236, torch.int64)
        scatter_9: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_62, -1, convert_element_type_237, False);  full_default_62 = convert_element_type_237 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_67: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter_9, 1);  scatter_9 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_13: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_67);  unsqueeze_67 = None
        bitwise_and_8: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_13);  bitwise_not_13 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_64: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_63: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_64: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_8, full_default_64, full_default_63);  bitwise_and_8 = full_default_64 = full_default_63 = None
        expand_41: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_64, [1, 64, 4096, 4096]);  where_64 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_45, slice_scatter_13, getitem_101, expand_41, False, scale = 0.0625);  cat_45 = slice_scatter_13 = getitem_101 = expand_41 = None
        getitem_110: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        iota_19: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_97: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_110, [0, 2, 1, 3]);  getitem_110 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_234: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_97, [1, 4096, -1]);  permute_97 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_235: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_234, [4096, 16384]);  view_234 = None
        permute_98: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg114_1, [1, 0]);  arg114_1 = None
        mm_67: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_235, permute_98);  view_235 = permute_98 = None
        view_236: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_67, [1, 4096, 6144]);  mm_67 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_90: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_80, view_236);  add_80 = view_236 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_240: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_90, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_28: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_240, 2)
        mean_27: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_28, [-1], True);  pow_28 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_91: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_27, 1e-05);  mean_27 = None
        rsqrt_31: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        mul_176: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_240, rsqrt_31);  convert_element_type_240 = rsqrt_31 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_241: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_176, torch.bfloat16);  mul_176 = None
        mul_177: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg115_1, convert_element_type_241);  arg115_1 = convert_element_type_241 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:469 in forward, code: hidden_states = hidden_states.view(-1, self.hidden_dim)
        view_237: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_177, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:470 in forward, code: router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        convert_element_type_242: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_237, torch.float32);  view_237 = None
        permute_99: "f32[6144, 256][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg116_1, [1, 0]);  arg116_1 = None
        mm_68: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.mm.default(convert_element_type_242, permute_99);  convert_element_type_242 = permute_99 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:471 in forward, code: scores = router_logits.sigmoid()
        sigmoid_3: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.sigmoid.default(mm_68);  mm_68 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:472 in forward, code: scores_for_choice = scores + self.e_score_correction_bias
        add_92: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.add.Tensor(sigmoid_3, arg117_1);  arg117_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:474 in forward, code: scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
        view_238: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.reshape.default(add_92, [-1, 1, 256])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:475 in forward, code: .topk(2, dim=-1)[0]
        isnan_9: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.isnan.default(view_238)
        full_default_65: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_65: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(isnan_9, full_default_65, view_238);  isnan_9 = full_default_65 = None
        view_239: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.view.dtype(where_65, torch.int32);  where_65 = None
        lt_9: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_239, 0)
        bitwise_xor_9: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_239, 2147483647)
        where_66: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(lt_9, bitwise_xor_9, view_239);  lt_9 = bitwise_xor_9 = view_239 = None
        argmax_33: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_66, 2, True)
        gather_36: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_238, 2, argmax_33)
        iota_17: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        eq_34: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_17, argmax_33);  iota_17 = argmax_33 = None
        full_default_66: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_67: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(eq_34, full_default_66, where_66);  eq_34 = full_default_66 = where_66 = None
        argmax_34: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_67, 2, True);  where_67 = None
        gather_37: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_238, 2, argmax_34);  view_238 = argmax_34 = None
        cat_50: "f32[4096, 1, 2][2, 2, 1]cuda:0" = torch.ops.aten.cat.default([gather_36, gather_37], 2);  gather_36 = gather_37 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:476 in forward, code: .sum(dim=-1)
        sum_10: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(cat_50, [-1]);  cat_50 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:478 in forward, code: group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        isnan_10: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.isnan.default(sum_10)
        full_default_67: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_69: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(isnan_10, full_default_67, sum_10);  isnan_10 = full_default_67 = sum_10 = None
        view_240: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.view.dtype(where_69, torch.int32);  where_69 = None
        lt_10: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_240, 0)
        bitwise_xor_10: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_240, 2147483647)
        where_70: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(lt_10, bitwise_xor_10, view_240);  lt_10 = bitwise_xor_10 = view_240 = None
        argmax_35: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_70, 1, True);  where_70 = None

        # No stacktrace found for following nodes
        expand_default_1: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.expand.default(argmax_35, [4096, 1]);  argmax_35 = None
        iota_default_1: "i64[1][1]cuda:0" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view_default_1: "i64[1, 1][1, 1]cuda:0" = torch.ops.aten.reshape.default(iota_default_1, [1, 1]);  iota_default_1 = None
        eq_tensor_1: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.eq.Tensor(expand_default_1, view_default_1);  expand_default_1 = view_default_1 = None
        scalar_tensor_default_3: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_default_2: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        where_self_1: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(eq_tensor_1, scalar_tensor_default_3, scalar_tensor_default_2);  eq_tensor_1 = scalar_tensor_default_3 = scalar_tensor_default_2 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:480 in forward, code: group_mask.scatter_(1, group_idx, 1)
        convert_element_type_default_1: "f32[4096, 1][1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(where_self_1, torch.float32);  where_self_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:484 in forward, code: .reshape(-1, self.num_experts)
        unsqueeze_71: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_default_1, -1);  convert_element_type_default_1 = None
        expand_44: "f32[4096, 1, 256][1, 1, 0]cuda:0" = torch.ops.aten.expand.default(unsqueeze_71, [-1, 1, 256]);  unsqueeze_71 = None
        view_242: "f32[4096, 256][1, 0]cuda:0" = torch.ops.aten.reshape.default(expand_44, [4096, 256]);  expand_44 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:486 in forward, code: scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        convert_element_type_243: "b8[4096, 256][256, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_242, torch.bool);  view_242 = None
        bitwise_not_14: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_not.default(convert_element_type_243);  convert_element_type_243 = None
        full_default_69: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_72: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_14, full_default_69, add_92);  bitwise_not_14 = full_default_69 = add_92 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        isnan_11: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.isnan.default(where_72)
        full_default_70: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_73: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(isnan_11, full_default_70, where_72);  isnan_11 = full_default_70 = where_72 = None
        view_243: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.view.dtype(where_73, torch.int32);  where_73 = None
        lt_11: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_243, 0)
        bitwise_xor_11: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_243, 2147483647)
        where_74: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(lt_11, bitwise_xor_11, view_243);  lt_11 = bitwise_xor_11 = view_243 = None
        argmax_36: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_74, 1, True)
        eq_37: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_19, argmax_36)
        full_default_71: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_75: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_37, full_default_71, where_74);  eq_37 = full_default_71 = where_74 = None
        argmax_37: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_75, 1, True)
        eq_38: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_19, argmax_37)
        full_default_72: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_76: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_38, full_default_72, where_75);  eq_38 = full_default_72 = where_75 = None
        argmax_38: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_76, 1, True)
        eq_39: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_19, argmax_38)
        full_default_73: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_77: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_39, full_default_73, where_76);  eq_39 = full_default_73 = where_76 = None
        argmax_39: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_77, 1, True)
        eq_40: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_19, argmax_39)
        full_default_74: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_78: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_40, full_default_74, where_77);  eq_40 = full_default_74 = where_77 = None
        argmax_40: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_78, 1, True)
        eq_41: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_19, argmax_40)
        full_default_75: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_79: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_41, full_default_75, where_78);  eq_41 = full_default_75 = where_78 = None
        argmax_41: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_79, 1, True)
        eq_42: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_19, argmax_41)
        full_default_76: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_80: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_42, full_default_76, where_79);  eq_42 = full_default_76 = where_79 = None
        argmax_42: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_80, 1, True)
        eq_43: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_19, argmax_42);  iota_19 = None
        full_default_77: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_81: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_43, full_default_77, where_80);  eq_43 = full_default_77 = where_80 = None
        argmax_43: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_81, 1, True);  where_81 = None
        cat_53: "i64[4096, 8][8, 1]cuda:0" = torch.ops.aten.cat.default([argmax_36, argmax_37, argmax_38, argmax_39, argmax_40, argmax_41, argmax_42, argmax_43], 1);  argmax_36 = argmax_37 = argmax_38 = argmax_39 = argmax_40 = argmax_41 = argmax_42 = argmax_43 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:437 in grouped_mm_experts_forward, code: expert_ids = top_k_index.reshape(-1)  # (S,)
        view_246: "i64[32768][1]cuda:0" = torch.ops.aten.reshape.default(cat_53, [-1])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:440 in grouped_mm_experts_forward, code: expert_ids_g, perm = torch.sort(expert_ids)
        sort_3 = torch.ops.aten.sort.default(view_246);  view_246 = None
        getitem_114: "i64[32768][1]cuda:0" = sort_3[0]
        getitem_115: "i64[32768][1]cuda:0" = sort_3[1];  sort_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:554 in forward, code: hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        view_244: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_177, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:441 in grouped_mm_experts_forward, code: selected_hidden_states_g = hidden_states[perm // num_top_k]
        div_16: "i64[32768][1]cuda:0" = torch.ops.aten.div.Tensor_mode(getitem_115, 8, rounding_mode = 'floor')
        index_13: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(view_244, [div_16]);  view_244 = div_16 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_100: "bf16[256, 6144, 4096][25165824, 1, 6144]cuda:0" = torch.ops.aten.permute.default(arg118_1, [0, 2, 1]);  arg118_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:448 in grouped_mm_experts_forward, code: histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
        convert_element_type_244: "i32[32768][1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_114, torch.int32);  getitem_114 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:449 in grouped_mm_experts_forward, code: tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
        histc_3: "i32[256][1]cuda:0" = torch.ops.aten.histc.default(convert_element_type_244, 256, 0, 255);  convert_element_type_244 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:450 in grouped_mm_experts_forward, code: offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        cumsum_4: "i32[256][1]cuda:0" = torch.ops.aten.cumsum.default(histc_3, 0, dtype = torch.int32);  histc_3 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_6: "bf16[32768, 4096][4096, 1]cuda:0" = torch.ops.aten._grouped_mm.default(index_13, permute_100, cumsum_4);  index_13 = permute_100 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:578 in _default_apply_gate, code: gate, up = gate_up_out.chunk(2, dim=-1)  # (S, intermediate_dim)
        split_3 = torch.ops.aten.split.Tensor(_grouped_mm_6, 2048, -1);  _grouped_mm_6 = None
        getitem_116: "bf16[32768, 2048][4096, 1]cuda:0" = split_3[0]
        getitem_117: "bf16[32768, 2048][4096, 1]cuda:0" = split_3[1];  split_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_245: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_116, torch.float32);  getitem_116 = None
        neg_9: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_245)
        exp_9: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_94: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_17: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_245, add_94);  convert_element_type_245 = add_94 = None
        convert_element_type_246: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_17, torch.bfloat16);  div_17 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:579 in _default_apply_gate, code: return self.act_fn(gate) * up  # (S, intermediate_dim)
        mul_179: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_246, getitem_117);  convert_element_type_246 = getitem_117 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_101: "bf16[256, 2048, 6144][12582912, 1, 2048]cuda:0" = torch.ops.aten.permute.default(arg119_1, [0, 2, 1]);  arg119_1 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_7: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten._grouped_mm.default(mul_179, permute_101, cumsum_4);  mul_179 = permute_101 = cumsum_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:488 in forward, code: topk_weights = scores.gather(1, topk_indices)
        gather_47: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.gather.default(sigmoid_3, 1, cat_53);  sigmoid_3 = cat_53 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:490 in forward, code: denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        sum_11: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather_47, [-1], True)
        add_93: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_11, 1e-20);  sum_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:491 in forward, code: topk_weights /= denominator
        div_15: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(gather_47, add_93);  gather_47 = add_93 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:492 in forward, code: topk_weights = topk_weights * self.routed_scaling_factor
        mul_178: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_15, 2.5);  div_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:436 in grouped_mm_experts_forward, code: sample_weights = top_k_weights.reshape(-1)  # (S,)
        view_245: "f32[32768][1]cuda:0" = torch.ops.aten.reshape.default(mul_178, [-1]);  mul_178 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:442 in grouped_mm_experts_forward, code: sample_weights_g = sample_weights[perm]
        index_14: "f32[32768][1]cuda:0" = torch.ops.aten.index.Tensor(view_245, [getitem_115]);  view_245 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:524 in grouped_mm_experts_forward, code: weighted_out = proj_out * sample_weights_g.unsqueeze(-1)  # (S, hidden_dim)
        unsqueeze_72: "f32[32768, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(index_14, -1);  index_14 = None
        mul_180: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(_grouped_mm_7, unsqueeze_72);  _grouped_mm_7 = unsqueeze_72 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:527 in grouped_mm_experts_forward, code: inv_perm = torch.empty_like(perm)
        empty_10: "i64[32768][1]cuda:0" = torch.ops.aten.empty.memory_format([32768], dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:528 in grouped_mm_experts_forward, code: inv_perm[perm] = torch.arange(perm.size(0), device=device)
        iota_20: "i64[32768][1]cuda:0" = torch.ops.prims.iota.default(32768, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        index_put_3: "i64[32768][1]cuda:0" = torch.ops.aten.index_put.default(empty_10, [getitem_115], iota_20);  empty_10 = getitem_115 = iota_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:529 in grouped_mm_experts_forward, code: weighted_out = weighted_out[inv_perm]  # (S, hidden_dim)
        index_15: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(mul_180, [index_put_3]);  mul_180 = index_put_3 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:535 in grouped_mm_experts_forward, code: final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
        view_247: "f32[4096, 8, 6144][49152, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(index_15, [4096, 8, 6144]);  index_15 = None
        sum_12: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(view_247, [1]);  view_247 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:537 in grouped_mm_experts_forward, code: return final_hidden_states.to(hidden_states.dtype)
        convert_element_type_247: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_12, torch.bfloat16);  sum_12 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:555 in forward, code: hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        view_248: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_247, [1, 4096, 6144]);  convert_element_type_247 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_249: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_177, [4096, 6144])
        permute_102: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg120_1, [1, 0]);  arg120_1 = None
        mm_69: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_249, permute_102);  view_249 = permute_102 = None
        view_250: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_69, [1, 4096, 2048]);  mm_69 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_250: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_250, torch.float32);  view_250 = None
        neg_10: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_250)
        exp_10: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_95: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_18: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_250, add_95);  convert_element_type_250 = add_95 = None
        convert_element_type_251: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_18, torch.bfloat16);  div_18 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_251: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_177, [4096, 6144]);  mul_177 = None
        permute_103: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg121_1, [1, 0]);  arg121_1 = None
        mm_70: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_251, permute_103);  view_251 = permute_103 = None
        view_252: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_70, [1, 4096, 2048]);  mm_70 = None
        mul_181: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_251, view_252);  convert_element_type_251 = view_252 = None
        view_253: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_181, [4096, 2048]);  mul_181 = None
        permute_104: "bf16[2048, 6144][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg122_1, [1, 0]);  arg122_1 = None
        mm_71: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_253, permute_104);  view_253 = permute_104 = None
        view_254: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_71, [1, 4096, 6144]);  mm_71 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:556 in forward, code: hidden_states = hidden_states + self.shared_experts(residuals)
        add_96: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(view_248, view_254);  view_248 = view_254 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_97: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_90, add_96);  add_90 = add_96 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_256: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_97, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_29: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_256, 2)
        mean_28: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_29, [-1], True);  pow_29 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_98: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_28, 1e-05);  mean_28 = None
        rsqrt_32: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        mul_182: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_256, rsqrt_32);  convert_element_type_256 = rsqrt_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_257: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_182, torch.bfloat16);  mul_182 = None
        mul_183: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg123_1, convert_element_type_257);  arg123_1 = convert_element_type_257 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:368 in forward, code: q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        view_255: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_183, [4096, 6144])
        permute_105: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg124_1, [1, 0]);  arg124_1 = None
        mm_72: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_255, permute_105);  view_255 = permute_105 = None
        view_256: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_72, [1, 4096, 2048]);  mm_72 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_260: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_256, torch.float32);  view_256 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_30: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_260, 2)
        mean_29: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_30, [-1], True);  pow_30 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_99: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_29, 1e-06);  mean_29 = None
        rsqrt_33: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        mul_184: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_260, rsqrt_33);  convert_element_type_260 = rsqrt_33 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_261: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_184, torch.bfloat16);  mul_184 = None
        mul_185: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg125_1, convert_element_type_261);  arg125_1 = convert_element_type_261 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:369 in forward, code: q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
        view_257: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_185, [4096, 2048]);  mul_185 = None
        permute_106: "bf16[2048, 16384][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg126_1, [1, 0]);  arg126_1 = None
        mm_73: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.mm.default(view_257, permute_106);  view_257 = permute_106 = None
        view_258: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(mm_73, [1, 4096, 16384]);  mm_73 = None
        view_259: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.reshape.default(view_258, [1, 4096, -1, 256]);  view_258 = None
        permute_107: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = torch.ops.aten.permute.default(view_259, [0, 2, 1, 3]);  view_259 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:370 in forward, code: q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_29 = torch.ops.aten.split_with_sizes.default(permute_107, [192, 64], -1);  permute_107 = None
        getitem_118: "bf16[1, 64, 4096, 192][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_29[0]
        getitem_119: "bf16[1, 64, 4096, 64][67108864, 256, 16384, 1]cuda:0" = split_with_sizes_29[1];  split_with_sizes_29 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:372 in forward, code: compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        view_260: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_183, [4096, 6144]);  mul_183 = None
        permute_108: "bf16[6144, 576][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg127_1, [1, 0]);  arg127_1 = None
        mm_74: "bf16[4096, 576][576, 1]cuda:0" = torch.ops.aten.mm.default(view_260, permute_108);  view_260 = permute_108 = None
        view_261: "bf16[1, 4096, 576][2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(mm_74, [1, 4096, 576]);  mm_74 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:373 in forward, code: kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        split_with_sizes_30 = torch.ops.aten.split_with_sizes.default(view_261, [512, 64], -1);  view_261 = None
        getitem_120: "bf16[1, 4096, 512][2359296, 576, 1]cuda:0" = split_with_sizes_30[0]
        getitem_121: "bf16[1, 4096, 64][2359296, 576, 1]cuda:0" = split_with_sizes_30[1];  split_with_sizes_30 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_266: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_120, torch.float32);  getitem_120 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_31: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_266, 2)
        mean_30: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_31, [-1], True);  pow_31 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_100: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_30, 1e-06);  mean_30 = None
        rsqrt_34: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        mul_186: "f32[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_266, rsqrt_34);  convert_element_type_266 = rsqrt_34 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_267: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_186, torch.bfloat16);  mul_186 = None
        mul_187: "bf16[1, 4096, 512][2097152, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg128_1, convert_element_type_267);  arg128_1 = convert_element_type_267 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:375 in forward, code: k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
        view_262: "bf16[1, 1, 4096, 512][2097152, 2097152, 512, 1]cuda:0" = torch.ops.aten.reshape.default(mul_187, [1, 1, 4096, 512]);  mul_187 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:344 in expand_kv, code: kv_nope = self.kv_b_proj(kv_nope).view(key_shape).transpose(1, 2)
        view_264: "bf16[4096, 512][512, 1]cuda:0" = torch.ops.aten.reshape.default(view_262, [4096, 512]);  view_262 = None
        permute_109: "bf16[512, 28672][1, 512]cuda:0" = torch.ops.aten.permute.default(arg129_1, [1, 0]);  arg129_1 = None
        mm_75: "bf16[4096, 28672][28672, 1]cuda:0" = torch.ops.aten.mm.default(view_264, permute_109);  view_264 = permute_109 = None
        view_265: "bf16[1, 1, 4096, 28672][117440512, 117440512, 28672, 1]cuda:0" = torch.ops.aten.reshape.default(mm_75, [1, 1, 4096, 28672]);  mm_75 = None
        view_266: "bf16[1, 4096, 64, 448][117440512, 28672, 448, 1]cuda:0" = torch.ops.aten.reshape.default(view_265, [1, 4096, -1, 448]);  view_265 = None
        permute_110: "bf16[1, 64, 4096, 448][117440512, 448, 28672, 1]cuda:0" = torch.ops.aten.permute.default(view_266, [0, 2, 1, 3]);  view_266 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:345 in expand_kv, code: k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        split_with_sizes_31 = torch.ops.aten.split_with_sizes.default(permute_110, [192, 256], -1);  permute_110 = None
        getitem_122: "bf16[1, 64, 4096, 192][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_31[0]
        getitem_123: "bf16[1, 64, 4096, 256][117440512, 448, 28672, 1]cuda:0" = split_with_sizes_31[1];  split_with_sizes_31 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_107: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_119, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:141 in apply_rotary_pos_emb_interleave, code: cos = cos[..., : cos.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_105: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_1, 2, 0, 32);  convert_element_type_1 = None
        unsqueeze_73: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_105, 1);  slice_105 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_188: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_107, unsqueeze_73)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:144 in apply_rotary_pos_emb_interleave, code: q1, q2 = q[..., 0::2], q[..., 1::2]
        slice_108: "bf16[1, 64, 4096, 32][67108864, 256, 16384, 2]cuda:0" = torch.ops.aten.slice.Tensor(getitem_119, 3, 1, 9223372036854775807, 2);  getitem_119 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:142 in apply_rotary_pos_emb_interleave, code: sin = sin[..., : sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
        slice_106: "bf16[1, 4096, 32][262144, 64, 1]cuda:0" = torch.ops.aten.slice.Tensor(convert_element_type_2, 2, 0, 32);  convert_element_type_2 = None
        unsqueeze_74: "bf16[1, 1, 4096, 32][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.unsqueeze.default(slice_106, 1);  slice_106 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:147 in apply_rotary_pos_emb_interleave, code: q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        mul_189: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_108, unsqueeze_74)
        sub_28: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_188, mul_189);  mul_188 = mul_189 = None
        mul_190: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_108, unsqueeze_73);  slice_108 = None
        mul_191: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_107, unsqueeze_74);  slice_107 = None
        add_101: "bf16[1, 64, 4096, 32][8388608, 32, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_190, mul_191);  mul_190 = mul_191 = None
        cat_54: "bf16[1, 64, 4096, 64][16777216, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_28, add_101], -1);  sub_28 = add_101 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:385 in forward, code: query_states = torch.cat((q_pass, q_rot), dim=-1)
        cat_56: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.cat.default([getitem_118, cat_54], -1);  getitem_118 = cat_54 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:349 in expand_kv, code: key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        empty_11: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.empty.memory_format([1, 64, 4096, 256], dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:350 in expand_kv, code: key_states[..., : self.qk_nope_head_dim].copy_(k_nope)
        slice_111: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(empty_11, 3, 0, 192)
        copy_14: "bf16[1, 64, 4096, 192][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_111, getitem_122);  slice_111 = getitem_122 = None
        slice_scatter_14: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(empty_11, copy_14, 3, 0, 192);  empty_11 = copy_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        slice_114: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice.Tensor(slice_scatter_14, 3, 192, 9223372036854775807)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:377 in forward, code: k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        view_263: "bf16[1, 1, 4096, 64][2359296, 2359296, 576, 1]cuda:0" = torch.ops.aten.reshape.default(getitem_121, [1, 1, 4096, 64]);  getitem_121 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_109: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_263, 3, 0, 9223372036854775807, 2)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_192: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_109, unsqueeze_73)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:145 in apply_rotary_pos_emb_interleave, code: k1, k2 = k[..., 0::2], k[..., 1::2]
        slice_110: "bf16[1, 1, 4096, 32][2359296, 2359296, 576, 2]cuda:0" = torch.ops.aten.slice.Tensor(view_263, 3, 1, 9223372036854775807, 2);  view_263 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:148 in apply_rotary_pos_emb_interleave, code: k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
        mul_193: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_110, unsqueeze_74)
        sub_29: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_192, mul_193);  mul_192 = mul_193 = None
        mul_194: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_110, unsqueeze_73);  slice_110 = unsqueeze_73 = None
        mul_195: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(slice_109, unsqueeze_74);  slice_109 = unsqueeze_74 = None
        add_102: "bf16[1, 1, 4096, 32][131072, 131072, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_194, mul_195);  mul_194 = mul_195 = None
        cat_55: "bf16[1, 1, 4096, 64][262144, 262144, 64, 1]cuda:0" = torch.ops.aten.cat.default([sub_29, add_102], -1);  sub_29 = add_102 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:346 in expand_kv, code: k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)  # does not affect the underlying storage
        expand_45: "bf16[1, 64, 4096, 64][262144, 0, 64, 1]cuda:0" = torch.ops.aten.expand.default(cat_55, [-1, 64, -1, -1]);  cat_55 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:351 in expand_kv, code: key_states[..., self.qk_nope_head_dim :].copy_(k_rot)
        copy_15: "bf16[1, 64, 4096, 64][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.copy.default(slice_114, expand_45);  slice_114 = expand_45 = None
        slice_scatter_15: "bf16[1, 64, 4096, 256][67108864, 1048576, 256, 1]cuda:0" = torch.ops.aten.slice_scatter.default(slice_scatter_14, copy_15, 3, 192, 9223372036854775807);  slice_scatter_14 = copy_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:407 in forward, code: topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype=torch.bool)
        full_default_78: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.full.default([1, 4096, 4096], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:408 in forward, code: .scatter(-1, topk_indices.long(), False)
        convert_element_type_270: "i64[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type_236, torch.int64);  convert_element_type_236 = None
        scatter_11: "b8[1, 4096, 4096][16777216, 4096, 1]cuda:0" = torch.ops.aten.scatter.value(full_default_78, -1, convert_element_type_270, False);  full_default_78 = convert_element_type_270 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:409 in forward, code: .unsqueeze(1)
        unsqueeze_75: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(scatter_11, 1);  scatter_11 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:413 in forward, code: attention_mask = attention_mask & ~index_mask
        bitwise_not_15: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_not.default(unsqueeze_75);  unsqueeze_75 = None
        bitwise_and_9: "b8[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.bitwise_and.Tensor(expand_1, bitwise_not_15);  expand_1 = bitwise_not_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_80: "bf16[][]cuda:0" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_79: "bf16[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_83: "bf16[1, 1, 4096, 4096][16777216, 16777216, 4096, 1]cuda:0" = torch.ops.aten.where.self(bitwise_and_9, full_default_80, full_default_79);  bitwise_and_9 = full_default_80 = full_default_79 = None
        expand_46: "bf16[1, 64, 4096, 4096][16777216, 0, 4096, 1]cuda:0" = torch.ops.aten.expand.default(where_83, [1, 64, 4096, 4096]);  where_83 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_56, slice_scatter_15, getitem_123, expand_46, False, scale = 0.0625);  cat_56 = slice_scatter_15 = getitem_123 = expand_46 = None
        getitem_124: "bf16[1, 64, 4096, 256][67108864, 256, 16384, 1]cuda:0" = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        iota_23: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_111: "bf16[1, 4096, 64, 256][67108864, 16384, 256, 1]cuda:0" = torch.ops.aten.permute.default(getitem_124, [0, 2, 1, 3]);  getitem_124 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:434 in forward, code: attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        view_268: "bf16[1, 4096, 16384][67108864, 16384, 1]cuda:0" = torch.ops.aten.reshape.default(permute_111, [1, 4096, -1]);  permute_111 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:435 in forward, code: attn_output = self.o_proj(attn_output)
        view_269: "bf16[4096, 16384][16384, 1]cuda:0" = torch.ops.aten.reshape.default(view_268, [4096, 16384]);  view_268 = None
        permute_112: "bf16[16384, 6144][1, 16384]cuda:0" = torch.ops.aten.permute.default(arg130_1, [1, 0]);  arg130_1 = None
        mm_76: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_269, permute_112);  view_269 = permute_112 = None
        view_270: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_76, [1, 4096, 6144]);  mm_76 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:596 in forward, code: hidden_states = residual + hidden_states
        add_103: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_97, view_270);  add_97 = view_270 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_273: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_103, torch.float32)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_32: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_273, 2)
        mean_31: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_32, [-1], True);  pow_32 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_104: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_31, 1e-05);  mean_31 = None
        rsqrt_35: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        mul_196: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_273, rsqrt_35);  convert_element_type_273 = rsqrt_35 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_274: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_196, torch.bfloat16);  mul_196 = None
        mul_197: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg131_1, convert_element_type_274);  arg131_1 = convert_element_type_274 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:469 in forward, code: hidden_states = hidden_states.view(-1, self.hidden_dim)
        view_271: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_197, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:470 in forward, code: router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        convert_element_type_275: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_271, torch.float32);  view_271 = None
        permute_113: "f32[6144, 256][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg132_1, [1, 0]);  arg132_1 = None
        mm_77: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.mm.default(convert_element_type_275, permute_113);  convert_element_type_275 = permute_113 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:471 in forward, code: scores = router_logits.sigmoid()
        sigmoid_4: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.sigmoid.default(mm_77);  mm_77 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:472 in forward, code: scores_for_choice = scores + self.e_score_correction_bias
        add_105: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.add.Tensor(sigmoid_4, arg133_1);  arg133_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:474 in forward, code: scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
        view_272: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.reshape.default(add_105, [-1, 1, 256])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:475 in forward, code: .topk(2, dim=-1)[0]
        isnan_12: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.isnan.default(view_272)
        full_default_81: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_84: "f32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(isnan_12, full_default_81, view_272);  isnan_12 = full_default_81 = None
        view_273: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.view.dtype(where_84, torch.int32);  where_84 = None
        lt_12: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_273, 0)
        bitwise_xor_12: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_273, 2147483647)
        where_85: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(lt_12, bitwise_xor_12, view_273);  lt_12 = bitwise_xor_12 = view_273 = None
        argmax_44: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_85, 2, True)
        gather_48: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_272, 2, argmax_44)
        iota_21: "i64[256][1]cuda:0" = torch.ops.prims.iota.default(256, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        eq_45: "b8[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_21, argmax_44);  iota_21 = argmax_44 = None
        full_default_82: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_86: "i32[4096, 1, 256][256, 256, 1]cuda:0" = torch.ops.aten.where.self(eq_45, full_default_82, where_85);  eq_45 = full_default_82 = where_85 = None
        argmax_45: "i64[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.argmax.default(where_86, 2, True);  where_86 = None
        gather_49: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.gather.default(view_272, 2, argmax_45);  view_272 = argmax_45 = None
        cat_57: "f32[4096, 1, 2][2, 2, 1]cuda:0" = torch.ops.aten.cat.default([gather_48, gather_49], 2);  gather_48 = gather_49 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:476 in forward, code: .sum(dim=-1)
        sum_13: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(cat_57, [-1]);  cat_57 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:478 in forward, code: group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        isnan_13: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.isnan.default(sum_13)
        full_default_83: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_88: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(isnan_13, full_default_83, sum_13);  isnan_13 = full_default_83 = sum_13 = None
        view_274: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.view.dtype(where_88, torch.int32);  where_88 = None
        lt_13: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_274, 0)
        bitwise_xor_13: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_274, 2147483647)
        where_89: "i32[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(lt_13, bitwise_xor_13, view_274);  lt_13 = bitwise_xor_13 = view_274 = None
        argmax_46: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_89, 1, True);  where_89 = None

        # No stacktrace found for following nodes
        expand_default: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.expand.default(argmax_46, [4096, 1]);  argmax_46 = None
        iota_default: "i64[1][1]cuda:0" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view_default: "i64[1, 1][1, 1]cuda:0" = torch.ops.aten.reshape.default(iota_default, [1, 1]);  iota_default = None
        eq_tensor: "b8[4096, 1][1, 1]cuda:0" = torch.ops.aten.eq.Tensor(expand_default, view_default);  expand_default = view_default = None
        scalar_tensor_default_1: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_default: "i64[][]cuda:0" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0))
        where_self: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.where.self(eq_tensor, scalar_tensor_default_1, scalar_tensor_default);  eq_tensor = scalar_tensor_default_1 = scalar_tensor_default = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:480 in forward, code: group_mask.scatter_(1, group_idx, 1)
        convert_element_type_default: "f32[4096, 1][1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(where_self, torch.float32);  where_self = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:484 in forward, code: .reshape(-1, self.num_experts)
        unsqueeze_79: "f32[4096, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(convert_element_type_default, -1);  convert_element_type_default = None
        expand_49: "f32[4096, 1, 256][1, 1, 0]cuda:0" = torch.ops.aten.expand.default(unsqueeze_79, [-1, 1, 256]);  unsqueeze_79 = None
        view_276: "f32[4096, 256][1, 0]cuda:0" = torch.ops.aten.reshape.default(expand_49, [4096, 256]);  expand_49 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:486 in forward, code: scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        convert_element_type_276: "b8[4096, 256][256, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_276, torch.bool);  view_276 = None
        bitwise_not_16: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_not.default(convert_element_type_276);  convert_element_type_276 = None
        full_default_85: "f32[][]cuda:0" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_91: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(bitwise_not_16, full_default_85, add_105);  bitwise_not_16 = full_default_85 = add_105 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:487 in forward, code: topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        isnan_14: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.isnan.default(where_91)
        full_default_86: "f32[][]cuda:0" = torch.ops.aten.full.default([], nan, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_92: "f32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(isnan_14, full_default_86, where_91);  isnan_14 = full_default_86 = where_91 = None
        view_277: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.view.dtype(where_92, torch.int32);  where_92 = None
        lt_14: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.lt.Scalar(view_277, 0)
        bitwise_xor_14: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.bitwise_xor.Scalar(view_277, 2147483647)
        where_93: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(lt_14, bitwise_xor_14, view_277);  lt_14 = bitwise_xor_14 = view_277 = None
        argmax_47: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_93, 1, True)
        eq_48: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_23, argmax_47)
        full_default_87: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_94: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_48, full_default_87, where_93);  eq_48 = full_default_87 = where_93 = None
        argmax_48: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_94, 1, True)
        eq_49: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_23, argmax_48)
        full_default_88: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_95: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_49, full_default_88, where_94);  eq_49 = full_default_88 = where_94 = None
        argmax_49: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_95, 1, True)
        eq_50: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_23, argmax_49)
        full_default_89: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_96: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_50, full_default_89, where_95);  eq_50 = full_default_89 = where_95 = None
        argmax_50: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_96, 1, True)
        eq_51: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_23, argmax_50)
        full_default_90: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_97: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_51, full_default_90, where_96);  eq_51 = full_default_90 = where_96 = None
        argmax_51: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_97, 1, True)
        eq_52: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_23, argmax_51)
        full_default_91: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_98: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_52, full_default_91, where_97);  eq_52 = full_default_91 = where_97 = None
        argmax_52: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_98, 1, True)
        eq_53: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_23, argmax_52)
        full_default_92: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_99: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_53, full_default_92, where_98);  eq_53 = full_default_92 = where_98 = None
        argmax_53: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_99, 1, True)
        eq_54: "b8[4096, 256][256, 1]cuda:0" = torch.ops.aten.eq.Tensor(iota_23, argmax_53);  iota_23 = None
        full_default_93: "i32[][]cuda:0" = torch.ops.aten.full.default([], -2147483648, dtype = torch.int32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_100: "i32[4096, 256][256, 1]cuda:0" = torch.ops.aten.where.self(eq_54, full_default_93, where_99);  eq_54 = full_default_93 = where_99 = None
        argmax_54: "i64[4096, 1][1, 1]cuda:0" = torch.ops.aten.argmax.default(where_100, 1, True);  where_100 = None
        cat_60: "i64[4096, 8][8, 1]cuda:0" = torch.ops.aten.cat.default([argmax_47, argmax_48, argmax_49, argmax_50, argmax_51, argmax_52, argmax_53, argmax_54], 1);  argmax_47 = argmax_48 = argmax_49 = argmax_50 = argmax_51 = argmax_52 = argmax_53 = argmax_54 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:437 in grouped_mm_experts_forward, code: expert_ids = top_k_index.reshape(-1)  # (S,)
        view_280: "i64[32768][1]cuda:0" = torch.ops.aten.reshape.default(cat_60, [-1])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:440 in grouped_mm_experts_forward, code: expert_ids_g, perm = torch.sort(expert_ids)
        sort_4 = torch.ops.aten.sort.default(view_280);  view_280 = None
        getitem_128: "i64[32768][1]cuda:0" = sort_4[0]
        getitem_129: "i64[32768][1]cuda:0" = sort_4[1];  sort_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:554 in forward, code: hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        view_278: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_197, [-1, 6144])

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:441 in grouped_mm_experts_forward, code: selected_hidden_states_g = hidden_states[perm // num_top_k]
        div_20: "i64[32768][1]cuda:0" = torch.ops.aten.div.Tensor_mode(getitem_129, 8, rounding_mode = 'floor')
        index_16: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(view_278, [div_20]);  view_278 = div_20 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_114: "bf16[256, 6144, 4096][25165824, 1, 6144]cuda:0" = torch.ops.aten.permute.default(arg134_1, [0, 2, 1]);  arg134_1 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:448 in grouped_mm_experts_forward, code: histc_input = expert_ids_g.float() if device.type in ("cpu", "mps") else expert_ids_g.int()
        convert_element_type_277: "i32[32768][1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_128, torch.int32);  getitem_128 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:449 in grouped_mm_experts_forward, code: tokens_per_expert = torch.histc(histc_input, bins=self.num_experts, min=0, max=self.num_experts - 1)
        histc_4: "i32[256][1]cuda:0" = torch.ops.aten.histc.default(convert_element_type_277, 256, 0, 255);  convert_element_type_277 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:450 in grouped_mm_experts_forward, code: offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
        cumsum_5: "i32[256][1]cuda:0" = torch.ops.aten.cumsum.default(histc_4, 0, dtype = torch.int32);  histc_4 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_8: "bf16[32768, 4096][4096, 1]cuda:0" = torch.ops.aten._grouped_mm.default(index_16, permute_114, cumsum_5);  index_16 = permute_114 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:578 in _default_apply_gate, code: gate, up = gate_up_out.chunk(2, dim=-1)  # (S, intermediate_dim)
        split_4 = torch.ops.aten.split.Tensor(_grouped_mm_8, 2048, -1);  _grouped_mm_8 = None
        getitem_130: "bf16[32768, 2048][4096, 1]cuda:0" = split_4[0]
        getitem_131: "bf16[32768, 2048][4096, 1]cuda:0" = split_4[1];  split_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_278: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_130, torch.float32);  getitem_130 = None
        neg_11: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_278)
        exp_11: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_107: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_21: "f32[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_278, add_107);  convert_element_type_278 = add_107 = None
        convert_element_type_279: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_21, torch.bfloat16);  div_21 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:579 in _default_apply_gate, code: return self.act_fn(gate) * up  # (S, intermediate_dim)
        mul_199: "bf16[32768, 2048][2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_279, getitem_131);  convert_element_type_279 = getitem_131 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:415 in _grouped_linear, code: out = _grouped_mm(input, weight.transpose(-2, -1), offs=offs)
        permute_115: "bf16[256, 2048, 6144][12582912, 1, 2048]cuda:0" = torch.ops.aten.permute.default(arg135_1, [0, 2, 1]);  arg135_1 = None

        # File: /workspaces/pytorch-devcontainers/pytorch/torch/nn/functional.py:7303 in grouped_mm, code: return torch._grouped_mm(mat_a, mat_b, offs=offs, bias=bias, out_dtype=out_dtype)
        _grouped_mm_9: "bf16[32768, 6144][6144, 1]cuda:0" = torch.ops.aten._grouped_mm.default(mul_199, permute_115, cumsum_5);  mul_199 = permute_115 = cumsum_5 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:488 in forward, code: topk_weights = scores.gather(1, topk_indices)
        gather_59: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.gather.default(sigmoid_4, 1, cat_60);  sigmoid_4 = cat_60 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:490 in forward, code: denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        sum_14: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(gather_59, [-1], True)
        add_106: "f32[4096, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(sum_14, 1e-20);  sum_14 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:491 in forward, code: topk_weights /= denominator
        div_19: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.div.Tensor(gather_59, add_106);  gather_59 = add_106 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:492 in forward, code: topk_weights = topk_weights * self.routed_scaling_factor
        mul_198: "f32[4096, 8][8, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_19, 2.5);  div_19 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:436 in grouped_mm_experts_forward, code: sample_weights = top_k_weights.reshape(-1)  # (S,)
        view_279: "f32[32768][1]cuda:0" = torch.ops.aten.reshape.default(mul_198, [-1]);  mul_198 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:442 in grouped_mm_experts_forward, code: sample_weights_g = sample_weights[perm]
        index_17: "f32[32768][1]cuda:0" = torch.ops.aten.index.Tensor(view_279, [getitem_129]);  view_279 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:524 in grouped_mm_experts_forward, code: weighted_out = proj_out * sample_weights_g.unsqueeze(-1)  # (S, hidden_dim)
        unsqueeze_80: "f32[32768, 1][1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(index_17, -1);  index_17 = None
        mul_200: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(_grouped_mm_9, unsqueeze_80);  _grouped_mm_9 = unsqueeze_80 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:527 in grouped_mm_experts_forward, code: inv_perm = torch.empty_like(perm)
        empty_12: "i64[32768][1]cuda:0" = torch.ops.aten.empty.memory_format([32768], dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:528 in grouped_mm_experts_forward, code: inv_perm[perm] = torch.arange(perm.size(0), device=device)
        iota_24: "i64[32768][1]cuda:0" = torch.ops.prims.iota.default(32768, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        index_put_4: "i64[32768][1]cuda:0" = torch.ops.aten.index_put.default(empty_12, [getitem_129], iota_24);  empty_12 = getitem_129 = iota_24 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:529 in grouped_mm_experts_forward, code: weighted_out = weighted_out[inv_perm]  # (S, hidden_dim)
        index_18: "f32[32768, 6144][6144, 1]cuda:0" = torch.ops.aten.index.Tensor(mul_200, [index_put_4]);  mul_200 = index_put_4 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:535 in grouped_mm_experts_forward, code: final_hidden_states = weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)
        view_281: "f32[4096, 8, 6144][49152, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(index_18, [4096, 8, 6144]);  index_18 = None
        sum_15: "f32[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(view_281, [1]);  view_281 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/integrations/moe.py:537 in grouped_mm_experts_forward, code: return final_hidden_states.to(hidden_states.dtype)
        convert_element_type_280: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_15, torch.bfloat16);  sum_15 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:555 in forward, code: hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        view_282: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_280, [1, 4096, 6144]);  convert_element_type_280 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_283: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_197, [4096, 6144])
        permute_116: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg136_1, [1, 0]);  arg136_1 = None
        mm_78: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_283, permute_116);  view_283 = permute_116 = None
        view_284: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_78, [1, 4096, 2048]);  mm_78 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        convert_element_type_283: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_284, torch.float32);  view_284 = None
        neg_12: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_283)
        exp_12: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_108: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_22: "f32[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_283, add_108);  convert_element_type_283 = add_108 = None
        convert_element_type_284: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(div_22, torch.bfloat16);  div_22 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:451 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_285: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.reshape.default(mul_197, [4096, 6144]);  mul_197 = None
        permute_117: "bf16[6144, 2048][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg137_1, [1, 0]);  arg137_1 = None
        mm_79: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.mm.default(view_285, permute_117);  view_285 = permute_117 = None
        view_286: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.reshape.default(mm_79, [1, 4096, 2048]);  mm_79 = None
        mul_201: "bf16[1, 4096, 2048][8388608, 2048, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_284, view_286);  convert_element_type_284 = view_286 = None
        view_287: "bf16[4096, 2048][2048, 1]cuda:0" = torch.ops.aten.reshape.default(mul_201, [4096, 2048]);  mul_201 = None
        permute_118: "bf16[2048, 6144][1, 2048]cuda:0" = torch.ops.aten.permute.default(arg138_1, [1, 0]);  arg138_1 = None
        mm_80: "bf16[4096, 6144][6144, 1]cuda:0" = torch.ops.aten.mm.default(view_287, permute_118);  view_287 = permute_118 = None
        view_288: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.reshape.default(mm_80, [1, 4096, 6144]);  mm_80 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:556 in forward, code: hidden_states = hidden_states + self.shared_experts(residuals)
        add_109: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(view_282, view_288);  view_282 = view_288 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:601 in forward, code: hidden_states = residual + hidden_states
        add_110: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.add.Tensor(add_103, add_109);  add_103 = add_109 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:58 in forward, code: hidden_states = hidden_states.to(torch.float32)
        convert_element_type_289: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_110, torch.float32);  add_110 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:59 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_33: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_289, 2)
        mean_32: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_33, [-1], True);  pow_33 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:60 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_111: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean_32, 1e-05);  mean_32 = None
        rsqrt_36: "f32[1, 4096, 1][4096, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        mul_202: "f32[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_289, rsqrt_36);  convert_element_type_289 = rsqrt_36 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:61 in forward, code: return self.weight * hidden_states.to(input_dtype)
        convert_element_type_290: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_202, torch.bfloat16);  mul_202 = None
        mul_203: "bf16[1, 4096, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.mul.Tensor(arg139_1, convert_element_type_290);  arg139_1 = convert_element_type_290 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/modeling_utils.py:5198 in slice_logits_to_keep, code: return hidden_states[:, logits_to_keep, :]
        slice_116: "bf16[1, 1, 6144][25165824, 6144, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_203, 1, -1, 9223372036854775807);  mul_203 = None

        # File: /workspaces/pytorch-devcontainers/transformers/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py:777 in forward, code: logits = self.lm_head(hidden_states)
        view_289: "bf16[1, 6144][25165824, 1]cuda:0" = torch.ops.aten.reshape.default(slice_116, [1, 6144]);  slice_116 = None
        permute_119: "bf16[6144, 154880][1, 6144]cuda:0" = torch.ops.aten.permute.default(arg140_1, [1, 0]);  arg140_1 = None
        mm_81: "bf16[1, 154880][154880, 1]cuda:0" = torch.ops.aten.mm.default(view_289, permute_119);  view_289 = permute_119 = None
        view_290: "bf16[1, 1, 154880][154880, 154880, 1]cuda:0" = torch.ops.aten.reshape.default(mm_81, [1, 1, 154880]);  mm_81 = None
        return (view_290,)
