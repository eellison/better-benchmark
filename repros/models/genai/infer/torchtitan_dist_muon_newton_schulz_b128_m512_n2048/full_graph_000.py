class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "f32[128, 512, 2048][1048576, 2048, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg0_1, torch.bfloat16);  arg0_1 = None
        convert_element_type_1: "f32[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.prims.convert_element_type.default(convert_element_type, torch.float32)
        pow_1: "f32[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_1, 2);  convert_element_type_1 = None
        sum_1: "f32[128, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(pow_1, [1, 2], True);  pow_1 = None
        pow_2: "f32[128, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(sum_1, 0.5);  sum_1 = None
        convert_element_type_2: "bf16[128, 1, 1][1, 1, 1]cuda:0" = torch.ops.prims.convert_element_type.default(pow_2, torch.bfloat16);  pow_2 = None
        clamp_min: "bf16[128, 1, 1][1, 1, 1]cuda:0" = torch.ops.aten.clamp_min.default(convert_element_type_2, 1e-07);  convert_element_type_2 = None
        div: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type, clamp_min);  convert_element_type = clamp_min = None
        expand_4: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.expand.default(div, [128, 512, 2048])
        permute_3: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.permute.default(div, [0, 2, 1])
        expand_5: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.expand.default(permute_3, [128, 2048, 512]);  permute_3 = None
        bmm: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.bmm.default(expand_4, expand_5);  expand_4 = expand_5 = None
        baddbmm: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.baddbmm.default(bmm, bmm, bmm, beta = -4.775, alpha = 2.0315);  bmm = None
        baddbmm_1: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.baddbmm.default(div, baddbmm, div, beta = 3.4445);  div = baddbmm = None
        expand_6: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.expand.default(baddbmm_1, [128, 512, 2048])
        permute_4: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.permute.default(baddbmm_1, [0, 2, 1])
        expand_7: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.expand.default(permute_4, [128, 2048, 512]);  permute_4 = None
        bmm_1: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.bmm.default(expand_6, expand_7);  expand_6 = expand_7 = None
        baddbmm_2: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.baddbmm.default(bmm_1, bmm_1, bmm_1, beta = -4.775, alpha = 2.0315);  bmm_1 = None
        baddbmm_3: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.baddbmm.default(baddbmm_1, baddbmm_2, baddbmm_1, beta = 3.4445);  baddbmm_1 = baddbmm_2 = None
        expand_8: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.expand.default(baddbmm_3, [128, 512, 2048])
        permute_5: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.permute.default(baddbmm_3, [0, 2, 1])
        expand_9: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.expand.default(permute_5, [128, 2048, 512]);  permute_5 = None
        bmm_2: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.bmm.default(expand_8, expand_9);  expand_8 = expand_9 = None
        baddbmm_4: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.baddbmm.default(bmm_2, bmm_2, bmm_2, beta = -4.775, alpha = 2.0315);  bmm_2 = None
        baddbmm_5: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.baddbmm.default(baddbmm_3, baddbmm_4, baddbmm_3, beta = 3.4445);  baddbmm_3 = baddbmm_4 = None
        expand_10: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.expand.default(baddbmm_5, [128, 512, 2048])
        permute_6: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.permute.default(baddbmm_5, [0, 2, 1])
        expand_11: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.expand.default(permute_6, [128, 2048, 512]);  permute_6 = None
        bmm_3: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.bmm.default(expand_10, expand_11);  expand_10 = expand_11 = None
        baddbmm_6: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.baddbmm.default(bmm_3, bmm_3, bmm_3, beta = -4.775, alpha = 2.0315);  bmm_3 = None
        baddbmm_7: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.baddbmm.default(baddbmm_5, baddbmm_6, baddbmm_5, beta = 3.4445);  baddbmm_5 = baddbmm_6 = None
        expand_12: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.expand.default(baddbmm_7, [128, 512, 2048])
        permute_7: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.permute.default(baddbmm_7, [0, 2, 1])
        expand_13: "bf16[128, 2048, 512][1048576, 1, 2048]cuda:0" = torch.ops.aten.expand.default(permute_7, [128, 2048, 512]);  permute_7 = None
        bmm_4: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.bmm.default(expand_12, expand_13);  expand_12 = expand_13 = None
        baddbmm_8: "bf16[128, 512, 512][262144, 512, 1]cuda:0" = torch.ops.aten.baddbmm.default(bmm_4, bmm_4, bmm_4, beta = -4.775, alpha = 2.0315);  bmm_4 = None
        baddbmm_9: "bf16[128, 512, 2048][1048576, 2048, 1]cuda:0" = torch.ops.aten.baddbmm.default(baddbmm_7, baddbmm_8, baddbmm_7, beta = 3.4445);  baddbmm_7 = baddbmm_8 = None
        return (baddbmm_9,)
