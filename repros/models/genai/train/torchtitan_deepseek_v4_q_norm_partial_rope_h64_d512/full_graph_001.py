class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 64, 512][32768, 512, 1]cuda:0", primals_2: "f32[16384, 1, 32][32, 32, 1]cuda:0", primals_3: "f32[16384, 1, 32][32, 32, 1]cuda:0", rsqrt: "bf16[16384, 64, 1][64, 1, 1]cuda:0", tangents_1: "bf16[16384, 64, 512][32768, 512, 1]cuda:0"):
        # No stacktrace found for following nodes
        slice_1: "bf16[16384, 64, 448][32768, 512, 1]cuda:0" = torch.ops.aten.slice.Tensor(tangents_1, 2, 0, 448)
        slice_2: "bf16[16384, 64, 64][32768, 512, 1]cuda:0" = torch.ops.aten.slice.Tensor(tangents_1, 2, 448, 512);  tangents_1 = None
        convert_element_type_2: "f32[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(slice_2, torch.float32);  slice_2 = None
        view_2: "f32[16384, 64, 32, 2][4096, 64, 2, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_2, [16384, 64, 32, 2]);  convert_element_type_2 = None
        select: "f32[16384, 64, 32][4096, 64, 2]cuda:0" = torch.ops.aten.select.int(view_2, -1, 0)
        select_1: "f32[16384, 64, 32][4096, 64, 2]cuda:0" = torch.ops.aten.select.int(view_2, -1, 1);  view_2 = None
        mul_5: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_1, primals_2)
        mul_6: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select_1, primals_3);  select_1 = None
        neg: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.neg.default(select)
        mul_7: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(neg, primals_3);  neg = primals_3 = None
        add_2: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_5, mul_7);  mul_5 = mul_7 = None
        mul_8: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.mul.Tensor(select, primals_2);  select = primals_2 = None
        add_3: "f32[16384, 64, 32][2048, 32, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_6, mul_8);  mul_6 = mul_8 = None
        unsqueeze_2: "f32[16384, 64, 32, 1][2048, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_3, 3);  add_3 = None
        unsqueeze_3: "f32[16384, 64, 32, 1][2048, 32, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(add_2, 3);  add_2 = None
        cat_2: "f32[16384, 64, 32, 2][4096, 64, 2, 1]cuda:0" = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], -1);  unsqueeze_2 = unsqueeze_3 = None
        view_3: "f32[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.aten.reshape.default(cat_2, [16384, 64, 64]);  cat_2 = None
        convert_element_type_3: "bf16[16384, 64, 64][4096, 64, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_3, torch.bfloat16);  view_3 = None
        cat_3: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.cat.default([slice_1, convert_element_type_3], 2);  slice_1 = convert_element_type_3 = None
        mul_9: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(cat_3, primals_1)
        mul_10: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(cat_3, rsqrt);  cat_3 = None
        sum_1: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_9, [2], True);  mul_9 = None
        mul_11: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.mul.Scalar(sum_1, -0.5);  sum_1 = None
        pow_2: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(rsqrt, 3);  rsqrt = None
        mul_12: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_11, pow_2);  mul_11 = pow_2 = None
        div: "bf16[16384, 64, 1][64, 1, 1]cuda:0" = torch.ops.aten.div.Scalar(mul_12, 512);  mul_12 = None
        expand: "bf16[16384, 64, 512][64, 1, 0]cuda:0" = torch.ops.aten.expand.default(div, [16384, 64, 512]);  div = None
        pow_3: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(primals_1, 1.0);  primals_1 = None
        mul_13: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.mul.Scalar(pow_3, 2.0);  pow_3 = None
        mul_14: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, mul_13);  expand = mul_13 = None
        add_4: "bf16[16384, 64, 512][32768, 512, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_10, mul_14);  mul_10 = mul_14 = None
        return (add_4, None, None)
