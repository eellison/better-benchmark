class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[128][1]cuda:0", primals_3: "bf16[128][1]cuda:0", primals_4: "f32[16384, 1, 256][256, 256, 1]cuda:0", view_1: "bf16[16384, 32, 128][4096, 128, 1]cuda:0", clone_1: "bf16[16384, 4, 128][512, 128, 1]cuda:0", rsqrt: "f32[16384, 32, 1][32, 1, 1]cuda:0", rsqrt_1: "f32[16384, 4, 1][4, 1, 1]cuda:0", tangents_1: "bf16[16384, 32, 128][4096, 128, 1]cuda:0", tangents_2: "bf16[16384, 4, 128][512, 128, 1]cuda:0", tangents_3: "bf16[16384, 4, 128][512, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_10: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_2, torch.float32);  tangents_2 = None
        convert_element_type_11: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        split = torch.ops.aten.split.Tensor(primals_4, 128, -1);  primals_4 = None
        getitem_4: "f32[16384, 1, 128][256, 256, 1]cuda:0" = split[1]
        getitem_3: "f32[16384, 1, 128][256, 256, 1]cuda:0" = split[0];  split = None
        mul_8: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_10, getitem_4)
        slice_1: "f32[16384, 4, 64][512, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_8, 2, 0, 64)
        slice_2: "f32[16384, 4, 64][512, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_8, 2, 64, 128);  mul_8 = None
        neg_2: "f32[16384, 4, 64][256, 64, 1]cuda:0" = torch.ops.aten.neg.default(slice_1);  slice_1 = None
        cat_2: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.cat.default([slice_2, neg_2], 2);  slice_2 = neg_2 = None
        convert_element_type_12: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_2, torch.bfloat16);  cat_2 = None
        mul_9: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_10, getitem_3);  convert_element_type_10 = None
        convert_element_type_13: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_9, torch.bfloat16);  mul_9 = None
        add_4: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_12, convert_element_type_13);  convert_element_type_12 = convert_element_type_13 = None
        mul_10: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_11, getitem_4);  getitem_4 = None
        slice_3: "f32[16384, 32, 64][4096, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_10, 2, 0, 64)
        slice_4: "f32[16384, 32, 64][4096, 128, 1]cuda:0" = torch.ops.aten.slice.Tensor(mul_10, 2, 64, 128);  mul_10 = None
        neg_3: "f32[16384, 32, 64][2048, 64, 1]cuda:0" = torch.ops.aten.neg.default(slice_3);  slice_3 = None
        cat_3: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.cat.default([slice_4, neg_3], 2);  slice_4 = neg_3 = None
        convert_element_type_14: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(cat_3, torch.bfloat16);  cat_3 = None
        mul_11: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_11, getitem_3);  convert_element_type_11 = getitem_3 = None
        convert_element_type_15: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_11, torch.bfloat16);  mul_11 = None
        add_5: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_14, convert_element_type_15);  convert_element_type_14 = convert_element_type_15 = None
        convert_element_type_16: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_4, torch.float32);  add_4 = None
        convert_element_type_18: "f32[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        mul_12: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_16, convert_element_type_18);  convert_element_type_18 = None
        convert_element_type_2: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(clone_1, torch.float32);  clone_1 = None
        mul_13: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, rsqrt_1);  convert_element_type_2 = None
        mul_14: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_13, mul_12)
        sum_1: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_14, [2], True);  mul_14 = None
        div: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_13, 128)
        mul_15: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_12, mul_15);  mul_12 = mul_15 = None
        mul_16: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub, rsqrt_1);  sub = rsqrt_1 = None
        mul_17: "f32[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_16, mul_13);  convert_element_type_16 = mul_13 = None
        sum_2: "f32[128][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_17, [0, 1]);  mul_17 = None
        convert_element_type_19: "bf16[16384, 4, 128][512, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_16, torch.bfloat16);  mul_16 = None
        convert_element_type_20: "bf16[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        convert_element_type_21: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_5, torch.float32);  add_5 = None
        convert_element_type_23: "f32[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        mul_18: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_21, convert_element_type_23);  convert_element_type_23 = None
        convert_element_type: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        mul_19: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_20: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_19, mul_18)
        sum_3: "f32[16384, 32, 1][32, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_20, [2], True);  mul_20 = None
        div_1: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_19, 128)
        mul_21: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_1, sum_3);  div_1 = sum_3 = None
        sub_1: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_18, mul_21);  mul_18 = mul_21 = None
        mul_22: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = rsqrt = None
        mul_23: "f32[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_21, mul_19);  convert_element_type_21 = mul_19 = None
        sum_4: "f32[128][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_23, [0, 1]);  mul_23 = None
        convert_element_type_24: "bf16[16384, 32, 128][4096, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_22, torch.bfloat16);  mul_22 = None
        convert_element_type_25: "bf16[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_4, torch.bfloat16);  sum_4 = None
        view_4: "bf16[16384, 4, 1, 128][512, 128, 128, 1]cuda:0" = torch.ops.aten.reshape.default(tangents_3, [16384, 4, 1, 128]);  tangents_3 = None
        view_5: "bf16[16384, 4, 1, 128][512, 128, 128, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_19, [16384, 4, 1, 128]);  convert_element_type_19 = None
        view_6: "bf16[16384, 4, 8, 128][4096, 1024, 128, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_24, [16384, 4, 8, 128]);  convert_element_type_24 = None
        cat_4: "bf16[16384, 4, 10, 128][5120, 1280, 128, 1]cuda:0" = torch.ops.aten.cat.default([view_6, view_5, view_4], 2);  view_6 = view_5 = view_4 = None
        view_7: "bf16[16384, 5120][5120, 1]cuda:0" = torch.ops.aten.reshape.default(cat_4, [16384, 5120]);  cat_4 = None
        return (convert_element_type_25, view_7, convert_element_type_20, None)
