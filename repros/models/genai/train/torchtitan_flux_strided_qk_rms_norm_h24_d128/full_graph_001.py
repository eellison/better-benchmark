class GraphModule(torch.nn.Module):
    def forward(self, primals_2: "bf16[128][1]cuda:0", primals_3: "bf16[128][1]cuda:0", getitem: "bf16[2, 1536, 24, 128][14155776, 9216, 128, 1]cuda:0", getitem_1: "bf16[2, 1536, 24, 128][14155776, 9216, 128, 1]cuda:0", rsqrt: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0", rsqrt_1: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0", tangents_1: "bf16[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0", tangents_2: "bf16[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0", tangents_3: "bf16[2, 1536, 24, 128][14155776, 9216, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_4: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_2, torch.float32);  tangents_2 = None
        convert_element_type_6: "f32[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        mul_4: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, convert_element_type_6);  convert_element_type_6 = None
        convert_element_type_2: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem_1, torch.float32);  getitem_1 = None
        mul_5: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, rsqrt_1);  convert_element_type_2 = None
        mul_6: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_5, mul_4)
        sum_1: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_6, [3], True);  mul_6 = None
        div: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_5, 128)
        mul_7: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_4, mul_7);  mul_4 = mul_7 = None
        mul_8: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub, rsqrt_1);  sub = rsqrt_1 = None
        mul_9: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, mul_5);  convert_element_type_4 = mul_5 = None
        sum_2: "f32[128][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_9, [0, 1, 2]);  mul_9 = None
        convert_element_type_7: "bf16[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_8, torch.bfloat16);  mul_8 = None
        convert_element_type_8: "bf16[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        convert_element_type_9: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        convert_element_type_11: "f32[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32);  primals_2 = None
        mul_10: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_9, convert_element_type_11);  convert_element_type_11 = None
        convert_element_type: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(getitem, torch.float32);  getitem = None
        mul_11: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_12: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_11, mul_10)
        sum_3: "f32[2, 1536, 24, 1][36864, 24, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_12, [3], True);  mul_12 = None
        div_1: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_11, 128)
        mul_13: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_1, sum_3);  div_1 = sum_3 = None
        sub_1: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_10, mul_13);  mul_10 = mul_13 = None
        mul_14: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = rsqrt = None
        mul_15: "f32[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_9, mul_11);  convert_element_type_9 = mul_11 = None
        sum_4: "f32[128][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_15, [0, 1, 2]);  mul_15 = None
        convert_element_type_12: "bf16[2, 1536, 24, 128][4718592, 3072, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_14, torch.bfloat16);  mul_14 = None
        convert_element_type_13: "bf16[128][1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_4, torch.bfloat16);  sum_4 = None
        cat: "bf16[2, 1536, 72, 128][14155776, 9216, 128, 1]cuda:0" = torch.ops.aten.cat.default([convert_element_type_12, convert_element_type_7, tangents_3], 2);  convert_element_type_12 = convert_element_type_7 = tangents_3 = None
        view_1: "bf16[2, 1536, 3, 24, 128][14155776, 9216, 3072, 128, 1]cuda:0" = torch.ops.aten.reshape.default(cat, [2, 1536, 3, 24, 128]);  cat = None
        view_2: "bf16[2, 1536, 9216][14155776, 9216, 1]cuda:0" = torch.ops.aten.reshape.default(view_1, [2, 1536, 9216]);  view_1 = None
        return (view_2, convert_element_type_13, convert_element_type_8)
