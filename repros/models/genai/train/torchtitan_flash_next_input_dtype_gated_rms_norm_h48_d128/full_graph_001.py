class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0", primals_2: "bf16[128][1]cuda:0", primals_3: "bf16[16384, 48, 128][6144, 128, 1]cuda:0", rsqrt: "f32[16384, 48, 1][48, 1, 1]cuda:0", tangents_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_4: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        convert_element_type: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        mul: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        convert_element_type_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul, torch.bfloat16)
        mul_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, primals_2)
        mul_3: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, mul_1);  mul_1 = None
        convert_element_type_2: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        sigmoid: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type_2);  convert_element_type_2 = None
        mul_4: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, sigmoid);  convert_element_type_4 = None
        convert_element_type_5: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_4, torch.bfloat16);  mul_4 = None
        sub: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid)
        mul_5: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sigmoid, sub);  sigmoid = sub = None
        mul_6: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_3, mul_5);  mul_3 = mul_5 = None
        convert_element_type_6: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_6, torch.bfloat16);  mul_6 = None
        mul_7: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_5, convert_element_type_1);  convert_element_type_1 = None
        mul_8: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_5, primals_2);  convert_element_type_5 = primals_2 = None
        sum_1: "bf16[1, 1, 128][128, 128, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_7, [0, 1], True);  mul_7 = None
        view: "bf16[128][1]cuda:0" = torch.ops.aten.reshape.default(sum_1, [128]);  sum_1 = None
        convert_element_type_7: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_8, torch.float32);  mul_8 = None
        mul_10: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, convert_element_type_7)
        sum_2: "f32[16384, 48, 1][48, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_10, [2], True);  mul_10 = None
        div: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(mul, 128);  mul = None
        mul_11: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_2);  div = sum_2 = None
        sub_1: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_7, mul_11);  convert_element_type_7 = mul_11 = None
        mul_12: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = rsqrt = None
        convert_element_type_8: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_12, torch.bfloat16);  mul_12 = None
        return (convert_element_type_8, view, convert_element_type_6)
