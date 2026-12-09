class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 16, 128][2048, 128, 1]cuda:0", primals_2: "f32[128][1]cuda:0", primals_3: "bf16[16384, 16, 128][2048, 128, 1]cuda:0", rsqrt: "f32[16384, 16, 1][16, 1, 1]cuda:0", tangents_1: "bf16[16384, 16, 128][2048, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_3: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        convert_element_type: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        mul: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, primals_2)
        mul_3: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, mul_1);  mul_1 = None
        convert_element_type_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32);  primals_3 = None
        neg: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_1)
        exp: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.exp.default(neg);  neg = None
        add_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_1, add_1);  add_1 = None
        mul_4: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, div);  convert_element_type_3 = div = None
        sigmoid: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type_1)
        mul_5: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_3, sigmoid);  mul_3 = None
        sub: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(1, sigmoid);  sigmoid = None
        mul_6: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, sub);  convert_element_type_1 = sub = None
        add_2: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_6, 1);  mul_6 = None
        mul_7: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_5, add_2);  mul_5 = add_2 = None
        convert_element_type_4: "bf16[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_7, torch.bfloat16);  mul_7 = None
        mul_8: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_4, primals_2);  primals_2 = None
        mul_10: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, mul_8)
        sum_1: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_10, [2], True);  mul_10 = None
        div_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(mul, 128)
        mul_11: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(div_1, sum_1);  div_1 = sum_1 = None
        sub_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_8, mul_11);  mul_8 = mul_11 = None
        mul_12: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub_1, rsqrt);  sub_1 = rsqrt = None
        mul_13: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_4, mul);  mul_4 = mul = None
        sum_2: "f32[128][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_13, [0, 1]);  mul_13 = None
        convert_element_type_5: "bf16[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_12, torch.bfloat16);  mul_12 = None
        return (convert_element_type_5, sum_2, convert_element_type_4)
