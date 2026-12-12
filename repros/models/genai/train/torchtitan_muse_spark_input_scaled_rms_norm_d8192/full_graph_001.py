class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[8192][1]cuda:0", primals_2: "bf16[16384, 8192][8192, 1]cuda:0", rsqrt: "f32[16384, 1][1, 1]cuda:0", tangents_1: "bf16[16384, 8192][8192, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_2: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        add: "bf16[8192][1]cuda:0" = torch.ops.aten.add.Tensor(primals_1, 1.0);  primals_1 = None
        mul: "bf16[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(add, primals_2)
        convert_element_type: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul, torch.float32);  mul = None
        mul_2: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_3: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, convert_element_type_2)
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_3, [1], True);  mul_3 = None
        div: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_2, 8192);  mul_2 = None
        mul_4: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.sub.Tensor(convert_element_type_2, mul_4);  convert_element_type_2 = mul_4 = None
        mul_5: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        convert_element_type_4: "bf16[16384, 8192][8192, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_5, torch.bfloat16);  mul_5 = None
        mul_6: "bf16[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, add);  add = None
        mul_7: "bf16[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_4, primals_2);  convert_element_type_4 = primals_2 = None
        sum_2: "bf16[1, 8192][8192, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_7, [0], True);  mul_7 = None
        view: "bf16[8192][1]cuda:0" = torch.ops.aten.reshape.default(sum_2, [8192]);  sum_2 = None
        return (view, mul_6)
