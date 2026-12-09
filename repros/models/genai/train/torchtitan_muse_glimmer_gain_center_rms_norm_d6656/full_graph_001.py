class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 6656][6656, 1]cuda:0", primals_2: "bf16[6656][1]cuda:0", rsqrt: "f32[16384, 1][1, 1]cuda:0", tangents_1: "bf16[16384, 6656][6656, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_2: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        add: "bf16[6656][1]cuda:0" = torch.ops.aten.add.Tensor(primals_2, 1.0);  primals_2 = None
        convert_element_type_4: "f32[6656][1]cuda:0" = torch.ops.prims.convert_element_type.default(add, torch.float32);  add = None
        mul_2: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, convert_element_type_4);  convert_element_type_4 = None
        convert_element_type: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        mul_3: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_4: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_3, mul_2)
        sum_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_4, [1], True);  mul_4 = None
        div: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.div.Tensor(mul_3, 6656)
        mul_5: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.sub.Tensor(mul_2, mul_5);  mul_2 = mul_5 = None
        mul_6: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_7: "f32[16384, 6656][6656, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_2, mul_3);  convert_element_type_2 = mul_3 = None
        sum_2: "f32[6656][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_7, [0]);  mul_7 = None
        convert_element_type_5: "bf16[16384, 6656][6656, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_6, torch.bfloat16);  mul_6 = None
        convert_element_type_6: "bf16[6656][1]cuda:0" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        return (convert_element_type_5, convert_element_type_6)
