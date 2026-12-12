class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 4096][4096, 1]cuda:0", primals_2: "bf16[4096][1]cuda:0", rsqrt: "f32[16384, 1][1, 1]cuda:0", tangents_1: "bf16[16384, 4096][4096, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_3: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        convert_element_type_1: "f32[4096][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32);  primals_2 = None
        add_1: "f32[4096][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_1, 1.0);  convert_element_type_1 = None
        mul_2: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, add_1);  add_1 = None
        convert_element_type: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32);  primals_1 = None
        mul: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt)
        mul_3: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, mul);  convert_element_type_3 = mul = None
        sum_1: "f32[1, 4096][4096, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_3, [0], True);  mul_3 = None
        view: "f32[4096][1]cuda:0" = torch.ops.aten.reshape.default(sum_1, [4096]);  sum_1 = None
        convert_element_type_4: "bf16[4096][1]cuda:0" = torch.ops.prims.convert_element_type.default(view, torch.bfloat16);  view = None
        mul_4: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, convert_element_type)
        mul_5: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_2, rsqrt);  mul_2 = None
        sum_2: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_4, [1], True);  mul_4 = None
        mul_6: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.mul.Scalar(sum_2, -0.5);  sum_2 = None
        pow_2: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(rsqrt, 3);  rsqrt = None
        mul_7: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_6, pow_2);  mul_6 = pow_2 = None
        div: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.div.Scalar(mul_7, 4096);  mul_7 = None
        expand: "f32[16384, 4096][1, 0]cuda:0" = torch.ops.aten.expand.default(div, [16384, 4096]);  div = None
        pow_3: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 1.0);  convert_element_type = None
        mul_8: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Scalar(pow_3, 2.0);  pow_3 = None
        mul_9: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(expand, mul_8);  expand = mul_8 = None
        add_2: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.add.Tensor(mul_5, mul_9);  mul_5 = mul_9 = None
        convert_element_type_5: "bf16[16384, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        return (convert_element_type_5, convert_element_type_4)
