class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 10240][10240, 1]cuda:0", primals_2: "bf16[10240][1]cuda:0", rsqrt: "f32[16384, 4, 1][4, 1, 1]cuda:0", tangents_1: "bf16[16384, 10240][10240, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type_3: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.prims.convert_element_type.default(tangents_1, torch.float32);  tangents_1 = None
        view: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(primals_1, [16384, 4, 2560]);  primals_1 = None
        convert_element_type: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        mul: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        view_1: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(mul, [16384, 10240])
        mul_2: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, view_1);  view_1 = None
        convert_element_type_1: "f32[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32);  primals_2 = None
        add_1: "f32[10240][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_1, 1);  convert_element_type_1 = None
        mul_3: "f32[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_3, add_1);  convert_element_type_3 = add_1 = None
        sum_1: "f32[1, 10240][10240, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_2, [0], True);  mul_2 = None
        view_2: "f32[10240][1]cuda:0" = torch.ops.aten.reshape.default(sum_1, [10240]);  sum_1 = None
        convert_element_type_4: "bf16[10240][1]cuda:0" = torch.ops.prims.convert_element_type.default(view_2, torch.bfloat16);  view_2 = None
        view_3: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.reshape.default(mul_3, [16384, 4, 2560]);  mul_3 = None
        mul_5: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, view_3)
        sum_2: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_5, [2], True);  mul_5 = None
        div: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.div.Tensor(mul, 2560);  mul = None
        mul_6: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(div, sum_2);  div = sum_2 = None
        sub: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.sub.Tensor(view_3, mul_6);  view_3 = mul_6 = None
        mul_7: "f32[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        convert_element_type_5: "bf16[16384, 4, 2560][10240, 2560, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_7, torch.bfloat16);  mul_7 = None
        view_4: "bf16[16384, 10240][10240, 1]cuda:0" = torch.ops.aten.reshape.default(convert_element_type_5, [16384, 10240]);  convert_element_type_5 = None
        return (view_4, convert_element_type_4)
