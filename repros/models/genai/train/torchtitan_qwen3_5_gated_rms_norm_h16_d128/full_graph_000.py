class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 16, 128][2048, 128, 1]cuda:0", primals_2: "f32[128][1]cuda:0", primals_3: "bf16[16384, 16, 128][2048, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        pow_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[16384, 16, 1][16, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = None
        convert_element_type_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_3, torch.float32)
        neg: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.neg.default(convert_element_type_1)
        exp: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.exp.default(neg);  neg = None
        add_1: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.div.Tensor(convert_element_type_1, add_1);  convert_element_type_1 = add_1 = None
        mul_2: "f32[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_1, div);  mul_1 = div = None
        convert_element_type_2: "bf16[16384, 16, 128][2048, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        return (convert_element_type_2, primals_1, primals_2, primals_3, rsqrt)
