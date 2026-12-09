class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 4096][4096, 1]cuda:0", primals_2: "bf16[4096][1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        pow_1: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean, 1e-06);  mean = None
        rsqrt: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        convert_element_type_1: "f32[4096][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float32)
        add_1: "f32[4096][1]cuda:0" = torch.ops.aten.add.Tensor(convert_element_type_1, 1.0);  convert_element_type_1 = None
        mul_1: "f32[16384, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(add_1, mul);  add_1 = mul = None
        convert_element_type_2: "bf16[16384, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        return (convert_element_type_2, primals_1, primals_2, rsqrt)
