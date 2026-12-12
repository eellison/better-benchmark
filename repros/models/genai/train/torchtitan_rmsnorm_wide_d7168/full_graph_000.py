class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[262144, 7168][7168, 1]cuda:0", primals_2: "bf16[7168][1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[262144, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float32)
        pow_1: "f32[262144, 7168][7168, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[262144, 1][1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [1], True);  pow_1 = None
        add: "f32[262144, 1][1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[262144, 1][1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[262144, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_1: "f32[262144, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, primals_2);  mul = None
        convert_element_type_1: "bf16[262144, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        return (convert_element_type_1, primals_1, primals_2, rsqrt)
