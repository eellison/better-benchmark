class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[8192][1]cuda:0", arg1_1: "bf16[16384, 8192][8192, 1]cuda:0"):
        # No stacktrace found for following nodes
        add: "bf16[8192][1]cuda:0" = torch.ops.aten.add.Tensor(arg0_1, 1.0);  arg0_1 = None
        mul: "bf16[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(add, arg1_1);  add = arg1_1 = None
        convert_element_type: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul, torch.float32);  mul = None
        pow_1: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [1], True);  pow_1 = None
        add_1: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-08);  mean = None
        rsqrt: "f32[16384, 1][1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        mul_1: "f32[16384, 8192][8192, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = rsqrt = None
        convert_element_type_1: "bf16[16384, 8192][8192, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        return (convert_element_type_1,)
