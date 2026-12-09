class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0", arg1_1: "bf16[128][1]cuda:0", arg2_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        pow_1: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 48, 1][48, 1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[16384, 48, 1][48, 1, 1]cuda:0" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[16384, 48, 1][48, 1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = rsqrt = None
        convert_element_type_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul, torch.bfloat16);  mul = None
        mul_1: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type_1, arg1_1);  convert_element_type_1 = arg1_1 = None
        convert_element_type_2: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        sigmoid: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.sigmoid.default(convert_element_type_2);  convert_element_type_2 = None
        mul_2: "f32[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul_1, sigmoid);  mul_1 = sigmoid = None
        convert_element_type_3: "bf16[16384, 48, 128][6144, 128, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        return (convert_element_type_3,)
