class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[16384, 7168][7168, 1]cuda:0", primals_2: "bf16[7168][1]cuda:0"):
        # No stacktrace found for following nodes
        convert_element_type: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_1, torch.float64)
        pow_1: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.add.Tensor(mean, 1e-06);  mean = None
        rsqrt: "f64[16384, 1][1, 1]cuda:0" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        convert_element_type_1: "f64[7168][1]cuda:0" = torch.ops.prims.convert_element_type.default(primals_2, torch.float64)
        mul_1: "f64[16384, 7168][7168, 1]cuda:0" = torch.ops.aten.mul.Tensor(mul, convert_element_type_1);  mul = convert_element_type_1 = None
        convert_element_type_2: "bf16[16384, 7168][7168, 1]cuda:0" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        return (convert_element_type_2, primals_1, primals_2, rsqrt)
