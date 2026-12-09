class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[4096, 4096][4096, 1]cuda:0", arg1_1: "i64[32768][1]cuda:0", arg2_1: "bf16[32768, 4096][4096, 1]cuda:0", arg3_1: "bf16[32768, 1][1, 1]cuda:0"):
        # No stacktrace found for following nodes
        index: "bf16[32768, 4096][4096, 1]cuda:0" = torch.ops.aten.index.Tensor(arg0_1, [arg1_1]);  arg0_1 = arg1_1 = None
        convert_element_type: "f32[32768, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(index, torch.float32)
        convert_element_type_1: "f32[32768, 4096][4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        mul: "f32[32768, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(convert_element_type, convert_element_type_1);  convert_element_type = convert_element_type_1 = None
        sum_1: "f32[32768][1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul, [-1]);  mul = None
        mul_1: "bf16[32768, 4096][4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(index, arg3_1);  index = arg3_1 = None
        return (sum_1, mul_1)
