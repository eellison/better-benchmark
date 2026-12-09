class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "f32[16384, 4][4, 1]cuda:0", arg1_1: "bf16[16384, 4096][4096, 1]cuda:0", arg2_1: "f32[16384, 4, 4][16, 4, 1]cuda:0", arg3_1: "bf16[16384, 4, 4096][16384, 4096, 1]cuda:0"):
        # No stacktrace found for following nodes
        unsqueeze: "f32[16384, 4, 1][4, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(arg0_1, -1);  arg0_1 = None
        unsqueeze_1: "bf16[16384, 1, 4096][4096, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(arg1_1, -2);  arg1_1 = None
        mul: "f32[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        unsqueeze_2: "f32[16384, 4, 4, 1][16, 4, 1, 1]cuda:0" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_3: "bf16[16384, 4, 1, 4096][16384, 4096, 4096, 1]cuda:0" = torch.ops.aten.unsqueeze.default(arg3_1, -2);  arg3_1 = None
        mul_1: "f32[16384, 4, 4, 4096][65536, 16384, 4096, 1]cuda:0" = torch.ops.aten.mul.Tensor(unsqueeze_2, unsqueeze_3);  unsqueeze_2 = unsqueeze_3 = None
        sum_1: "f32[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.aten.sum.dim_IntList(mul_1, [1]);  mul_1 = None
        add: "f32[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.aten.add.Tensor(mul, sum_1);  mul = sum_1 = None
        convert_element_type: "bf16[16384, 4, 4096][16384, 4096, 1]cuda:0" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        return (convert_element_type,)
