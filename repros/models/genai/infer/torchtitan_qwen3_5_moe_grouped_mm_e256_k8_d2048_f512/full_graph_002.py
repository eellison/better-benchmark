class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[256, 1024, 2048][2097152, 2048, 1]cuda:0", arg1_1: "bf16[16384, 2048][2048, 1]cuda:0", arg2_1: "i32[256][1]cuda:0", arg3_1: "bf16[256, 2048, 512][1048576, 512, 1]cuda:0", arg4_1: "bf16[16384, 512][512, 1]cuda:0"):
        # No stacktrace found for following nodes
        permute: "bf16[256, 2048, 1024][2097152, 1, 2048]cuda:0" = torch.ops.aten.permute.default(arg0_1, [0, 2, 1]);  arg0_1 = None
        _grouped_mm: "bf16[16384, 1024][1024, 1]cuda:0" = torch.ops.aten._grouped_mm.default(arg1_1, permute, arg2_1);  arg1_1 = permute = None
        permute_1: "bf16[256, 512, 2048][1048576, 1, 512]cuda:0" = torch.ops.aten.permute.default(arg3_1, [0, 2, 1]);  arg3_1 = None
        _grouped_mm_1: "bf16[16384, 2048][2048, 1]cuda:0" = torch.ops.aten._grouped_mm.default(arg4_1, permute_1, arg2_1);  arg4_1 = permute_1 = arg2_1 = None
        return (_grouped_mm, _grouped_mm_1)
