class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[1, 4096, 8192][33554432, 8192, 1]cuda:0", arg1_1: "bf16[4096, 1, 4][4, 4, 1]cuda:0"):
        # No stacktrace found for following nodes
        constant_pad_nd: "bf16[1, 4096, 8195][33566720, 8195, 1]cuda:0" = torch.ops.aten.constant_pad_nd.default(arg0_1, [3, 0], 0.0);  arg0_1 = None
        convolution: "bf16[1, 4096, 8192][33554432, 8192, 1]cuda:0" = torch.ops.aten.convolution.default(constant_pad_nd, arg1_1, None, [1], [0], [1], False, [0], 4096);  constant_pad_nd = arg1_1 = None
        return (convolution,)
