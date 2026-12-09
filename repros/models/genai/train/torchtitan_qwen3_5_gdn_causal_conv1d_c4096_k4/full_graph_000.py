class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "bf16[1, 4096, 8192][33554432, 8192, 1]cuda:0", primals_2: "bf16[4096, 1, 4][4, 4, 1]cuda:0"):
        # No stacktrace found for following nodes
        constant_pad_nd: "bf16[1, 4096, 8195][33566720, 8195, 1]cuda:0" = torch.ops.aten.constant_pad_nd.default(primals_1, [3, 0], 0.0);  primals_1 = None
        convolution: "bf16[1, 4096, 8192][33554432, 8192, 1]cuda:0" = torch.ops.aten.convolution.default(constant_pad_nd, primals_2, None, [1], [0], [1], False, [0], 4096)
        return (convolution, primals_2, constant_pad_nd)
